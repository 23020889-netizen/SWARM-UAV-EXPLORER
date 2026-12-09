"""Proportional PER: sum/min segment trees, TD-error priorities, IS weights."""
import numpy as np


class PrioritizedReplayMemory:
    def __init__(self, capacity, alpha=0.6, priority_epsilon=1e-6, seed=0):
        if capacity <= 0 or not 0 <= alpha <= 1 or priority_epsilon <= 0:
            raise ValueError("Invalid PER configuration")
        self.capacity = capacity
        self.alpha = alpha
        self.priority_epsilon = priority_epsilon
        self.rng = np.random.default_rng(seed)
        self.data = [None] * capacity
        self.size = 0
        self.position = 0
        self.max_priority = 1.0
        self.leaves = 1 << (capacity - 1).bit_length()
        self.sum_tree = np.zeros(2 * self.leaves, dtype=np.float64)
        self.min_tree = np.full(2 * self.leaves, np.inf, dtype=np.float64)

    def __len__(self):
        return self.size

    def _set(self, index, priority):
        node = self.leaves + index
        value = priority ** self.alpha
        self.sum_tree[node] = value
        self.min_tree[node] = value
        node //= 2
        while node:
            self.sum_tree[node] = self.sum_tree[2 * node] + self.sum_tree[2 * node + 1]
            self.min_tree[node] = min(self.min_tree[2 * node], self.min_tree[2 * node + 1])
            node //= 2

    def push(self, transition):
        # New experiences receive the largest priority seen so far.
        self.data[self.position] = transition
        self._set(self.position, self.max_priority)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, beta=0.4):
        if self.size == 0 or batch_size <= 0 or not 0 <= beta <= 1:
            raise ValueError("Invalid sampling request")
        total = self.sum_tree[1]
        # Independent draws WITH replacement from P(i) = p_i^alpha / sum(p^alpha).
        masses = self.rng.random(batch_size) * total
        indices = []
        for mass in masses:
            node = 1
            while node < self.leaves:
                left = 2 * node
                if mass < self.sum_tree[left]:
                    node = left
                else:
                    mass -= self.sum_tree[left]
                    node = left + 1
            indices.append(node - self.leaves)
        indices = np.asarray(indices, dtype=np.int64)
        probabilities = self.sum_tree[self.leaves + indices] / total
        minimum_probability = self.min_tree[1] / total
        maximum_weight = (self.size * minimum_probability) ** (-beta)
        weights = (self.size * probabilities) ** (-beta) / maximum_weight
        batch = [self.data[int(index)] for index in indices]
        return batch, indices, weights.astype(np.float32)

    def update_priorities(self, indices, td_errors):
        indices = np.asarray(indices)
        errors = np.asarray(td_errors, dtype=np.float64)
        if indices.shape != errors.shape or not np.all(np.isfinite(errors)):
            raise ValueError("Invalid priority updates")
        if np.any(indices < 0) or np.any(indices >= self.size):
            raise IndexError("Priority index outside active buffer")
        updates = {}
        for index, error in zip(indices, errors):
            priority = abs(float(error)) + self.priority_epsilon
            updates[int(index)] = max(updates.get(int(index), 0), priority)
        for index, priority in updates.items():
            self.max_priority = max(self.max_priority, priority)
            self._set(index, priority)
