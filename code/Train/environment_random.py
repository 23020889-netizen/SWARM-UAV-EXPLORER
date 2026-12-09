import random
from collections import deque

import numpy as np


class RandomGridEnvironment:
    """
    Môi trường random map 10x10 cho bài toán 2 UAV coverage.

    - Map 10x10
    - 5 vật cản ngẫu nhiên
    - 2 UAV có vị trí xuất phát ngẫu nhiên
    - State gồm: vị trí UAV1, UAV2, visited map, obstacle map
    - Reward khuyến khích coverage cao, phạt collision và đi lặp
    """

    def __init__(self, size=10, obstacle_count=5, max_steps=250, seed=None):
        self.size = size
        self.obstacle_count = obstacle_count
        self.max_steps = max_steps
        self.seed = seed

        self.rng = random.Random(seed)

        self.reset(seed=seed)

    def _free_neighbors(self, pos):
        x, y = pos

        candidates = [
            (x, y - 1),
            (x, y + 1),
            (x - 1, y),
            (x + 1, y),
        ]

        result = []

        for nx, ny in candidates:
            if 0 <= nx < self.size and 0 <= ny < self.size:
                if self.grid[ny][nx] != -1:
                    result.append((nx, ny))

        return result

    def _is_connected_map(self):
        free_cells = [
            (x, y)
            for y in range(self.size)
            for x in range(self.size)
            if self.grid[y][x] != -1
        ]

        if not free_cells:
            return False

        start = free_cells[0]
        visited = set([start])
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for nxt in self._free_neighbors(current):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        return len(visited) == len(free_cells)

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
            self.rng = random.Random(seed)

        all_cells = [(x, y) for y in range(self.size) for x in range(self.size)]

        # Tạo map random nhưng đảm bảo các ô trống vẫn liên thông
        while True:
            self.grid = np.zeros((self.size, self.size), dtype=np.int32)

            obstacles = self.rng.sample(all_cells, self.obstacle_count)

            for x, y in obstacles:
                self.grid[y][x] = -1

            if self._is_connected_map():
                break

        free_cells = [
            (x, y)
            for y in range(self.size)
            for x in range(self.size)
            if self.grid[y][x] != -1
        ]

        start1, start2 = self.rng.sample(free_cells, 2)

        self.uav1 = [start1[0], start1[1]]
        self.uav2 = [start2[0], start2[1]]

        self.path1 = [tuple(self.uav1)]
        self.path2 = [tuple(self.uav2)]

        self.visited = np.zeros((self.size, self.size), dtype=np.int32)
        self.visited[self.uav1[1]][self.uav1[0]] = 1
        self.visited[self.uav2[1]][self.uav2[0]] = 1

        self.collisions = 0
        self.steps = 0

        return self.get_state()

    def get_state(self):
        uav_positions = np.array([
            self.uav1[0] / self.size,
            self.uav1[1] / self.size,
            self.uav2[0] / self.size,
            self.uav2[1] / self.size,
        ], dtype=np.float32)

        visited_map = self.visited.flatten().astype(np.float32)
        obstacle_map = (self.grid == -1).astype(np.float32).flatten()

        return np.concatenate([
            uav_positions,
            visited_map,
            obstacle_map
        ]).astype(np.float32)

    def move(self, pos, action):
        x, y = pos

        # 0: lên, 1: xuống, 2: trái, 3: phải, 4: đứng yên
        if action == 0:
            y -= 1
        elif action == 1:
            y += 1
        elif action == 2:
            x -= 1
        elif action == 3:
            x += 1
        elif action == 4:
            pass

        return [x, y]

    def valid(self, pos):
        x, y = pos

        if x < 0 or y < 0 or x >= self.size or y >= self.size:
            return False

        if self.grid[y][x] == -1:
            return False

        return True

    def coverage(self):
        free_cells = np.sum(self.grid != -1)
        visited_cells = np.sum((self.visited == 1) & (self.grid != -1))

        return visited_cells / free_cells

    def step(self, action1, action2):
        old_coverage = self.coverage()

        reward = 0
        done = False

        next1 = self.move(self.uav1, action1)
        next2 = self.move(self.uav2, action2)

        if not self.valid(next1):
            reward -= 10
            self.collisions += 1
            next1 = self.uav1

        if not self.valid(next2):
            reward -= 10
            self.collisions += 1
            next2 = self.uav2

        if next1 == next2:
            reward -= 20
            self.collisions += 1
            next1 = self.uav1
            next2 = self.uav2

        self.uav1 = next1
        self.uav2 = next2

        self.path1.append(tuple(self.uav1))
        self.path2.append(tuple(self.uav2))

        new_cells = 0

        for pos in [self.uav1, self.uav2]:
            x, y = pos

            if self.visited[y][x] == 0:
                self.visited[y][x] = 1
                new_cells += 1
                reward += 20
            else:
                reward -= 0.2

        self.steps += 1

        new_coverage = self.coverage()
        coverage_gain = new_coverage - old_coverage

        reward += coverage_gain * 500
        reward -= 0.1

        if new_coverage >= 0.98:
            reward += 800
            done = True

        if self.steps >= self.max_steps:
            done = True

        info = {
            "coverage": new_coverage,
            "collisions": self.collisions,
            "steps": self.steps,
            "new_cells": new_cells
        }

        return self.get_state(), reward, done, info