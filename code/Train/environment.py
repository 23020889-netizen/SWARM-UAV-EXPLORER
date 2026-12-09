import numpy as np
import random


OBSTACLES = [
    (2, 2), (2, 3), (4, 5),
    (5, 5), (6, 2), (7, 7),
    (1, 8), (8, 1), (3, 7),
    (5, 2), (7, 3), (3, 4)
]


class GridEnvironment:

    def __init__(self, size=10):
        self.size = size
        self.reset()

    def reset(self):

        self.grid = np.zeros((self.size, self.size))

        for x, y in OBSTACLES:
            if (x, y) not in [(0, 0), (self.size - 1, self.size - 1)]:
                self.grid[y][x] = -1

        self.uav1 = [0, 0]
        self.uav2 = [self.size - 1, self.size - 1]

        self.path1 = [tuple(self.uav1)]
        self.path2 = [tuple(self.uav2)]

        self.visited = np.zeros((self.size, self.size))
        self.visited[0][0] = 1
        self.visited[self.size - 1][self.size - 1] = 1

        self.collisions = 0
        self.steps = 0

        return self.get_state()

    def get_state(self):

        visited_map = self.visited.flatten()
        obstacle_map = (self.grid == -1).astype(np.float32).flatten()

        return np.concatenate([
            np.array(self.uav1) / self.size,
            np.array(self.uav2) / self.size,
            visited_map,
            obstacle_map
        ]).astype(np.float32)

    def move(self, pos, action):

        x, y = pos

        if action == 0:
            y -= 1
        elif action == 1:
            y += 1
        elif action == 2:
            x -= 1
        elif action == 3:
            x += 1

        return [x, y]

    def valid(self, pos):

        x, y = pos

        if x < 0 or y < 0 or x >= self.size or y >= self.size:
            return False

        if self.grid[y][x] == -1:
            return False

        return True

    def step(self, a1, a2):

        old_coverage = np.sum(self.visited) / np.sum(self.grid != -1)

        reward = 0
        done = False

        next1 = self.move(self.uav1, a1)
        next2 = self.move(self.uav2, a2)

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

        for pos in [self.uav1, self.uav2]:
            x, y = pos

            if self.visited[y][x] == 0:
                reward += 20
                self.visited[y][x] = 1
            else:
                reward -= 0.1

        self.steps += 1

        free_cells = np.sum(self.grid != -1)
        visited_cells = np.sum(self.visited)

        coverage = visited_cells / free_cells
        coverage_gain = coverage - old_coverage

        reward += coverage_gain * 500

        if coverage >= 0.97:
            reward += 800
            done = True

        return self.get_state(), reward, done, coverage