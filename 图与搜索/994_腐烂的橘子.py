"""
994. 腐烂的橘子 (Rotting Oranges)
https://leetcode.cn/problems/rotting-oranges/

题目要求：
在给定的 m x n 网格中，每个单元格可以是空格（0）、新鲜橘子（1）或腐烂橘子（2）。每分钟，腐烂的橘子会使上下左右相邻的新鲜橘子腐烂。返回直到没有新鲜橘子为止所必须经过的最小分钟数。如果不可能使所有新鲜橘子腐烂，返回 -1。

示例：grid = [[2,1,1],[1,1,0],[0,1,1]] → 4

思路：
多源 BFS：
- 将所有腐烂橘子同时加入队列（多源起点）
- BFS 逐层扩散，每层代表一分钟
- 统计新鲜橘子数量，BFS 结束后检查是否还有新鲜橘子
- 返回 BFS 的层数（分钟数）

时间复杂度：O(m * n)
空间复杂度：O(m * n)
"""

from typing import List
from collections import deque


class Solution:
    def orangesRotting(self, grid: List[List[int]]) -> int:
        m, n = len(grid), len(grid[0])
        queue = deque()
        fresh = 0

        # 统计新鲜橘子和腐烂橘子位置
        for i in range(m):
            for j in range(n):
                if grid[i][j] == 2:
                    queue.append((i, j))
                elif grid[i][j] == 1:
                    fresh += 1

        if fresh == 0:
            return 0

        minutes = 0
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

        while queue:
            # 每层处理（一分钟内）
            for _ in range(len(queue)):
                x, y = queue.popleft()
                for dx, dy in directions:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < m and 0 <= ny < n and grid[nx][ny] == 1:
                        grid[nx][ny] = 2
                        fresh -= 1
                        queue.append((nx, ny))
            minutes += 1

        # 注意：最后一轮 BFS 后没有新橘子被感染，但 minutes 多加了 1
        return minutes - 1 if fresh == 0 else -1
