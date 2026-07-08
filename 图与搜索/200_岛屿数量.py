"""
200. 岛屿数量 (Number of Islands)
https://leetcode.cn/problems/number-of-islands/

题目要求：
给你一个由 '1'（陆地）和 '0'（水）组成的二维网格，请你计算网格中岛屿的数量。岛屿总是被水包围，每座岛屿只能由水平方向和/或垂直方向上相邻的陆地连接形成。

示例：grid = [["1","1","0","0","0"],["1","1","0","0","0"],["0","0","1","0","0"],["0","0","0","1","1"]] → 3

思路：
DFS 洪水填充：
- 遍历整个网格，遇到 '1' 就发现了一个新岛屿
- 从该位置开始 DFS，将所有相连的 '1' 都标记为 '0'（表示已访问）
- DFS 结束后继续遍历，直到所有格子都处理完

也可以用 BFS 或并查集

时间复杂度：O(m * n)
空间复杂度：O(m * n)（递归栈）
"""

from typing import List


class Solution:
    def numIslands(self, grid: List[List[str]]) -> int:
        if not grid:
            return 0

        m, n = len(grid), len(grid[0])
        count = 0

        def dfs(i, j):
            # 边界检查和访问检查
            if i < 0 or i >= m or j < 0 or j >= n or grid[i][j] == '0':
                return
            grid[i][j] = '0'  # 标记为已访问
            dfs(i + 1, j)
            dfs(i - 1, j)
            dfs(i, j + 1)
            dfs(i, j - 1)

        for i in range(m):
            for j in range(n):
                if grid[i][j] == '1':
                    count += 1
                    dfs(i, j)

        return count
