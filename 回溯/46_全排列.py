"""
46. 全排列 (Permutations)
https://leetcode.cn/problems/permutations/

题目要求：
给定一个不含重复数字的数组 nums，返回其所有可能的全排列。可以按任意顺序返回答案。

示例：nums = [1,2,3] → [[1,2,3],[1,3,2],[2,1,3],[2,3,1],[3,1,2],[3,2,1]]

思路：
回溯法：
- 维护一个路径 path（当前排列）和一个 used 数组（标记哪些数已使用）
- 每次从剩余未使用的数中选择一个加入路径
- 当路径长度等于数组长度时，找到一个完整排列
- 回溯：撤销选择，尝试其他可能

时间复杂度：O(n! * n)
空间复杂度：O(n)
"""

from typing import List


class Solution:
    def permute(self, nums: List[int]) -> List[List[int]]:
        result = []
        path = []
        used = [False] * len(nums)

        def backtrack():
            if len(path) == len(nums):
                result.append(path[:])
                return

            for i in range(len(nums)):
                if used[i]:
                    continue
                path.append(nums[i])
                used[i] = True
                backtrack()
                path.pop()
                used[i] = False

        backtrack()
        return result
