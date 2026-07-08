"""
78. 子集 (Subsets)
https://leetcode.cn/problems/subsets/

题目要求：
给你一个整数数组 nums，数组中的元素互不相同。返回该数组所有可能的子集（幂集）。解集不能包含重复的子集，可以按任意顺序返回解集。

示例：nums = [1,2,3] → [[],[1],[2],[1,2],[3],[1,3],[2,3],[1,2,3]]

思路：
回溯法：
- 对于每个元素，有两种选择：选或不选
- 递归处理下一个元素
- 每个递归节点都是一个有效子集

也可以用迭代法：
- 从空集开始，每遇到一个新元素，将已有子集都加上该元素

时间复杂度：O(n * 2^n)
空间复杂度：O(n)
"""

from typing import List


class Solution:
    def subsets(self, nums: List[int]) -> List[List[int]]:
        result = []
        path = []

        def backtrack(start):
            # 每个节点都是有效子集
            result.append(path[:])

            for i in range(start, len(nums)):
                path.append(nums[i])
                backtrack(i + 1)
                path.pop()

        backtrack(0)
        return result
