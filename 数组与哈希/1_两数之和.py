"""
1. 两数之和 (Two Sum)
https://leetcode.cn/problems/two-sum/

题目要求：
给定一个整数数组 nums 和一个整数目标值 target，请你在该数组中找出和为目标值 target 的那两个整数，并返回它们的数组下标。
假设每种输入只会对应一个答案，且同一个元素不能使用两遍。可以按任意顺序返回答案。

示例：nums = [2,7,11,15], target = 9 → [0,1]

思路：
哈希表法：一次遍历
- 遍历数组，对于每个元素 nums[i]，检查 target - nums[i] 是否在哈希表中
- 如果在，返回两个下标
- 如果不在，将 nums[i] 存入哈希表
- 哈希表 key 是元素值，value 是下标

时间复杂度：O(n)
空间复杂度：O(n)
"""

from typing import List


class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        seen = {}  # val -> index
        for i, num in enumerate(nums):
            complement = target - num
            if complement in seen:
                return [seen[complement], i]
            seen[num] = i
        return []
