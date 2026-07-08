"""
55. 跳跃游戏 (Jump Game)
https://leetcode.cn/problems/jump-game/

题目要求：
给你一个非负整数数组 nums，你最初位于数组的第一个下标。数组中的每个元素代表你在该位置可以跳跃的最大长度。判断你是否能够到达最后一个下标。

示例：nums = [2,3,1,1,4] → true（跳 1 步从下标 0 到 1，然后跳 3 步到达最后一个下标）

思路：
贪心：
- 维护一个变量 max_reach 表示当前能到达的最远位置
- 遍历数组，对于每个位置 i：
  - 如果 i > max_reach，说明无法到达当前位置，返回 False
  - 更新 max_reach = max(max_reach, i + nums[i])
  - 如果 max_reach >= len(nums) - 1，返回 True

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import List


class Solution:
    def canJump(self, nums: List[int]) -> bool:
        max_reach = 0

        for i in range(len(nums)):
            if i > max_reach:
                return False
            max_reach = max(max_reach, i + nums[i])
            if max_reach >= len(nums) - 1:
                return True

        return False
