"""
45. 跳跃游戏 II (Jump Game II)
https://leetcode.cn/problems/jump-game-ii/

题目要求：
给定一个长度为 n 的非负整数数组 nums，初始位置为 nums[0]。每个元素 nums[i] 表示从索引 i 向前跳转的最大长度。目标是使用最少的跳跃次数到达数组的最后一个位置。假设总是可以到达最后一个位置。

示例：nums = [2,3,1,1,4] → 2（从下标 0 跳 1 步到下标 1，再跳 3 步到最后）

思路：
贪心 BFS：
- 每一步选择能跳到最远的位置
- 维护当前步能到达的边界 end 和下一步能到达的最远位置 farthest
- 当遍历到 end 时，步数 +1，更新 end = farthest

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import List


class Solution:
    def jump(self, nums: List[int]) -> int:
        jumps = 0
        end = 0        # 当前步能到达的边界
        farthest = 0   # 下一步能到达的最远位置

        for i in range(len(nums) - 1):
            farthest = max(farthest, i + nums[i])
            if i == end:  # 到达当前步的边界
                jumps += 1
                end = farthest

        return jumps
