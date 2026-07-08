"""
42. 接雨水 (Trapping Rain Water)
https://leetcode.cn/problems/trapping-rain-water/

题目要求：
给定 n 个非负整数表示每个宽度为 1 的柱子的高度图，计算按此排列的柱子，下雨之后能接多少雨水。

示例：height = [0,1,0,2,1,0,1,3,2,1,2,1] → 6

思路：
双指针法（最优解）：
- 每个位置能接的雨水量 = min(左边最高, 右边最高) - 当前高度
- 维护 left_max 和 right_max，以及左右指针
- 每次移动较小的那一侧：
  - 如果 height[left] < height[right]，说明 left_max 是瓶颈
  - left 位置的水量 = left_max - height[left]
  - 移动 left

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import List


class Solution:
    def trap(self, height: List[int]) -> int:
        left, right = 0, len(height) - 1
        left_max = right_max = 0
        water = 0

        while left < right:
            left_max = max(left_max, height[left])
            right_max = max(right_max, height[right])

            if height[left] < height[right]:
                water += left_max - height[left]
                left += 1
            else:
                water += right_max - height[right]
                right -= 1

        return water
