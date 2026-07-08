"""
11. 盛最多水的容器 (Container With Most Water)
https://leetcode.cn/problems/container-with-most-water/

题目要求：
给定一个长度为 n 的整数数组 height，其中 height[i] 表示第 i 条线的长度。找出其中的两条线，使得它们与 x 轴共同构成的容器可以容纳最多的水。
返回容器可以储存的最大水量。注意：你不能倾斜容器。

示例：height = [1,8,6,2,5,4,8,3,7] → 49

思路：
双指针：
- left 指向开头，right 指向末尾
- 面积 = min(height[left], height[right]) * (right - left)
- 移动较短的那一侧指针（因为移动较长的一侧不可能增大面积）
- 维护最大面积

为什么移动较短的一侧？
- 宽度在减小，要增大面积只能增加高度
- 移动较长的一侧，高度受限于较短侧，面积只会减小

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import List


class Solution:
    def maxArea(self, height: List[int]) -> int:
        left, right = 0, len(height) - 1
        max_area = 0

        while left < right:
            area = min(height[left], height[right]) * (right - left)
            max_area = max(max_area, area)

            if height[left] < height[right]:
                left += 1
            else:
                right -= 1

        return max_area
