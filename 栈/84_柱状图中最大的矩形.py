"""
84. 柱状图中最大的矩形 (Largest Rectangle in Histogram)
https://leetcode.cn/problems/largest-rectangle-in-histogram/

题目要求：
给定 n 个非负整数，用来表示柱状图中各个柱子的高度，每个柱子彼此相邻且宽度为 1。求在该柱状图中，能够勾勒出来的矩形的最大面积。

示例：heights = [2,1,5,6,2,3] → 10

思路：
单调栈：
- 维护一个递增栈，存储柱子的下标
- 当遇到比栈顶矮的柱子时，弹出栈顶并计算以该柱子为高度的最大矩形面积
- 弹出的柱子高度 h，宽度 = 当前下标 - 新栈顶下标 - 1
- 为了处理边界，在 heights 末尾加一个 0

时间复杂度：O(n)
空间复杂度：O(n)
"""

from typing import List


class Solution:
    def largestRectangleArea(self, heights: List[int]) -> int:
        stack = [-1]  # 哨兵，简化边界处理
        max_area = 0
        heights.append(0)  # 确保最后所有柱子都能被弹出

        for i, h in enumerate(heights):
            while stack and heights[stack[-1]] > h:
                height = heights[stack.pop()]
                width = i - stack[-1] - 1
                max_area = max(max_area, height * width)
            stack.append(i)

        return max_area
