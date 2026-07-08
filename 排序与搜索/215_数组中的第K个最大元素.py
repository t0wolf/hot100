"""
215. 数组中的第K个最大元素 (Kth Largest Element in an Array)
https://leetcode.cn/problems/kth-largest-element-in-an-array/

题目要求：
给定整数数组 nums 和整数 k，请返回数组中第 k 个最大的元素。请注意，你需要找的是数组排序后的第 k 个最大的元素，而不是第 k 个不同的元素。要求时间复杂度为 O(n)。

示例：nums = [3,2,1,5,6,4], k = 2 → 5

思路：
快速选择算法（QuickSelect）：
- 基于快排的 partition 思想
- 每次 partition 后，pivot 的位置确定
- 如果 pivot 位置 == k-1，找到答案
- 如果 pivot 位置 < k-1，在右半部分继续找
- 如果 pivot 位置 > k-1，在左半部分继续找
- 平均时间复杂度 O(n)，最坏 O(n^2)

也可以用堆：
- 维护一个大小为 k 的最小堆
- 遍历数组，堆满后只在元素大于堆顶时替换
- 最终堆顶就是第 k 大元素

时间复杂度：平均 O(n)
空间复杂度：O(1)（原地 partition）
"""

from typing import List
import random


class Solution:
    def findKthLargest(self, nums: List[int], k: int) -> int:
        target = k - 1  # 第 k 大 = 排序后下标 k-1（降序）

        def partition(left, right):
            # 随机选择 pivot 避免最坏情况
            rand_idx = random.randint(left, right)
            nums[rand_idx], nums[right] = nums[right], nums[rand_idx]
            pivot = nums[right]

            i = left
            for j in range(left, right):
                if nums[j] >= pivot:  # 降序排列
                    nums[i], nums[j] = nums[j], nums[i]
                    i += 1
            nums[i], nums[right] = nums[right], nums[i]
            return i

        left, right = 0, len(nums) - 1
        while True:
            pos = partition(left, right)
            if pos == target:
                return nums[pos]
            elif pos < target:
                left = pos + 1
            else:
                right = pos - 1
