"""
33. 搜索旋转排序数组 (Search in Rotated Sorted Array)
https://leetcode.cn/problems/search-in-rotated-sorted-array/

题目要求：
整数数组 nums 按升序排列，数组中的值互不相同。在传递给函数之前，nums 在预先未知的某个下标上进行了旋转（例如 [0,1,2,4,5,6,7] 可能变为 [4,5,6,7,0,1,2]）。给你旋转后的数组 nums 和一个整数 target，如果 nums 中存在这个目标值，则返回它的下标，否则返回 -1。要求时间复杂度为 O(logn)。

示例：nums = [4,5,6,7,0,1,2], target = 0 → 4

思路：
二分查找变体：
- 数组被旋转后，分为两个有序部分
- 每次二分时，先判断 mid 在哪一部分（左半有序 or 右半有序）
- 如果左半有序 [left, mid]：
  - 如果 target 在 [nums[left], nums[mid]) 范围内，在左半找
  - 否则在右半找
- 如果右半有序 [mid, right]：
  - 如果 target 在 (nums[mid], nums[right]] 范围内，在右半找
  - 否则在左半找

时间复杂度：O(logn)
空间复杂度：O(1)
"""

from typing import List


class Solution:
    def search(self, nums: List[int], target: int) -> int:
        left, right = 0, len(nums) - 1

        while left <= right:
            mid = (left + right) // 2

            if nums[mid] == target:
                return mid

            # 判断哪一半是有序的
            if nums[left] <= nums[mid]:
                # 左半有序
                if nums[left] <= target < nums[mid]:
                    right = mid - 1
                else:
                    left = mid + 1
            else:
                # 右半有序
                if nums[mid] < target <= nums[right]:
                    left = mid + 1
                else:
                    right = mid - 1

        return -1
