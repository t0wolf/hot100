"""
15. 三数之和 (3Sum)
https://leetcode.cn/problems/3sum/

题目要求：
给你一个整数数组 nums，判断是否存在三元组 [nums[i], nums[j], nums[k]] 满足 i != j, i != k, j != k，且 nums[i] + nums[j] + nums[k] == 0。
返回所有和为 0 且不重复的三元组。答案中不可以包含重复的三元组。

示例：nums = [-1,0,1,2,-1,-4] → [[-1,-1,2],[-1,0,1]]

思路：
排序 + 双指针：
1. 排序数组
2. 固定第一个数 nums[i]，用双指针在 [i+1, n-1] 范围内找另外两个数
3. 三数之和 = nums[i] + nums[left] + nums[right]
   - 如果和 < 0，left 右移
   - 如果和 > 0，right 左移
   - 如果和 = 0，记录结果，同时跳过重复元素
4. 跳过重复的 nums[i] 避免重复三元组

时间复杂度：O(n^2)
空间复杂度：O(1)（不算排序的空间）
"""

from typing import List


class Solution:
    def threeSum(self, nums: List[int]) -> List[List[int]]:
        nums.sort()
        result = []

        for i in range(len(nums) - 2):
            # 跳过重复的第一个数
            if i > 0 and nums[i] == nums[i - 1]:
                continue
            # 剪枝：最小的三个数之和已经大于 0
            if nums[i] > 0:
                break

            left, right = i + 1, len(nums) - 1
            while left < right:
                total = nums[i] + nums[left] + nums[right]
                if total < 0:
                    left += 1
                elif total > 0:
                    right -= 1
                else:
                    result.append([nums[i], nums[left], nums[right]])
                    # 跳过重复元素
                    while left < right and nums[left] == nums[left + 1]:
                        left += 1
                    while left < right and nums[right] == nums[right - 1]:
                        right -= 1
                    left += 1
                    right -= 1

        return result
