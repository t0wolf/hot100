"""
53. 最大子数组和 (Maximum Subarray)
https://leetcode.cn/problems/maximum-subarray/

题目要求：
给你一个整数数组 nums，请你找出一个具有最大和的连续子数组（子数组最少包含一个元素），返回其最大和。

示例：nums = [-2,1,-3,4,-1,2,1,-5,4] → 6（连续子数组 [4,-1,2,1] 的和最大）

思路：
动态规划（Kadane 算法）：
- dp[i] 表示以 nums[i] 结尾的最大子数组和
- 状态转移：dp[i] = max(nums[i], dp[i-1] + nums[i])
  - 如果前面的和是负数，不如从当前元素重新开始
- 空间优化：只需要维护前一个状态，用一个变量即可

贪心理解：当累加和变为负数时，重新开始累加

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import List


class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        max_sum = nums[0]
        curr_sum = nums[0]

        for i in range(1, len(nums)):
            # 要么继续累加，要么重新开始
            curr_sum = max(nums[i], curr_sum + nums[i])
            max_sum = max(max_sum, curr_sum)

        return max_sum
