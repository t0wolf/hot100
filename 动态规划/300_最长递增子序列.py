"""
300. 最长递增子序列 (Longest Increasing Subsequence)
https://leetcode.cn/problems/longest-increasing-subsequence/

题目要求：
给你一个整数数组 nums，找到其中最长严格递增子序列的长度。子序列是由数组派生而来的序列，删除（或不删除）数组中的元素而不改变其余元素的顺序。

示例：nums = [10,9,2,5,3,7,101,18] → 4（最长递增子序列是 [2,3,7,101]）

思路：
动态规划 O(n^2)：
- dp[i] 表示以 nums[i] 结尾的最长递增子序列长度
- 对于每个 i，遍历 j < i，如果 nums[j] < nums[i]，则 dp[i] = max(dp[i], dp[j] + 1)
- 最终结果是 dp 数组的最大值

贪心 + 二分查找 O(nlogn)：
- 维护一个 tails 数组，tails[i] 表示长度为 i+1 的递增子序列的最小末尾元素
- 对于每个新元素，如果比 tails 中所有元素都大，直接追加
- 否则用二分查找找到第一个 >= 当前元素的位置并替换
- tails 的长度就是答案

时间复杂度：O(nlogn)（二分解法）
空间复杂度：O(n)
"""

from typing import List
import bisect


# 动态规划 O(n^2)
class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        n = len(nums)
        dp = [1] * n

        for i in range(1, n):
            for j in range(i):
                if nums[j] < nums[i]:
                    dp[i] = max(dp[i], dp[j] + 1)

        return max(dp)


# 贪心 + 二分 O(nlogn)（面试更优解）
class Solution2:
    def lengthOfLIS(self, nums: List[int]) -> int:
        tails = []
        for num in nums:
            # 二分查找第一个 >= num 的位置
            pos = bisect.bisect_left(tails, num)
            if pos == len(tails):
                tails.append(num)
            else:
                tails[pos] = num
        return len(tails)
