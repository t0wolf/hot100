"""
128. 最长连续序列 (Longest Consecutive Sequence)
https://leetcode.cn/problems/longest-consecutive-sequence/

题目要求：
给定一个未排序的整数数组 nums，找出数字连续的最长序列（不要求序列元素在原数组中连续）的长度。
要求设计并实现时间复杂度为 O(n) 的算法。

示例：nums = [100,4,200,1,3,2] → 4（最长连续序列是 [1,2,3,4]）

思路：
哈希集合法：
- 将数组转为集合 set，实现 O(1) 查找
- 遍历每个数 num，如果 num-1 不在集合中（说明 num 是某个连续序列的起点）
- 从 num 开始向后找连续的数，统计长度
- 维护最大长度

关键：只从序列起点开始找，避免重复计算

时间复杂度：O(n)
空间复杂度：O(n)
"""

from typing import List


class Solution:
    def longestConsecutive(self, nums: List[int]) -> int:
        num_set = set(nums)
        max_len = 0

        for num in num_set:
            # 只从序列起点开始
            if num - 1 not in num_set:
                curr = num
                length = 1
                while curr + 1 in num_set:
                    curr += 1
                    length += 1
                max_len = max(max_len, length)

        return max_len


















class Solution2:
    def longestConsecutive(self, nums: List[int]) -> int:
        num_set = set(nums)  # ✅ 改名，避免和循环变量冲突
        max_len = 0

        for num in num_set:  # ✅ 遍历集合，去重
            if num - 1 not in num_set:
                count = 1  # ✅ 每个新序列重置为 1

                while num + 1 in num_set:  # ✅ 用集合查找
                    num += 1
                    count += 1
                max_len = max(max_len, count)

        return max_len