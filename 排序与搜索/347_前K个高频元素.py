"""
347. 前 K 个高频元素 (Top K Frequent Elements)
https://leetcode.cn/problems/top-k-frequent-elements/

题目要求：
给你一个整数数组 nums 和一个整数 k，请你返回其中出现频率前 k 高的元素。可以按任意顺序返回答案。要求时间复杂度优于 O(nlogn)。

示例：nums = [1,1,1,2,2,3], k = 2 → [1,2]

思路：
桶排序（最优解）：
1. 统计每个元素的频率
2. 创建桶数组，桶[i] 存储出现 i 次的元素
3. 从高频到低频遍历桶，收集前 k 个元素

也可以用堆（最小堆大小 k）或快速选择

时间复杂度：O(n)
空间复杂度：O(n)
"""

from typing import List
from collections import Counter


class Solution:
    def topKFrequent(self, nums: List[int], k: int) -> List[int]:
        count = Counter(nums)

        # 桶排序：桶[i] 存储出现 i 次的元素
        buckets = [[] for _ in range(len(nums) + 1)]
        for num, freq in count.items():
            buckets[freq].append(num)

        # 从高频到低频收集结果
        result = []
        for i in range(len(buckets) - 1, 0, -1):
            for num in buckets[i]:
                result.append(num)
                if len(result) == k:
                    return result

        return result
