"""
560. 和为 K 的子数组 (Subarray Sum Equals K)
https://leetcode.cn/problems/subarray-sum-equals-k/

题目要求：
给定一个整数数组 nums 和一个整数 k，请你统计并返回该数组中和为 k 的子数组的个数。
子数组是数组中元素的连续非空序列。

示例：nums = [1,1,1], k = 2 → 2

思路：
前缀和 + 哈希表：
- 前缀和 pre_sum[i] = nums[0] + nums[1] + ... + nums[i-1]
- 子数组 [j, i] 的和 = pre_sum[i+1] - pre_sum[j]
- 如果 pre_sum[i+1] - pre_sum[j] = k，即 pre_sum[j] = pre_sum[i+1] - k
- 用哈希表记录每个前缀和出现的次数
- 遍历时，查找 pre_sum - k 出现了几次，累加到结果中

时间复杂度：O(n)
空间复杂度：O(n)
"""

from typing import List
from collections import defaultdict


class Solution:
    def subarraySum(self, nums: List[int], k: int) -> int:
        count = 0
        pre_sum = 0
        # 前缀和为 0 出现了 1 次（空前缀）
        seen = defaultdict(int)
        seen[0] = 1

        for num in nums:
            pre_sum += num
            # 查找有多少个前缀和满足 pre_sum - k
            if pre_sum - k in seen:
                count += seen[pre_sum - k]
            seen[pre_sum] += 1
        
        return count
 1 2 3 4   k =3
# seen[1] = 1
# presum = 3     presum -3 = 0  in seen    count += 1    seen[3] =1 
# presum = 6     6-3  in seen   count+=1   2   
#presum = 10    10-3 


