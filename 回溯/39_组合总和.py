"""
39. 组合总和 (Combination Sum)
https://leetcode.cn/problems/combination-sum/

题目要求：
给你一个无重复元素的整数数组 candidates 和一个目标整数 target，找出 candidates 中可以使数字和为目标数 target 的所有不同组合。candidates 中的同一个数字可以无限制重复被选取。如果至少一个数字的被选数量不同，则两种组合是不同的。

示例：candidates = [2,3,6,7], target = 7 → [[2,2,3],[7]]

思路：
回溯法：
- candidates 中的数字可以无限次使用
- 维护当前路径 path 和剩余目标值 remain
- 每次从 start 开始选择，避免重复组合
- 剪枝：如果当前数大于 remain，跳过
- 排序后可以提前终止

时间复杂度：O(S)，S 是所有可行解的长度之和
空间复杂度：O(target)
"""

from typing import List


class Solution:
    def combinationSum(self, candidates: List[int], target: int) -> List[List[int]]:
        result = []
        path = []
        candidates.sort()  # 排序便于剪枝

        def backtrack(start, remain):
            if remain == 0:
                result.append(path[:])
                return

            for i in range(start, len(candidates)):
                # 剪枝：当前数已经大于剩余目标值
                if candidates[i] > remain:
                    break
                path.append(candidates[i])
                # 可以重复使用，所以还是 i
                backtrack(i, remain - candidates[i])
                path.pop()

        backtrack(0, target)
        return result
