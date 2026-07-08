"""
49. 字母异位词分组 (Group Anagrams)
https://leetcode.cn/problems/group-anagrams/

题目要求：
给定一个字符串数组 strs，将字母异位词组合在一起，可以按任意顺序返回答案。
字母异位词是指字母相同但排列不同的字符串。

示例：strs = ["eat","tea","tan","ate","nat","bat"] → [["bat"],["nat","tan"],["ate","eat","tea"]]

思路：
哈希表 + 排序：
- 对每个字符串排序后作为 key，相同 key 的字符串就是异位词
- 例如 "eat" 和 "tea" 排序后都是 "aet"
- 用 defaultdict(list) 存储

时间复杂度：O(n * k * logk)，n 是字符串数量，k 是字符串最大长度
空间复杂度：O(n * k)
"""

from typing import List
from collections import defaultdict


class Solution:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        groups = defaultdict(list)
        for s in strs:
            key = ''.join(sorted(s))
            groups[key].append(s)
        return list(groups.values())
        