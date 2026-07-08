"""
438. 找到字符串中所有字母异位词 (Find All Anagrams in a String)
https://leetcode.cn/problems/find-all-anagrams-in-a-string/

题目要求：
给定两个字符串 s 和 p，找到 s 中所有 p 的异位词的子串，返回这些子串的起始索引。异位词指由相同字母重排列形成的字符串（包括相同的字符串）。

示例：s = "cbaebabacd", p = "abc" → [0,6]

思路：
滑动窗口 + 频率统计：
- 维护一个大小为 len(p) 的滑动窗口
- 用两个数组统计窗口内和 p 中每个字符的频率
- 当两个频率数组相等时，说明找到了一个异位词
- 优化：用一个 diff 计数器记录有多少个字符频率不同
  - 只有当 diff == 0 时才是异位词
  - 每次滑动窗口只更新进入和离开的字符，O(1) 更新 diff

时间复杂度：O(n)
空间复杂度：O(1)（字符集固定为 26 个小写字母）
"""

from typing import List
from collections import Counter  

    # 请选择 Python3 提交代码，而不是 Python
    #
    # 思路：滑动窗口 + Counter 频率比较
    #
    # 核心思想：
    #   异位词 = 字母种类和数量完全相同，只是顺序不同
    #   所以只要窗口内字母频率 == p 的字母频率，就是异位词
    #
    # 步骤：
    #   1. 用 Counter(p) 统计 p 的字母频率
    #   2. 维护固定大小为 len(p) 的滑动窗口
    #   3. 窗口右移时，右边字母进入，左边字母离开
    #   4. 用 Counter 统计窗口内字母频率
    #   5. 当 cnt_s == cnt_p 时，找到一个异位词
    #
    # 示例：s = "cbaebabacd", p = "abc"
    #   窗口 "cba" → 频率 {c:1,b:1,a:1} == {a:1,b:1,c:1} → 异位词，下标0
    #   窗口 "eba" → 频率 {e:1,b:1,a:1} ≠ {a:1,b:1,c:1} → 不是
    #   ...
    #   窗口 "bac" → 频率 {b:1,a:1,c:1} == {a:1,b:1,c:1} → 异位词，下标6
    #
    # 时间复杂度：O(n)，空间复杂度：O(1)（最多26个字母）

class Solution:
    def findAnagrams(self, s: str, p: str) -> List[int]:
        cnt_p = Counter(p)  # 统计 p 的每种字母的出现次数
        cnt_s = Counter()  # 统计 s 的长为 len(p) 的子串 t 的每种字母的出现次数
        ans = []

        for right, c in enumerate(s):
            cnt_s[c] += 1  # 右端点字母进入窗口

            left = right - len(p) + 1
            if left < 0:  # 窗口长度不足 len(p)
                continue

            if cnt_s == cnt_p:  # t 和 p 的每种字母的出现次数都相同
                ans.append(left)  # t 左端点下标加入答案

            cnt_s[s[left]] -= 1  # 左端点字母离开窗口

        return ans






class  solution:
    def  findyiwei(self, s: str,p:str) -> int:
        ans = []
        num_p = Counter(p)
        num_s = Counter()
        left = 0
        for c, char in enumerate(s):
            num_s[char] += 1

            if c - left + 1 < len(p):
                continue
            if num_p == num_s:
                ans.append(left)
            
            num_s[s[left]] -=1
            left += 1
        return  ans
