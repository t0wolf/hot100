"""
3. 无重复字符的最长子串 (Longest Substring Without Repeating Characters)
https://leetcode.cn/problems/longest-substring-without-repeating-characters/

题目要求：
给定一个字符串 s，请你找出其中不含有重复字符的最长子串的长度。

示例：s = "abcabcbb" → 3（"abc"）

思路：
滑动窗口：
- 维护一个窗口 [left, right]，窗口内没有重复字符
- right 向右扩展，如果 s[right] 已在窗口中，收缩 left
- 用哈希表记录每个字符最后出现的位置
- 当遇到重复字符时，left 直接跳到重复字符上次出现位置的下一个位置
- 维护最大窗口长度

时间复杂度：O(n)
空间复杂度：O(min(m, n))，m 是字符集大小
"""


class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        char_index = {}  # 字符 -> 最后出现的位置
        left = 0
        max_len = 0

        for right, ch in enumerate(s):
            # 如果字符已出现且在窗口内，收缩左边界
            if ch in char_index and char_index[ch] >= left:
                left = char_index[ch] + 1
            char_index[ch] = right
            max_len = max(max_len, right - left + 1)

        return max_len
    






























class Solution:
    def longestChain(self, s:str)->int:
        char_index = {}
        left = 0
        maxlen = 0
        for right, char in enumerate(s):
            if char in char_index and char_index[char] >= left:
                #更新左边界
                left =  char_index[char] + 1
            char_index[char]  = right
            maxlen = max(maxlen, right - left + 1)
        return maxlen