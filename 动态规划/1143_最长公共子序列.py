"""
1143. 最长公共子序列 (Longest Common Subsequence)
https://leetcode.cn/problems/longest-common-subsequence/

题目要求：
给定两个字符串 text1 和 text2，返回这两个字符串的最长公共子序列的长度。如果不存在公共子序列，返回 0。子序列是指不改变剩余字符顺序的情况下，删除某些字符（也可以不删除）后组成的新字符串。

示例：text1 = "abcde", text2 = "ace" → 3（最长公共子序列是 "ace"）

思路：
二维动态规划：
- dp[i][j] 表示 text1 前 i 个字符和 text2 前 j 个字符的最长公共子序列长度
- 状态转移：
  - 如果 text1[i-1] == text2[j-1]：dp[i][j] = dp[i-1][j-1] + 1
  - 否则：dp[i][j] = max(dp[i-1][j], dp[i][j-1])
- 初始化：dp[0][j] = 0, dp[i][0] = 0

时间复杂度：O(m*n)
空间复杂度：O(m*n)，可优化到 O(min(m,n))
"""

from typing import List


class Solution:
    def longestCommonSubsequence(self, text1: str, text2: str) -> int:
        m, n = len(text1), len(text2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if text1[i - 1] == text2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        return dp[m][n]
