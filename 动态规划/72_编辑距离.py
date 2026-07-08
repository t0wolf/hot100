"""
72. 编辑距离 (Edit Distance)
https://leetcode.cn/problems/edit-distance/

题目要求：
给你两个单词 word1 和 word2，请返回将 word1 转换成 word2 所使用的最少操作数。你可以对一个单词进行三种操作：插入一个字符、删除一个字符、替换一个字符。

示例：word1 = "horse", word2 = "ros" → 3（horse → rorse → rose → ros）

思路：
二维动态规划：
- dp[i][j] 表示 word1 前 i 个字符转换成 word2 前 j 个字符所需的最少操作数
- 状态转移：
  - 如果 word1[i-1] == word2[j-1]：不需要操作，dp[i][j] = dp[i-1][j-1]
  - 否则取三种操作的最小值：
    - 插入：dp[i][j-1] + 1
    - 删除：dp[i-1][j] + 1
    - 替换：dp[i-1][j-1] + 1
- 初始化：dp[i][0] = i, dp[0][j] = j

时间复杂度：O(m*n)
空间复杂度：O(m*n)
"""


class Solution:
    def minDistance(self, word1: str, word2: str) -> int:
        m, n = len(word1), len(word2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        # 初始化边界
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if word1[i - 1] == word2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = min(
                        dp[i - 1][j] + 1,     # 删除
                        dp[i][j - 1] + 1,     # 插入
                        dp[i - 1][j - 1] + 1  # 替换
                    )

        return dp[m][n]
