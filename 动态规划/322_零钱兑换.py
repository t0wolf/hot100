"""
322. 零钱兑换 (Coin Change)
https://leetcode.cn/problems/coin-change/

题目要求：
给你一个整数数组 coins 表示不同面额的硬币和一个整数 amount 表示总金额。计算并返回可以凑成总金额所需的最少的硬币个数。如果没有任何一种硬币组合能组成总金额，返回 -1。每种硬币的数量是无限的。

示例：coins = [1,2,5], amount = 11 → 3（5+5+1）

思路：
完全背包变体 - 动态规划：
- dp[i] 表示凑成金额 i 需要的最少硬币数
- 状态转移：dp[i] = min(dp[i], dp[i - coin] + 1) 对每个硬币 coin
- 初始化：dp[0] = 0，其余为正无穷
- 遍历顺序：先遍历金额，再遍历硬币（或反过来都可以）

时间复杂度：O(amount * len(coins))
空间复杂度：O(amount)
"""

from typing import List


class Solution:
    def coinChange(self, coins: List[int], amount: int) -> int:
        dp = [float('inf')] * (amount + 1)
        dp[0] = 0

        for i in range(1, amount + 1):
            for coin in coins:
                if coin <= i and dp[i - coin] != float('inf'):
                    dp[i] = min(dp[i], dp[i - coin] + 1)

        return dp[amount] if dp[amount] != float('inf') else -1
