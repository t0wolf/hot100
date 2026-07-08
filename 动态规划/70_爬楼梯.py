"""
70. 爬楼梯 (Climbing Stairs)
https://leetcode.cn/problems/climbing-stairs/

题目要求：
假设你正在爬楼梯，需要 n 阶你才能到达楼顶。每次你可以爬 1 或 2 个台阶，你有多少种不同的方法可以爬到楼顶？

示例：n = 3 → 3（1+1+1, 1+2, 2+1）

思路：
动态规划：到达第 n 阶的方法数 = 到达第 n-1 阶 + 到达第 n-2 阶
- dp[i] = dp[i-1] + dp[i-2]
- 本质就是斐波那契数列
- 空间优化：只需要两个变量

时间复杂度：O(n)
空间复杂度：O(1)
"""


class Solution:
    def climbStairs(self, n: int) -> int:
        if n <= 2:
            return n
        a, b = 1, 2
        for _ in range(3, n + 1):
            a, b = b, a + b
        return b
