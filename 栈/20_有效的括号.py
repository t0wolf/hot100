"""
20. 有效的括号 (Valid Parentheses)
https://leetcode.cn/problems/valid-parentheses/

题目要求：
给定一个只包括 '('，')'，'{'，'}'，'['，']' 的字符串 s，判断字符串是否有效。有效字符串需满足：
1. 左括号必须用相同类型的右括号闭合
2. 左括号必须以正确的顺序闭合
3. 每个右括号都有一个对应的相同类型的左括号

示例：s = "([])" → true

思路：
栈：
- 遍历字符串，遇到左括号就压入栈
- 遇到右括号时，检查栈顶是否是匹配的左括号
- 如果匹配，弹出栈顶；否则返回 False
- 遍历结束后，栈为空则有效

时间复杂度：O(n)
空间复杂度：O(n)
"""


class Solution:
    def isValid(self, s: str) -> bool:
        stack = []
        mapping = {')': '(', ']': '[', '}': '{'}

        for ch in s:
            if ch in mapping:
                # 右括号：检查栈顶
                if not stack or stack[-1] != mapping[ch]:
                    return False
                stack.pop()
            else:
                # 左括号：压入栈
                stack.append(ch)

        return not stack
