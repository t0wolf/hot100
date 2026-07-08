"""
155. 最小栈 (Min Stack)
https://leetcode.cn/problems/min-stack/

题目要求：
设计一个支持 push，pop，top 操作，并能在常数时间内检索到最小元素的栈。实现 MinStack 类：
- MinStack() 初始化堆栈对象
- void push(int val) 将元素推入堆栈
- void pop() 删除堆栈顶部的元素
- int top() 获取堆栈顶部的元素
- int getMin() 获取堆栈中的最小元素

思路：
辅助栈：
- 主栈正常存储所有元素
- 辅助栈存储当前主栈中的最小值
- 每次 push 时，辅助栈压入 min(x, 辅助栈栈顶)
- 每次 pop 时，辅助栈也弹出
- getMin 直接返回辅助栈栈顶

时间复杂度：所有操作 O(1)
空间复杂度：O(n)
"""


class MinStack:
    def __init__(self):
        self.stack = []
        self.min_stack = []  # 辅助栈，存储当前最小值

    def push(self, val: int) -> None:
        self.stack.append(val)
        if not self.min_stack:
            self.min_stack.append(val)
        else:
            self.min_stack.append(min(val, self.min_stack[-1]))

    def pop(self) -> None:
        self.stack.pop()
        self.min_stack.pop()

    def top(self) -> int:
        return self.stack[-1]

    def getMin(self) -> int:
        return self.min_stack[-1]
