"""
206. 反转链表 (Reverse Linked List)
https://leetcode.cn/problems/reverse-linked-list/

题目要求：
给你单链表的头节点 head，请你反转链表，并返回反转后的链表。

示例：head = [1,2,3,4,5] → [5,4,3,2,1]

思路：
迭代法：使用三个指针 prev, curr, next 逐步反转每个节点的指向
- prev 记录已反转部分的头节点，初始为 None
- curr 记录当前正在处理的节点
- 每次将 curr.next 指向 prev，然后三个指针都前进一步
- 当 curr 为空时，prev 就是新的头节点

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import Optional


class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


class Solution:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        prev, curr = None, head
        while curr:
            next_temp = curr.next  # 暂存下一个节点
            curr.next = prev       # 反转指向
            prev = curr            # prev 前进
            curr = next_temp       # curr 前进
        return prev


# 递归解法
class Solution2:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        # 递归终止条件：空链表或只有一个节点
        if not head or not head.next:
            return head
        # 递归反转后面的链表，new_head 是反转后的头节点
        new_head = self.reverseList(head.next)
        # 将下一个节点的 next 指向自己，完成反转
        head.next.next = head
        # 断开原来的指向
        head.next = None
        return new_head
