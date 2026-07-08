"""
141. 环形链表 (Linked List Cycle)
https://leetcode.cn/problems/linked-list-cycle/

题目要求：
给你一个链表的头节点 head，判断链表中是否有环。如果链表中存在环，则返回 true；否则返回 false。

示例：head = [3,2,0,-4]（pos = 1，表示尾部连接到第 1 个节点）→ true

思路：
快慢指针法（Floyd 判圈算法）：
- slow 指针每次走一步，fast 指针每次走两步
- 如果链表有环，fast 最终一定会追上 slow（即两者相遇）
- 如果链表无环，fast 会先到达链表末尾（None）

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import Optional


class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


class Solution:
    def hasCycle(self, head: Optional[ListNode]) -> bool:
        slow = fast = head
        while fast and fast.next:
            slow = slow.next        # 慢指针走一步
            fast = fast.next.next   # 快指针走两步
            if slow == fast:        # 相遇说明有环
                return True
        return False                 # fast 到终点说明无环
