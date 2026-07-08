"""
142. 环形链表 II (Linked List Cycle II)
https://leetcode.cn/problems/linked-list-cycle-ii/

题目要求：
给定一个链表的头节点 head，返回链表开始入环的第一个节点。如果链表无环，则返回 null。
不允许修改链表。

示例：head = [3,2,0,-4]（pos = 1）→ 返回索引为 1 的节点

思路：
快慢指针法（Floyd 判圈算法）：
1. 第一阶段：slow 走一步，fast 走两步，找到相遇点
2. 第二阶段：将一个指针移到 head，两个指针都每次走一步
3. 再次相遇的位置就是环的入口

数学证明：
- 设头到环入口距离为 a，环入口到相遇点距离为 b，环长为 c
- slow 走了 a + b，fast 走了 a + b + n*c（n 圈）
- 因为 fast 速度是 slow 的 2 倍：2(a + b) = a + b + n*c
- 所以 a = n*c - b = (n-1)*c + (c-b)
- 即从 head 走 a 步 = 从相遇点走 (c-b) 步到环入口

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import Optional


class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


class Solution:
    def detectCycle(self, head: Optional[ListNode]) -> Optional[ListNode]:
        slow = fast = head

        # 第一阶段：找相遇点
        while fast and fast.next:
            slow = slow.next
            fast = fast.next.next
            if slow == fast:
                # 第二阶段：找环入口
                p = head
                while p != slow:
                    p = p.next
                    slow = slow.next
                return p

        return None  # 无环
