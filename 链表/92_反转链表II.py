"""
92. 反转链表 II (Reverse Linked List II)
https://leetcode.cn/problems/reverse-linked-list-ii/

题目要求：
给你单链表的头指针 head 和两个整数 left 和 right，其中 left <= right。请你反转从位置 left 到位置 right 的链表节点，返回反转后的链表。

示例：head = [1,2,3,4,5], left = 2, right = 4 → [1,4,3,2,5]

思路：
头插法：只遍历一次完成反转
1. 使用虚拟头节点 dummy，让 pre 指向第 left-1 个节点
2. curr 指向第 left 个节点（待反转区域的第一个节点）
3. 对于 [left, right] 范围内的每个节点，使用头插法：
   - 将 curr.next（即下一个待处理节点）摘出来
   - 插到 pre.next 的位置（即反转区域的最前面）
   - 这样节点顺序就反过来了
4. 遍历 right - left 次完成反转

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import Optional


class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


class Solution:
    def reverseBetween(self, head: Optional[ListNode], left: int, right: int) -> Optional[ListNode]:
        dummy = ListNode(0, head)
        pre = dummy

        # 移动 pre 到第 left-1 个节点
        for _ in range(left - 1):
            pre = pre.next

        # curr 指向第 left 个节点
        curr = pre.next

        # 头插法，执行 right - left 次
        for _ in range(right - left):
            next_node = curr.next
            curr.next = next_node.next
            next_node.next = pre.next
            pre.next = next_node

        return dummy.next
