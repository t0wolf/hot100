"""
21. 合并两个有序链表 (Merge Two Sorted Lists)
https://leetcode.cn/problems/merge-two-sorted-lists/

题目要求：
将两个升序链表合并为一个新的升序链表并返回。新链表是通过拼接给定的两个链表的所有节点组成的。

示例：list1 = [1,2,4], list2 = [1,3,4] → [1,1,2,3,4,4]

思路：
双指针法：创建一个虚拟头节点 dummy，用指针 tail 记录合并后链表的尾部
- 比较两个链表当前节点的值，将较小的节点接到 tail 后面
- 移动被选中链表的指针和 tail 指针
- 当一个链表遍历完，直接将另一个链表剩余部分接到 tail 后面
- 返回 dummy.next 即为合并后的链表头

时间复杂度：O(n + m)
空间复杂度：O(1)
"""

from typing import Optional


class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


class Solution:
    def mergeTwoLists(self, list1: Optional[ListNode], list2: Optional[ListNode]) -> Optional[ListNode]:
        dummy = ListNode(-1)  # 虚拟头节点
        tail = dummy

        while list1 and list2:
            if list1.val <= list2.val:
                tail.next = list1
                list1 = list1.next
            else:
                tail.next = list2
                list2 = list2.next
            tail = tail.next

        # 连接剩余部分
        tail.next = list1 if list1 else list2

        return dummy.next
