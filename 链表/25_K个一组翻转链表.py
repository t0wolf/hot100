"""
25. K 个一组翻转链表 (Reverse Nodes in k-Group)
https://leetcode.cn/problems/reverse-nodes-in-k-group/

题目要求：
给你链表的头节点 head，每 k 个节点一组进行翻转，请你返回修改后的链表。
k 是一个正整数，其值小于或等于链表的长度。如果节点总数不是 k 的整数倍，请将最后剩余的节点保持原有顺序。

示例：head = [1,2,3,4,5], k = 2 → [2,1,4,3,5]

思路：
分组翻转：
1. 先统计链表长度，确定可以翻转的组数
2. 使用虚拟头节点 dummy 简化边界处理
3. 对每组 k 个节点进行翻转：
   - 记录当前组的前一个节点 pre 和当前组的起始节点 start
   - 翻转 start 到 start+k-1 这 k 个节点
   - 翻转后 start 变成尾部，连接下一组的头部
   - 更新 pre 和 start 指针到下一组的起始位置
4. 不足 k 个的节点保持原样

时间复杂度：O(n)
空间复杂度：O(1)
"""

from typing import Optional


class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


class Solution:
    def reverseKGroup(self, head: Optional[ListNode], k: int) -> Optional[ListNode]:
        # 统计链表长度
        n = 0
        curr = head
        while curr:
            n += 1
            curr = curr.next

        dummy = ListNode(0, head)
        pre = dummy

        # 每次处理一组 k 个节点
        while n >= k:
            # 翻转这一组的 k 个节点
            # 使用头插法：将后面的节点依次插到这一组的最前面
            curr = pre.next
            for _ in range(k - 1):
                next_node = curr.next
                curr.next = next_node.next
                next_node.next = pre.next
                pre.next = next_node

            # pre 移动到下一组的前一个位置（即当前组翻转后的尾部）
            pre = curr
            n -= k

        return dummy.next
