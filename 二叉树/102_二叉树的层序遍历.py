"""
102. 二叉树的层序遍历 (Binary Tree Level Order Traversal)
https://leetcode.cn/problems/binary-tree-level-order-traversal/

题目要求：
给你二叉树的根节点 root，返回其节点值的层序遍历（即逐层地从左到右访问所有节点）。

示例：root = [3,9,20,null,null,15,7] → [[3],[9,20],[15,7]]

思路：
BFS 层序遍历：
- 使用队列存储当前层的节点
- 每次处理一层：记录当前队列长度，依次弹出节点并加入其子节点
- 将每层的节点值收集到一个列表中

时间复杂度：O(n)
空间复杂度：O(n)
"""

from typing import Optional, List
from collections import deque


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


class Solution:
    def levelOrder(self, root: Optional[TreeNode]) -> List[List[int]]:
        if not root:
            return []

        result = []
        queue = deque([root])

        while queue:
            level = []
            for _ in range(len(queue)):
                node = queue.popleft()
                level.append(node.val)
                if node.left:
                    queue.append(node.left)
                if node.right:
                    queue.append(node.right)
            result.append(level)

        return result
