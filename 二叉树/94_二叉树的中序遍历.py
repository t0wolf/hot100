"""
94. 二叉树的中序遍历 (Binary Tree Inorder Traversal)
https://leetcode.cn/problems/binary-tree-inorder-traversal/

题目要求：
给定一个二叉树的根节点 root，返回它的中序遍历结果。

示例：root = [1,null,2,3] → [1,3,2]

思路：
中序遍历：左 -> 根 -> 右

递归法：简单直观
迭代法：使用栈模拟递归过程
- 一直向左走并入栈，直到最左
- 弹出节点加入结果，转向右子树

时间复杂度：O(n)
空间复杂度：O(n)
"""

from typing import Optional, List


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


# 递归法
class Solution:
    def inorderTraversal(self, root: Optional[TreeNode]) -> List[int]:
        result = []

        def dfs(node):
            if not node:
                return
            dfs(node.left)
            result.append(node.val)
            dfs(node.right)

        dfs(root)
        return result


# 迭代法（面试更推荐）
class Solution2:
    def inorderTraversal(self, root: Optional[TreeNode]) -> List[int]:
        result = []
        stack = []
        curr = root

        while curr or stack:
            # 一直向左走
            while curr:
                stack.append(curr)
                curr = curr.left
            # 弹出并访问
            curr = stack.pop()
            result.append(curr.val)
            # 转向右子树
            curr = curr.right

        return result
