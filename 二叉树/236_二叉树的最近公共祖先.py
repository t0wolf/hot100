"""
236. 二叉树的最近公共祖先 (Lowest Common Ancestor of a Binary Tree)
https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/

题目要求：
给定一个二叉树，找到该树中两个指定节点 p 和 q 的最近公共祖先（LCA）。最近公共祖先是指对于树的两个节点，最近的同时是两者祖先的节点（一个节点也可以是它自己的祖先）。

示例：root = [3,5,1,6,2,0,8,null,null,7,4], p = 5, q = 1 → 3

思路：
递归 DFS：
- 递归终止条件：节点为空或节点就是 p 或 q，直接返回该节点
- 递归在左右子树中查找 p 和 q
- 如果 p 和 q 分别在左右子树中找到，当前节点就是最近公共祖先
- 如果只在一侧找到，返回那一侧的结果
- 如果都没找到，返回 None

理解：后序遍历的思想，从底向上查找

时间复杂度：O(n)
空间复杂度：O(h)
"""

from typing import Optional


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


class Solution:
    def lowestCommonAncestor(self, root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
        # 终止条件：空节点或找到 p/q
        if not root or root == p or root == q:
            return root

        # 在左右子树中查找
        left = self.lowestCommonAncestor(root.left, p, q)
        right = self.lowestCommonAncestor(root.right, p, q)

        # 如果左右都找到了，说明 p 和 q 分布在两侧，当前节点是 LCA
        if left and right:
            return root

        # 否则返回找到的那一侧
        return left if left else right
