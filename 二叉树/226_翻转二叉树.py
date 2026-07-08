"""
226. 翻转二叉树 (Invert Binary Tree)
https://leetcode.cn/problems/invert-binary-tree/

题目要求：
给你一棵二叉树的根节点 root，翻转这棵二叉树，并返回其根节点。翻转是指将每个节点的左右子树交换。

示例：root = [4,2,7,1,3,6,9] → [4,7,2,9,6,3,1]

思路：
递归 DFS：自底向上翻转
- 对每个节点，先递归翻转其左右子树
- 然后交换左右子节点
- 终止条件：节点为空时返回 None

也可以用 BFS 层序遍历，逐层交换左右子节点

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
    def invertTree(self, root: Optional[TreeNode]) -> Optional[TreeNode]:
        if not root:
            return None
        # 先递归翻转左右子树
        left = self.invertTree(root.left)
        right = self.invertTree(root.right)
        # 再交换左右子节点
        root.left = right
        root.right = left
        return root
