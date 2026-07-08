"""
543. 二叉树的直径 (Diameter of Binary Tree)
https://leetcode.cn/problems/diameter-of-binary-tree/

题目要求：
给你一棵二叉树的根节点，返回该树的直径。二叉树的直径是指树中任意两个节点之间最长路径的长度（这条路径可能经过也可能不经过根节点 root）。两节点之间路径的长度是以它们之间边的数目表示。

示例：root = [1,2,3,4,5] → 3（路径 [4,2,1,3] 或 [5,2,1,3]）

思路：
DFS 递归：直径 = 经过某个节点的最长路径 = 左子树深度 + 右子树深度
- 维护一个全局变量 max_diameter 记录最大直径
- 对每个节点，计算其左子树深度和右子树深度
- 更新 max_diameter = max(max_diameter, left_depth + right_depth)
- 返回该节点的深度 = max(left_depth, right_depth) + 1

关键：直径不一定经过根节点，所以需要遍历所有节点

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
    def diameterOfBinaryTree(self, root: Optional[TreeNode]) -> int:
        self.max_diameter = 0

        def depth(node):
            if not node:
                return 0
            left_depth = depth(node.left)
            right_depth = depth(node.right)
            # 更新最大直径
            self.max_diameter = max(self.max_diameter, left_depth + right_depth)
            # 返回当前节点的深度
            return max(left_depth, right_depth) + 1

        depth(root)
        return self.max_diameter
