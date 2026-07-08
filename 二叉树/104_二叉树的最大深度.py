"""
104. 二叉树的最大深度 (Maximum Depth of Binary Tree)
https://leetcode.cn/problems/maximum-depth-of-binary-tree/

题目要求：
给定一个二叉树 root，返回其最大深度。最大深度是从根节点到最远叶子节点的最长路径上的节点数。

示例：root = [3,9,20,null,null,15,7] → 3

思路：
递归 DFS：树的最大深度 = max(左子树深度, 右子树深度) + 1
- 递归终止条件：节点为空时返回 0
- 每层递归返回左右子树深度的较大值 + 1

也可以用 BFS 层序遍历，数层数即可

时间复杂度：O(n)
空间复杂度：O(h)，h 为树的高度
"""

from typing import Optional


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


# 递归 DFS
class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if not root:
            return 0
        return max(self.maxDepth(root.left), self.maxDepth(root.right)) + 1


# BFS 层序遍历
from collections import deque


class Solution2:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if not root:
            return 0
        queue = deque([root])
        depth = 0
        while queue:
            depth += 1
            for _ in range(len(queue)):
                node = queue.popleft()
                if node.left:
                    queue.append(node.left)
                if node.right:
                    queue.append(node.right)
        return depth
