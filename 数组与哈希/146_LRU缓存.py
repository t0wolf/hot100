"""
146. LRU 缓存 (LRU Cache)
https://leetcode.cn/problems/lru-cache/

题目要求：
设计并实现一个满足 LRU (最近最少使用) 缓存约束的数据结构。
实现 LRUCache 类：
- LRUCache(int capacity)：以正整数作为容量 capacity 初始化 LRU 缓存
- int get(int key)：如果关键字 key 存在于缓存中，则返回关键字的值，否则返回 -1
- void put(int key, int value)：如果关键字 key 已存在，则变更其数据值 value；如果不存在，则向缓存中插入该组 key-value。当缓存容量达到上限时，应该在插入新项之前淘汰最久未使用的项
要求 get 和 put 必须以 O(1) 的时间复杂度运行。

思路：
哈希表 + 双向链表：
- 哈希表：key -> node，实现 O(1) 查找
- 双向链表：维护访问顺序，最近访问的在头部，最久未访问的在尾部
- get：如果存在，将节点移到头部，返回值
- put：如果存在，更新值并移到头部；如果不存在，创建新节点插入头部
  - 超过容量时，删除尾部节点

Python 可以直接用 OrderedDict 实现

时间复杂度：get/put 都是 O(1)
空间复杂度：O(capacity)
"""

from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity: int):
        self.cache = OrderedDict()
        self.capacity = capacity

    def get(self, key: int) -> int:
        if key not in self.cache:
            return -1
        # 移到末尾表示最近使用
        self.cache.move_to_end(key)
        return self.cache[key]

    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            # 弹出最久未使用的（头部）
            self.cache.popitem(last=False)


# 手写双向链表版本（面试可能要求）
class DLinkedNode:
    def __init__(self, key=0, val=0):
        self.key = key
        self.val = val
        self.prev = None
        self.next = None


class LRUCache2:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key -> node
        # 虚拟头尾节点，简化边界处理
        self.head = DLinkedNode()
        self.tail = DLinkedNode()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node):
        """从链表中移除节点"""
        node.prev.next = node.next
        node.next.prev = node.prev

    def _add_to_head(self, node):
        """将节点添加到头部（最近使用）"""
        node.next = self.head.next
        node.prev = self.head
        self.head.next.prev = node
        self.head.next = node

    def get(self, key: int) -> int:
        if key not in self.cache:
            return -1
        node = self.cache[key]
        self._remove(node)
        self._add_to_head(node)
        return node.val

    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            node = self.cache[key]
            node.val = value
            self._remove(node)
            self._add_to_head(node)
        else:
            node = DLinkedNode(key, value)
            self.cache[key] = node
            self._add_to_head(node)
            if len(self.cache) > self.capacity:
                # 删除尾部节点（最久未使用）
                tail_node = self.tail.prev
                self._remove(tail_node)
                del self.cache[tail_node.key]
