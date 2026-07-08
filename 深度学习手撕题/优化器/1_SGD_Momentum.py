"""
SGD with Momentum（带动量的随机梯度下降）
手撕频率：⭐⭐⭐⭐⭐

思路：
标准 SGD 的问题：梯度更新方向完全依赖当前梯度，容易震荡
Momentum 引入动量，积累历史梯度方向：
1. v_t = momentum * v_{t-1} + gradient          （动量更新）
2. theta = theta - lr * v_t                      （参数更新）

物理理解：球从山上滚下，有惯性，会沿着梯度方向加速
- 在梯度方向一致的维度上加速
- 在梯度方向不一致的维度上减速（震荡抵消）

关键点：
- momentum 通常取 0.9
- 可以加速收敛并减少震荡
"""

import torch


class SGDMomentum:
    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        # 初始化动量为 0
        self.velocities = [torch.zeros_like(p) for p in self.params]

    def step(self):
        """执行一步参数更新"""
        for i, param in enumerate(self.params):
            if param.grad is None:
                continue
            # v = momentum * v + grad
            self.velocities[i] = self.momentum * self.velocities[i] + param.grad.data
            # theta = theta - lr * v
            param.data -= self.lr * self.velocities[i]

    def zero_grad(self):
        """清零梯度"""
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()


# 测试
if __name__ == "__main__":
    # 简单的线性回归测试
    x = torch.randn(100, 1)
    y = 3 * x + 2 + torch.randn(100, 1) * 0.1

    w = torch.randn(1, 1, requires_grad=True)
    b = torch.randn(1, 1, requires_grad=True)

    optimizer = SGDMomentum([w, b], lr=0.01, momentum=0.9)

    for epoch in range(100):
        # 前向传播
        y_pred = x @ w + b
        loss = ((y_pred - y) ** 2).mean()

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()
        optimizer.zero_grad()

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, w: {w.item():.4f}, b: {b.item():.4f}")

    print(f"\nFinal: w={w.item():.4f} (target: 3.0), b={b.item():.4f} (target: 2.0)")
