"""
Adam 优化器（Adaptive Moment Estimation）
手撕频率：⭐⭐⭐⭐⭐（最常用的优化器）

思路：
结合 Momentum（一阶矩）和 RMSProp（二阶矩）：
1. m_t = beta1 * m_{t-1} + (1 - beta1) * g_t         （一阶矩，梯度的指数移动平均）
2. v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2        （二阶矩，梯度平方的指数移动平均）
3. m_hat = m_t / (1 - beta1^t)                         （偏差校正）
4. v_hat = v_t / (1 - beta2^t)                         （偏差校正）
5. theta = theta - lr * m_hat / (sqrt(v_hat) + eps)    （参数更新）

为什么需要偏差校正？
- 初始化 m=0, v=0，前几步的估计偏向 0
- 除以 (1 - beta^t) 可以修正这个偏差
- t 很大时，偏差校正接近 1，影响很小

关键点：
- beta1=0.9, beta2=0.999, eps=1e-8 是常用默认值
- 自适应学习率：梯度大的参数学习率自动变小
"""

import torch


class Adam:
    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

        # 初始化一阶矩和二阶矩
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        """执行一步参数更新"""
        self.t += 1

        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            g = param.grad.data

            # 更新一阶矩和二阶矩
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g ** 2

            # 偏差校正
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # 参数更新
            param.data -= self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        """清零梯度"""
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()


# 测试
if __name__ == "__main__":
    x = torch.randn(100, 1)
    y = 3 * x + 2 + torch.randn(100, 1) * 0.1

    w = torch.randn(1, 1, requires_grad=True)
    b = torch.randn(1, 1, requires_grad=True)

    optimizer = Adam([w, b], lr=0.01)

    for epoch in range(200):
        y_pred = x @ w + b
        loss = ((y_pred - y) ** 2).mean()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if (epoch + 1) % 40 == 0:
            print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}, w: {w.item():.4f}, b: {b.item():.4f}")

    print(f"\nFinal: w={w.item():.4f} (target: 3.0), b={b.item():.4f} (target: 2.0)")
