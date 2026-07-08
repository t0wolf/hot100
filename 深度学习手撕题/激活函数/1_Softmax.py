"""
Softmax（数值稳定版本）
手撕频率：⭐⭐⭐⭐⭐（必考）

思路：
softmax(x_i) = exp(x_i) / sum(exp(x_j))

数值稳定版本：减去最大值防止 exp 溢出
softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))

减去最大值不影响结果（分子分母同时除以 exp(max) 会约掉），
但可以防止 exp(x) 计算时数值溢出。

关键点：
- 必须实现数值稳定版本，否则面试直接挂
- 前向传播要保存 softmax 输出，反向传播会用到
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def softmax(x, dim=-1):
    """
    数值稳定的 softmax
    Args:
        x: 任意形状的张量
        dim: 在哪个维度上做 softmax
    Returns:
        softmax 输出，shape 与 x 相同
    """
    # 减去最大值，防止 exp 溢出
    x_max = x.max(dim=dim, keepdim=True).values
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=dim, keepdim=True)


# 手写带反向传播的 Softmax
class Softmax(nn.Module):
    def forward(self, x):
        self.output = softmax(x, dim=-1)
        return self.output

    def backward(self, grad_output):
        """
        Softmax 反向传播：
        dL/dx_i = sum_j (dL/dy_j * dy_j/dx_i)
        dy_j/dx_i = y_j * (delta_ij - y_i)
        所以 dL/dx_i = y_i * (dL/dy_i - sum_j(dL/dy_j * y_j))
        """
        y = self.output
        # (batch, classes)
        dx = y * (grad_output - (grad_output * y).sum(dim=-1, keepdim=True))
        return dx


# 测试
if __name__ == "__main__":
    x = torch.randn(2, 5, requires_grad=True)

    # 手写版本
    output_custom = softmax(x.detach())

    # PyTorch 版本
    output_pytorch = F.softmax(x.detach(), dim=-1)

    print(f"Input:  {x.detach()}")
    print(f"Custom: {output_custom}")
    print(f"PyTorch: {output_pytorch}")
    print(f"Max diff: {(output_custom - output_pytorch).abs().max().item():.2e}")
    print(f"Sums: {output_custom.sum(dim=-1)}")  # 应该都是 1.0
