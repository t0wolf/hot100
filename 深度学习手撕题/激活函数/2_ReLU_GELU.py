"""
ReLU 和 GELU 激活函数
手撕频率：⭐⭐⭐⭐

ReLU: f(x) = max(0, x)
- 优点：计算简单，缓解梯度消失
- 缺点：Dead ReLU（负区间梯度为 0）

GELU: f(x) = x * Φ(x)，其中 Φ 是标准正态分布的 CDF
- 近似公式：f(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
- Transformer/LLM 中最常用（BERT、GPT、LLaMA）
- 平滑的 ReLU，负区间有小的非零梯度

Sigmoid: f(x) = 1 / (1 + exp(-x))
- 输出范围 (0, 1)
- 二分类最后一层常用
"""

import torch
import torch.nn as nn
import math


class ReLU(nn.Module):
    def forward(self, x):
        return torch.max(torch.zeros_like(x), x)


class GELU(nn.Module):
    def forward(self, x):
        # 近似公式
        return 0.5 * x * (1 + torch.tanh(
            math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))
        ))


class Sigmoid(nn.Module):
    def forward(self, x):
        return 1 / (1 + torch.exp(-x))


# 测试
if __name__ == "__main__":
    x = torch.linspace(-3, 3, 10)

    relu = ReLU()
    gelu = GELU()
    sigmoid = Sigmoid()

    print(f"x:      {x.tolist()}")
    print(f"ReLU:   {relu(x).tolist()}")
    print(f"GELU:   {gelu(x).tolist()}")
    print(f"Sigmoid:{sigmoid(x).tolist()}")

    # 对比 PyTorch 版本
    print(f"\nGELU max diff: {(gelu(x) - torch.nn.functional.gelu(x)).abs().max().item():.2e}")
