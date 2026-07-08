"""
Batch Normalization（批归一化）
手撕频率：⭐⭐⭐⭐

思路：
对每个 channel，在 batch 维度上进行归一化：
1. 计算每个 channel 在 batch 上的均值和方差
2. 归一化：(x - mean) / sqrt(var + eps)
3. 缩放平移：gamma * x_norm + beta

训练时：用当前 batch 的均值方差
推理时：用训练时累积的移动平均均值方差

关键点：
- 训练和推理行为不同（需要区分）
- running_mean 和 running_var 是移动平均，不参与梯度计算
- momentum 控制移动平均的更新速度
"""

import torch
import torch.nn as nn


class BatchNorm(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum

        # 可学习参数
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

        # 移动平均（不参与梯度计算）
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        """
        Args:
            x: (batch, channels, height, width) 对于 2D
        Returns:
            归一化后的 x
        """
        if self.training:
            # 训练时：用当前 batch 的统计量
            # 对 batch, height, width 维度求均值方差
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)

            # 更新移动平均
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean.detach()
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var.detach()
        else:
            # 推理时：用移动平均
            mean = self.running_mean
            var = self.running_var

        # 归一化：(batch, C, H, W) 需要 reshape mean/var 为 (1, C, 1, 1)
        x_norm = (x - mean.view(1, -1, 1, 1)) / torch.sqrt(var.view(1, -1, 1, 1) + self.eps)

        return self.gamma.view(1, -1, 1, 1) * x_norm + self.beta.view(1, -1, 1, 1)


# 测试
if __name__ == "__main__":
    batch, channels, h, w = 4, 3, 32, 32
    x = torch.randn(batch, channels, h, w)

    bn = BatchNorm(channels)
    bn.train()
    output = bn(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Running mean: {bn.running_mean}")
