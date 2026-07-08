"""
Conv2d（二维卷积）
手撕频率：⭐⭐⭐⭐⭐（CNN 基础必考）

思路：
卷积操作：在输入特征图上滑动卷积核，对应位置相乘再求和
1. 对于输出的每个位置 (i, j)，在输入上取对应的 patch
2. patch 与卷积核做逐元素相乘再求和
3. 加上偏置

输出尺寸计算：
H_out = (H_in + 2*padding - kernel_size) / stride + 1

关键点：
- 多输入通道：每个通道独立卷积，结果求和
- 多输出通道：每个输出通道有独立的卷积核
- 用 im2col 可以将卷积转为矩阵乘法（高效实现）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding

        # 卷积核权重: (out_channels, in_channels, kH, kW)
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, *self.kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

        # Kaiming 初始化
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        """
        Args:
            x: (batch, in_channels, H, W)
        Returns:
            (batch, out_channels, H_out, W_out)
        """
        batch, _, H, W = x.shape
        kH, kW = self.kernel_size

        # 计算输出尺寸
        H_out = (H + 2 * self.padding - kH) // self.stride + 1
        W_out = (W + 2 * self.padding - kW) // self.stride + 1

        # padding
        if self.padding > 0:
            x = F.pad(x, [self.padding] * 4)

        # 手动实现卷积（嵌套循环版本，面试用）
        output = torch.zeros(batch, self.out_channels, H_out, W_out)

        for i in range(H_out):
            for j in range(W_out):
                # 取出输入 patch: (batch, in_channels, kH, kW)
                h_start = i * self.stride
                w_start = j * self.stride
                patch = x[:, :, h_start:h_start+kH, w_start:w_start+kW]

                # 卷积：对每个输出通道
                for c_out in range(self.out_channels):
                    # patch * weight 求和 + bias
                    output[:, c_out, i, j] = (
                        (patch * self.weight[c_out]).sum(dim=(1, 2, 3)) + self.bias[c_out]
                    )

        return output


# 测试
if __name__ == "__main__":
    batch, in_c, h, w = 1, 3, 8, 8
    out_c, kernel_size, stride, padding = 16, 3, 1, 1

    x = torch.randn(batch, in_c, h, w)

    # 手写版本
    conv = Conv2d(in_c, out_c, kernel_size, stride, padding)
    output_custom = conv(x)

    # PyTorch 版本（共享权重）
    conv_pytorch = nn.Conv2d(in_c, out_c, kernel_size, stride, padding)
    conv_pytorch.weight.data = conv.weight.data.clone()
    conv_pytorch.bias.data = conv.bias.data.clone()
    output_pytorch = conv_pytorch(x)

    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output_custom.shape}")
    print(f"Max diff:     {(output_custom - output_pytorch).abs().max().item():.2e}")
