"""
ResNet Block（残差块）
手撕频率：⭐⭐⭐⭐（CNN 经典结构）

思路：
残差学习：学习残差 F(x) = H(x) - x，而不是直接学习 H(x)
输出：y = F(x) + x

BasicBlock（ResNet-18/34）：
- 两个 3x3 卷积 + BN + ReLU
- 残差连接

Bottleneck（ResNet-50/101/152）：
- 1x1 卷积（降维）+ 3x3 卷积 + 1x1 卷积（升维）
- 残差连接

关键点：
- 残差连接让梯度可以直接回传，解决深层网络梯度消失问题
- 如果输入输出维度不同（stride>1 或通道数变化），需要 1x1 卷积调整维度
"""

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """ResNet-18/34 使用的基础残差块"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample  # 用于调整维度的 shortcut

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # 如果维度不匹配，调整 shortcut
        if self.downsample is not None:
            identity = self.downsample(x)

        # 残差连接
        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """ResNet-50/101/152 使用的瓶颈残差块"""
    expansion = 4

    def __init__(self, in_channels, mid_channels, stride=1, downsample=None):
        super().__init__()
        out_channels = mid_channels * self.expansion

        # 1x1 降维
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)

        # 3x3 卷积
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)

        # 1x1 升维
        self.conv3 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


# 测试
if __name__ == "__main__":
    x = torch.randn(1, 64, 32, 32)

    # BasicBlock
    block = BasicBlock(64, 64)
    out = block(x)
    print(f"BasicBlock:   {x.shape} -> {out.shape}")

    # Bottleneck
    bottleneck = Bottleneck(64, 64)
    out = bottleneck(x)
    print(f"Bottleneck:   {x.shape} -> {out.shape}")
