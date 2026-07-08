"""
Positional Encoding（位置编码）
手撕频率：⭐⭐⭐⭐

思路：
Transformer 没有递归或卷积，需要额外注入位置信息
使用正弦/余弦函数生成位置编码：
- PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
- PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

为什么用正弦余弦？
- 不同位置的编码可以通过线性变换互相转换
- 可以外推到训练时未见过的更长序列

关键点：
- 位置编码是固定的，不需要学习
- 将位置编码加到输入嵌入上
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        # 创建位置编码矩阵 (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        # 偶数位置用 sin，奇数位置用 cos
        pe[:, 0::2] = torch.sin(position * div_term)  # sin
        pe[:, 1::2] = torch.cos(position * div_term)  # cos

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)  # 不作为模型参数

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x + positional encoding
        """
        return x + self.pe[:, :x.size(1), :]


# 测试
if __name__ == "__main__":
    d_model, seq_len, batch = 64, 100, 2
    x = torch.randn(batch, seq_len, d_model)
    pe = PositionalEncoding(d_model)
    output = pe(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")
