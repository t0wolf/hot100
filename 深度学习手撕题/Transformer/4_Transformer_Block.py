"""
Transformer Block（Transformer 编码器块）
手撕频率：⭐⭐⭐⭐

思路：
一个 Transformer Encoder Block 包含：
1. Multi-Head Self-Attention
2. Add & Norm（残差连接 + LayerNorm）
3. Feed-Forward Network（两层 MLP）
4. Add & Norm

数据流：
x -> LayerNorm(x + MultiHeadAttention(x, x, x))
  -> LayerNorm(x + FFN(x))

关键点：
- 残差连接：缓解梯度消失，让深层网络可训练
- LayerNorm：稳定训练，加速收敛
- FFN：两层线性变换 + 激活函数，中间维度通常是 d_model 的 4 倍
- Pre-Norm vs Post-Norm：现代模型多用 Pre-Norm（先 LN 再 Attention）
"""

import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        d_ff = d_ff or d_model * 4

        # Multi-Head Attention
        self.attention = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Args:
            x: (batch, seq_len, d_model)
            mask: optional attention mask
        Returns:
            (batch, seq_len, d_model)
        """
        # 1. Multi-Head Attention + Residual + LayerNorm
        attn_output, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # 2. FFN + Residual + LayerNorm
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_output))

        return x


# 测试
if __name__ == "__main__":
    batch, seq_len, d_model, num_heads = 2, 10, 64, 8
    x = torch.randn(batch, seq_len, d_model)
    block = TransformerBlock(d_model, num_heads)
    output = block(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")
