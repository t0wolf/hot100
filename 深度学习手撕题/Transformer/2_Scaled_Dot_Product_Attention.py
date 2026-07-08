"""
Scaled Dot-Product Attention（缩放点积注意力）
手撕频率：⭐⭐⭐⭐⭐

思路：
1. 计算 Q 和 K 的点积，得到注意力分数
2. 除以 sqrt(d_k) 进行缩放（防止点积过大导致 softmax 饱和）
3. 可选：应用 mask（如 causal mask 用于自回归模型）
4. 通过 softmax 得到注意力权重
5. 用注意力权重对 V 加权求和

公式：Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

关键点：
- 为什么要除以 sqrt(d_k)？当 d_k 很大时，点积的方差也会很大，
  导致 softmax 的输入值很大，梯度趋近于 0（softmax 饱和区）
"""

import torch
import torch.nn.functional as F
import math


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Args:
        Q: (batch, num_heads, seq_len, d_k)
        K: (batch, num_heads, seq_len, d_k)
        V: (batch, num_heads, seq_len, d_v)
        mask: (batch, 1, 1, seq_len) 或 (batch, 1, seq_len, seq_len)
    Returns:
        output: (batch, num_heads, seq_len, d_v)
        attn_weights: (batch, num_heads, seq_len, seq_len)
    """
    d_k = Q.size(-1)

    # 计算注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # 应用 mask
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # softmax 归一化
    attn_weights = F.softmax(scores, dim=-1)

    # 加权求和
    output = torch.matmul(attn_weights, V)

    return output, attn_weights


# 测试
if __name__ == "__main__":
    batch, heads, seq_len, d_k = 2, 8, 10, 64
    Q = torch.randn(batch, heads, seq_len, d_k)
    K = torch.randn(batch, heads, seq_len, d_k)
    V = torch.randn(batch, heads, seq_len, d_k)

    # 因果 mask（上三角为 0，下三角和对角线为 1）
    causal_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)

    output, weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
    print(f"Output shape: {output.shape}")   # (2, 8, 10, 64)
    print(f"Weights shape: {weights.shape}") # (2, 8, 10, 10)
