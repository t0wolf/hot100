"""
Multi-Head Attention（多头注意力机制）
手撕频率：⭐⭐⭐⭐⭐（字节、阿里、百度必考）

思路：
1. 将输入 Q, K, V 分别通过三个线性变换得到 Q', K', V'
2. 将 Q', K', V' 拆分成 num_heads 个头（在 head_dim 维度上拆分）
3. 每个头独立计算 Scaled Dot-Product Attention
4. 拼接所有头的输出，通过一个线性变换得到最终输出

Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

关键点：
- 除以 sqrt(d_k) 防止点积过大导致 softmax 梯度消失
- 多头可以让模型在不同子空间学习不同的注意力模式
- reshape 和 transpose 的顺序很重要
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        """
        Args:
            d_model: 模型维度
            num_heads: 注意力头数
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads  # 每个头的维度

        # Q, K, V 的线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 输出的线性变换
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
     
        d_k = Q.size(-1)
        # 计算注意力分数: Q @ K^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        # 应用 mask（例如 causal mask 或 padding mask）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # softmax 归一化
        attn_weights = F.softmax(scores, dim=-1)

        # 加权求和
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

    def forward(self, Q, K, V, mask=None):
        """
        Args:
            Q: (batch, seq_len, d_model)
            K: (batch, seq_len, d_model)
            V: (batch, seq_len, d_model)
            mask: optional
        Returns:
            output: (batch, seq_len, d_model)
            attn_weights: (batch, num_heads, seq_len, seq_len)
        """
        batch_size = Q.size(0)

        # 1. 线性变换
        Q = self.W_q(Q)  # (batch, seq_len, d_model)
        K = self.W_k(K)
        V = self.W_v(V)

        # 2. 拆分成多头: (batch, seq_len, d_model) -> (batch, num_heads, seq_len, head_dim)
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. 计算注意力
        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V, mask)

        # 4. 拼接多头: (batch, num_heads, seq_len, head_dim) -> (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # 5. 输出线性变换
        output = self.W_o(attn_output)

        return output, attn_weights


# 测试
if __name__ == "__main__":
    batch_size, seq_len, d_model, num_heads = 2, 10, 64, 8
    x = torch.randn(batch_size, seq_len, d_model)
    mha = MultiHeadAttention(d_model, num_heads)
    output, weights = mha(x, x, x)
    print(f"Input shape:  {x.shape}")        # (2, 10, 64)
    print(f"Output shape: {output.shape}")    # (2, 10, 64)
    print(f"Weights shape: {weights.shape}")  # (2, 8, 10, 10)




import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # QKV 三个线性层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 输出投影
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        # 1. 线性变换得到 Q, K, V
        Q = self.W_q(x)  # [batch, seq, d_model]
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. 拆成多头: [batch, seq, d_model] → [batch, heads, seq, d_k]
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 3. 计算注意力分数: Q × K^T / √d_k
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        # scores: [batch, heads, seq, seq]

        # 4. 可选 mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 5. softmax 得到注意力权重
        attn_weights = torch.softmax(scores, dim=-1)
        # attn_weights: [batch, heads, seq, seq]

        # 6. 加权求和
        output = torch.matmul(attn_weights, V)
        # output: [batch, heads, seq, d_k]

        # 7. 合并多头: [batch, heads, seq, d_k] → [batch, seq, d_model]
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # 8. 输出投影
        output = self.W_o(output)

        return output














## 6.10

import torch
import torch.nn as nn
import math

class MultiHeadAttentioN(torch.nn):
    def __init__(self,d_model,d_head):
        super().__init__()
        self.d_model = d_model
        self.d_head = d_head
        self.d_k = d_model // d_head

        self.w_q = nn.Linear(d_model,d_model)
        self.w_k = nn.Linear(d_model,d_model)
        self.w_v = nn.Linear(d_model,d_model)
        self.w_o = nn.Linear(d_model,d_model)


    def forward(self,x, mask = None):
        batch_size, seq_len,_ = x.shape
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
    

        Q = Q.view(batch_size,seq_len, self.d_head,self.d_k)
        K = K.view(batch_size,seq_len, self.d_head,self.d_k)
        V = V.view(batch_size,seq_len, self.d_head,self.d_k)

        scores = torch.matmul(Q,K.transpose(-2,-1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        atten_weight = torch.softmax(scores, dim=-1)
        output = torch.matmul(atten_weight,V)
        output = output.transpose(1,2).contiguous().view(batch_size,seq_len,self.d_model)
        output = self.w_o(output)
        return output