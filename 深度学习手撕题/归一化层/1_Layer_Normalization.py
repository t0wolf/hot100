"""
Layer Normalization（层归一化）
手撕频率：⭐⭐⭐⭐⭐（Transformer 核心组件）

思路：
对每个样本的最后一维（特征维度）进行归一化：
1. 计算特征维度的均值和方差
2. 归一化：(x - mean) / sqrt(var + eps)
3. 缩放平移：gamma * x_norm + beta（可学习参数）

与 BatchNorm 的区别：
- BatchNorm 在 batch 维度归一化，依赖 batch size
- LayerNorm 在 feature 维度归一化，每个样本独立
- LayerNorm 更适合序列模型（RNN/Transformer）

关键点：
- eps 防止除零
- gamma 和 beta 是可学习参数，让模型可以恢复原始分布
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))   # 缩放参数
        self.beta = nn.Parameter(torch.zeros(d_model))    # 平移参数

    def forward(self, x):
  
        # 在最后一维（特征维度）计算均值和方差
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # 归一化
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        # 缩放平移
        return self.gamma * x_norm + self.beta













import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self,d_model = 512, num_heads = 8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model//num_heads

        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)

        self.W_o = nn.Linear(d_model,d_model)

    def forward(self, x, mask = None):
        batch_size, seq_len, _ = x.shape    //元组解包
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        Q = Q.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)
        K = K.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)
        V = V.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)

        scores = torch.matmul(Q,K.transpose(-2,-1))/ math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0,float('-inf'))
        
        attn_weights = torch.softmax(scores,dim = -1)

        output = torch.matmul(attn_weights,V)

        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # 8. 输出投影
        output = self.W_o(output)
        return output