"""
RMSNorm（Root Mean Square Normalization）
手撕频率：⭐⭐⭐⭐（LLaMA、GPT 等大模型使用）

思路：
比 LayerNorm 更简单，去掉了减均值的操作：
1. 计算 RMS = sqrt(mean(x^2))
2. 归一化：x / RMS
3. 缩放：gamma * x_norm（没有 beta）

为什么用 RMSNorm？
- 实验表明减均值对最终效果影响不大
- 去掉均值计算可以节省约 10% 的计算量
- LLaMA、Qwen 等主流大模型都用 RMSNorm
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
    
        # 计算 RMS
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # 归一化并缩放
        x_norm = x / rms
        return self.gamma * x_norm



class RMSNorm(nn.Module):
    def __int__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Paremeter(torch.ones(d_model))

    def forward(self,x) :
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim = True) + self.eps)
        return (x/rms) *self.gamma       