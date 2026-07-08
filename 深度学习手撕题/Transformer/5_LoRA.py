"""
LoRA（Low-Rank Adaptation）
手撕频率：⭐⭐⭐⭐⭐（大模型时代必考）

思路：
预训练模型的权重更新 ΔW 可以用低秩矩阵分解来近似：
    ΔW = B × A
其中：
    - W_0 ∈ R^(d × k)：原始预训练权重（冻结）
    - A ∈ R^(r × k)：降维矩阵（可训练）
    - B ∈ R^(d × r)：升维矩阵（可训练）
    - r << min(d, k)：秩，远小于原始维度

前向传播：
    h = W_0 @ x + (B @ A) @ x
    h = W_0 @ x + B @ A @ x

缩放因子：
    ΔW 乘以 scaling = α / r
    - α：超参数，通常设为 r 或 2r
    - 作用：控制 LoRA 的更新幅度，调 α 等效于调学习率

初始化：
    - A：正态分布随机初始化（或 Kaiming）
    - B：零初始化 → 保证训练开始时 ΔW = 0，不破坏预训练权重

关键点：
    - 冻结原始权重 W_0，只训练 A 和 B，参数量大幅减少
    - 推理时可以合并：W = W_0 + (α/r) * B @ A，无额外推理开销
    - 秩 r 通常取 4, 8, 16, 64，越小越省参数
    - 通常只对 Q、V 投影做 LoRA，有时也对 K 和 output 投影做
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LoRALinear(nn.Module):
    """
    LoRA 包装的线性层
    原始 Linear 层冻结，在旁边加一条低秩旁路
    """

    def __init__(self, in_features: int, out_features: int,
                 r: int = 8, alpha: float = None, dropout: float = 0.0):
        """
        Args:
            in_features:   输入维度 k
            out_features:  输出维度 d
            r:             LoRA 的秩（越小越省参数）
            alpha:         缩放系数，默认等于 r
            dropout:       LoRA 旁路的 dropout
        """
        super().__init__()
        self.r = r
        self.alpha = alpha or r  # 默认 alpha = r
        self.scaling = self.alpha / self.r  # 缩放因子

        # 原始预训练权重（冻结）
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.requires_grad = False  # 冻结 W_0
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False  # 冻结 bias

        # LoRA 低秩旁路
        # A: (r, k) —— 降维
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        # B: (d, r) —— 升维
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        # 初始化
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B 已经初始化为 0，保证训练开始时 ΔW = 0

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., k)  任意形状，最后一维是 in_features
        Returns:
            (..., d)  最后一维是 out_features
        """
        # 原始路径：W_0 @ x
        result = self.linear(x)

        # LoRA 旁路：(B @ A) @ x，带缩放
        # x -> dropout -> A^T -> B^T -> scale
        lora_out = self.dropout(x)
        lora_out = lora_out @ self.lora_A.T      # (..., k) @ (k, r) = (..., r)
        lora_out = lora_out @ self.lora_B.T      # (..., r) @ (r, d) = (..., d)
        lora_out = lora_out * self.scaling        # 乘以缩放因子

        return result + lora_out

    def merge_weights(self) -> nn.Linear:
        """
        合并权重：将 LoRA 旁路合并到原始权重中
        合并后推理速度与原始 Linear 完全一致，无额外开销
        W_merged = W_0 + (α/r) * B @ A
        """
        merged = nn.Linear(self.linear.in_features, self.linear.out_features)
        merged.weight = nn.Parameter(
            self.linear.weight + self.scaling * (self.lora_B @ self.lora_A)
        )
        if self.linear.bias is not None:
            merged.bias = nn.Parameter(self.linear.bias.clone())
        return merged


class LoRAMultiHeadAttention(nn.Module):
    """
    给 Multi-Head Attention 加 LoRA
    核心思想：不改 MHA 的 forward，只把 Linear 层替换成 LoRALinear
    通常只对 Q、V 投影做 LoRA（原论文推荐）
    """

    def __init__(self, d_model: int, num_heads: int,
                 r: int = 8, alpha: float = None,
                 lora_q: bool = True, lora_k: bool = False,
                 lora_v: bool = True, lora_o: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 核心：根据配置把 Linear 替换成 LoRALinear
        self.W_q = LoRALinear(d_model, d_model, r, alpha, dropout) if lora_q else nn.Linear(d_model, d_model)
        self.W_k = LoRALinear(d_model, d_model, r, alpha, dropout) if lora_k else nn.Linear(d_model, d_model)
        self.W_v = LoRALinear(d_model, d_model, r, alpha, dropout) if lora_v else nn.Linear(d_model, d_model)
        self.W_o = LoRALinear(d_model, d_model, r, alpha, dropout) if lora_o else nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        """
        forward 完全不用改！这就是 LoRA 的设计优势
        """
        batch, seq_len, _ = x.shape

        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)

        Q = Q.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)

        context = context.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        return self.W_o(context)


# 测试
if __name__ == "__main__":
    print("=" * 60)
    print("测试 1: LoRALinear 基本功能")
    print("=" * 60)

    # 参数量对比
    d_in, d_out, r = 256, 256, 8
    lora_linear = LoRALinear(d_in, d_out, r=r)

    total_params = sum(p.numel() for p in lora_linear.parameters())
    trainable_params = sum(p.numel() for p in lora_linear.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"原始权重 W_0 参数量: {d_in * d_out:,}")
    print(f"LoRA 参数量 (A+B):    {2 * r * d_in:,}")
    print(f"总参数量:              {total_params:,}")
    print(f"可训练参数量:          {trainable_params:,}")
    print(f"冻结参数量:            {frozen_params:,}")
    print(f"参数节省比例:          {1 - trainable_params / (d_in * d_out):.1%}")

    # 前向传播
    x = torch.randn(2, 10, d_in)
    output = lora_linear(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")

    # 测试合并权重
    merged_linear = lora_linear.merge_weights()
    output_merged = merged_linear(x)
    print(f"合并后输出一致: {torch.allclose(output, output_merged, atol=1e-5)}")

    print("\n" + "=" * 60)
    print("测试 2: LoRA Multi-Head Attention")
    print("=" * 60)

    d_model, num_heads = 128, 8
    lora_mha = LoRAMultiHeadAttention(d_model, num_heads, r=4, lora_q=True, lora_v=True)

    total_params = sum(p.numel() for p in lora_mha.parameters())
    trainable_params = sum(p.numel() for p in lora_mha.parameters() if p.requires_grad)
    print(f"总参数量:     {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"训练参数占比: {trainable_params / total_params:.1%}")

    x = torch.randn(2, 10, d_model)
    output = lora_mha(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")

    print("\n" + "=" * 60)
    print("测试 3: 训练流程模拟")
    print("=" * 60)

    # 模拟：冻结原始模型 + 只训练 LoRA 参数
    model = LoRALinear(128, 128, r=4)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3
    )

    print("训练前冻结权重是否变化:")
    w_before = model.linear.weight.clone()

    # 模拟几步训练
    for step in range(5):
        x = torch.randn(4, 10, 128)
        target = torch.randn(4, 10, 128)
        output = model(x)
        loss = F.mse_loss(output, target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step == 0 or step == 4:
            print(f"  Step {step}: loss = {loss.item():.4f}")

    w_after = model.linear.weight
    print(f"  冻结权重未变: {torch.equal(w_before, w_after)}")
    print(f"  LoRA A 非零:  {(model.lora_A != 0).any().item()}")
    print(f"  LoRA B 非零:  {(model.lora_B != 0).any().item()}")
