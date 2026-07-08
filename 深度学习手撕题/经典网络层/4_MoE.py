"""
Mixture of Experts (MoE，混合专家模型)
手撕频率：⭐⭐⭐⭐（LLM 方向高频，Switch Transformer、Mixtral）

思路：
MoE 层包含多个专家网络和一个门控网络：
1. 门控网络 G(x) 对输入计算每个专家的权重（通常是 Top-K）
2. 选择权重最高的 K 个专家
3. 只激活被选中的专家进行计算（稀疏激活）
4. 输出 = sum(门控权重 * 专家输出)

关键点：
- 稀疏激活：每次只激活部分专家，计算量与专家数量不成正比
- 负载均衡：需要辅助损失确保专家被均匀使用
- Top-1 或 Top-2 是常见的选择策略
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """单个专家网络（简单的 FFN）"""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.w2(F.relu(self.w1(x)))


class MoELayer(nn.Module):
    def __init__(self, d_model, d_ff, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # 门控网络
        self.gate = nn.Linear(d_model, num_experts)

        # 专家网络
        self.experts = nn.ModuleList([
            Expert(d_model, d_ff) for _ in range(num_experts)
        ])

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model)
            aux_loss: 辅助负载均衡损失
        """
        batch, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)  # (batch*seq_len, d_model)

        # 1. 门控计算
        gate_logits = self.gate(x_flat)  # (batch*seq_len, num_experts)
        gate_probs = F.softmax(gate_logits, dim=-1)

        # 2. 选择 Top-K 专家
        top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)
        # 归一化 Top-K 权重
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        # 3. 计算专家输出（稀疏计算）
        output = torch.zeros_like(x_flat)

        for i in range(self.top_k):
            # 当前选择的专家索列和权重
            expert_idx = top_k_indices[:, i]  # (batch*seq_len,)
            expert_weight = top_k_probs[:, i].unsqueeze(-1)  # (batch*seq_len, 1)

            for e in range(self.num_experts):
                # 找出选择了专家 e 的 token
                mask = (expert_idx == e)
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output = self.experts[e](expert_input)
                    output[mask] += expert_weight[mask] * expert_output

        output = output.view(batch, seq_len, d_model)

        # 4. 计算负载均衡辅助损失
        # 鼓励每个专家被均匀使用
        aux_loss = self._compute_aux_loss(gate_probs)

        return output, aux_loss

    def _compute_aux_loss(self, gate_probs):
        """
        负载均衡损失：
        让每个专家被选中的概率尽量均匀
        """
        # f_i: 每个专家被选中的比例
        # P_i: 每个专家的平均门控概率
        f = (gate_probs > 0).float().mean(dim=0)  # (num_experts,)
        P = gate_probs.mean(dim=0)  # (num_experts,)
        # 辅助损失 = N * sum(f_i * P_i)
        aux_loss = self.num_experts * (f * P).sum()
        return aux_loss


# 测试
if __name__ == "__main__":
    batch, seq_len, d_model, d_ff, num_experts, top_k = 2, 10, 64, 256, 8, 2

    x = torch.randn(batch, seq_len, d_model)
    moe = MoELayer(d_model, d_ff, num_experts, top_k)

    output, aux_loss = moe(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Aux loss:     {aux_loss.item():.4f}")
