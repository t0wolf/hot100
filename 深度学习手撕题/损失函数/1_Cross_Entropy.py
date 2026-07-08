"""
Cross Entropy Loss（交叉熵损失）
手撕频率：⭐⭐⭐⭐⭐（分类任务必考）

思路：
多分类交叉熵损失：
L = -sum(y_i * log(p_i))

其中 y 是 one-hot 标签，p 是 softmax 输出

数值稳定实现（合并 log softmax）：
L = -x[y] + log(sum(exp(x)))

先减去最大值防止 exp 溢出：
L = -x[y] + max(x) + log(sum(exp(x - max(x))))

关键点：
- 不要先算 softmax 再算 log，会有数值问题
- 直接用 log_softmax（NLLLoss + LogSoftmax）
- PyTorch 的 CrossEntropyLoss 内部已经包含了 softmax
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def cross_entropy_loss(logits, targets):
    """
    数值稳定的交叉熵损失
    Args:
        logits: (batch, num_classes) 未经 softmax 的原始输出
        targets: (batch,) 类别标签
    Returns:
        标量损失
    """
    batch_size = logits.size(0)
    num_classes = logits.size(1)

    # 数值稳定的 log_softmax
    logits_max = logits.max(dim=1, keepdim=True).values
    log_sum_exp = torch.log(torch.exp(logits - logits_max).sum(dim=1, keepdim=True)) + logits_max
    log_probs = logits - log_sum_exp  # (batch, num_classes)

    # 取出目标类别的 log_prob
    target_log_probs = log_probs[torch.arange(batch_size), targets]

    # 损失 = -mean(target_log_probs)
    return -target_log_probs.mean()


# 测试
if __name__ == "__main__":
    batch_size, num_classes = 4, 10
    logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))

    # 手写版本
    loss_custom = cross_entropy_loss(logits, targets)

    # PyTorch 版本
    loss_pytorch = F.cross_entropy(logits, targets)

    print(f"Custom loss:  {loss_custom.item():.4f}")
    print(f"PyTorch loss: {loss_pytorch.item():.4f}")
    print(f"Diff:         {(loss_custom - loss_pytorch).abs().item():.2e}")
