"""
Focal Loss（焦点损失）
手撕频率：⭐⭐⭐⭐（目标检测、类别不平衡场景）

思路：
解决类别不平衡问题，让模型更关注难分类的样本：
FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

其中：
- p_t 是正确类别的预测概率
- (1 - p_t)^gamma 是调制因子，gamma > 0
- 当 p_t 很大（易分类）时，(1-p_t)^gamma 接近 0，损失被降低
- 当 p_t 很小（难分类）时，(1-p_t)^gamma 接近 1，损失不变
- alpha 用于平衡正负样本

关键点：
- gamma=0 退化为标准交叉熵
- gamma=2 是论文推荐值
- RetinaNet 首次提出
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits: (batch, num_classes)
            targets: (batch,) 类别标签
        """
        # 计算 softmax 概率
        probs = F.softmax(logits, dim=1)
        # 取出目标类别的概率
        targets_one_hot = F.one_hot(targets, num_classes=logits.size(1)).float()
        p_t = (probs * targets_one_hot).sum(dim=1)  # (batch,)

        # 计算 focal loss
        focal_weight = (1 - p_t) ** self.gamma
        ce_loss = -torch.log(p_t + 1e-8)
        loss = self.alpha * focal_weight * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


# 测试
if __name__ == "__main__":
    batch_size, num_classes = 8, 5
    logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))

    focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
    loss = focal_loss(logits, targets)
    print(f"Focal Loss: {loss.item():.4f}")

    # 对比标准交叉熵
    ce_loss = F.cross_entropy(logits, targets)
    print(f"CE Loss:    {ce_loss.item():.4f}")
