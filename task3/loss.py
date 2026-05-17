"""分割损失：Dice Loss（手写）及 CE+Dice 组合。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    多类别 Dice Loss（macro-average）：
    对每个类别 c，基于 softmax 概率 p_c 与 one-hot 标签 g_c 计算 Dice，
    返回 mean_c (1 - Dice_c)。
    """

    def __init__(self, num_classes: int, eps: float = 1e-6):
        super().__init__()
        self.num_classes = int(num_classes)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: N,C,H,W ; target: N,H,W long in [0, C-1]
        probs = torch.softmax(logits, dim=1)

        tgt = target.long()
        oh = F.one_hot(tgt, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        dice_terms: list[torch.Tensor] = []
        for c in range(self.num_classes):
            p = probs[:, c]
            g = oh[:, c]
            # p,g 形状均为 N,H,W：在所有维度上聚合（等价旧实现对 NCHW 取 dim=(0,2,3)）
            inter = (p * g).sum()
            denom = p.pow(2).sum() + g.pow(2).sum()
            dice = (2 * inter + self.eps) / (denom + self.eps)
            dice_terms.append(dice)

        dice_mean = torch.stack(dice_terms, dim=0).mean()
        return 1.0 - dice_mean


class CombinedLoss(nn.Module):
    def __init__(self, num_classes: int, ce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss(num_classes=num_classes)
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce(logits, target) + self.dice_weight * self.dice(logits, target)
