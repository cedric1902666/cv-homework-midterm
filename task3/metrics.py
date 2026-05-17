from __future__ import annotations

import torch


@torch.no_grad()
def mean_iou(logits: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    """Macro mean IoU（逐类 IoU 平均），忽略不存在类别的病态 union=0：仍给出平滑 IoU。"""

    pred = logits.argmax(dim=1)  # N,H,W
    tgt = target.long()

    ious: list[torch.Tensor] = []
    for c in range(num_classes):
        pc = pred.eq(c).float()
        tc = tgt.eq(c).float()
        inter = (pc * tc).sum()
        union = pc.sum() + tc.sum() - inter
        ious.append((inter + eps) / (union + eps))

    return torch.stack(ious).mean()
