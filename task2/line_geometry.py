from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


HalfplaneSign = int  # {-1, 0, +1}


@dataclass(frozen=True)
class LineSeg:
    """有向线段 P1 -> P2，用于判定点落在哪一侧 half-plane."""

    x1: float
    y1: float
    x2: float
    y2: float
    eps: float = 1e-6

    def oriented_side(self, x: float, y: float) -> HalfplaneSign:
        cross = (x - self.x1) * (self.y2 - self.y1) - (y - self.y1) * (self.x2 - self.x1)
        if cross > self.eps:
            return 1
        if cross < -self.eps:
            return -1
        return 0


def bbox_center_xyxy(xyxy: np.ndarray) -> Tuple[float, float]:
    xyxy = np.asarray(xyxy, dtype=float).reshape(-1)
    if xyxy.shape[0] != 4:
        raise ValueError("xyxy 必须是长度为 4 的向量")
    x1, y1, x2, y2 = xyxy.tolist()
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


class LineCrossCounter:
    """
    对每个跟踪 ID：
    - 记录检测框中心点相对有向直线的符号（±1）。
    - 若符号发生改变且之前不是 0（在“线上”漂移），则认为发生一次跨越事件。
    - 对每个 ID 至多计数一次（避免来回抖动导致的重复计数；作业通常关注“跨过线”的总体统计）。
    """

    def __init__(self, line: LineSeg):
        self.line = line
        self._prev: dict[int, int] = {}
        self.counted_ids: set[int] = set()
        self.cross_events_total = 0

    def update(self, track_id: int, cx: float, cy: float) -> Optional[str]:
        s = self.line.oriented_side(cx, cy)
        tip = ""

        tid = int(track_id)
        if tid not in self._prev:
            self._prev[tid] = s
            return None

        prev = self._prev[tid]
        if prev != 0 and s != 0 and prev != s:
            if tid not in self.counted_ids:
                self.counted_ids.add(tid)
                self.cross_events_total += 1
                tip = "FIRST_CROSS"

        self._prev[tid] = s
        return tip

    @property
    def distinct_crossed(self) -> int:
        return len(self.counted_ids)
