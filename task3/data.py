from __future__ import annotations

import random
from typing import Callable, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class OxfordPetSeg(datasets.OxfordIIITPet):
    """仅读取 segmentation trimap（与 torchvision Oxford-IIIT Pet 对齐）。"""

    def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.setdefault("target_types", ("segmentation",))
        super().__init__(*args, **kwargs)


class IndexedOxfordPetSeg(Dataset):
    """按索引取样；图像与 mask 同步几何变换（翻转、缩放）。"""

    def __init__(
        self,
        base: OxfordPetSeg,
        indices: Sequence[int],
        *,
        img_size: int,
        train: bool,
        normalize: bool = True,
        seed: int = 42,
    ):
        self.base = base
        self.indices = list(indices)
        self.img_size = int(img_size)
        self.train = bool(train)
        self.normalize = bool(normalize)
        self.seed = int(seed)

        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

    def __len__(self) -> int:
        return len(self.indices)

    def _remap_mask(self, mask_arr: np.ndarray) -> torch.Tensor:
        """
        Oxford trimap：常规定义为 {1=前景, 2=边界, 3=背景}；也有部分实现为 1/2/3 的 PIL 映射。
        这里统一转成 long 标签 0..2。
        """

        m = torch.as_tensor(mask_arr, dtype=torch.long)
        mn = int(m.min().item())
        mx = int(m.max().item())

        # 常见情况：1..3
        if mn >= 1 and mx <= 3:
            return m - 1

        # 罕见情况：已是 0..2
        if mn >= 0 and mx <= 2:
            return m

        raise ValueError(f"无法解析 segmentation 标签范围：min={mn}, max={mx}")

    def __getitem__(self, idx: int):
        real = self.indices[idx]
        sample = self.base[real]
        if isinstance(sample, tuple) and len(sample) == 2:
            img, mask = sample
        else:
            raise RuntimeError(f"Oxford-IIIT Pet 采样格式异常：{type(sample)}")

        if not isinstance(img, Image.Image):
            raise TypeError("期望 PIL.Image 图像")

        # mask: PIL Image
        mask_arr = np.array(mask)

        img = img.convert("RGB")
        mask_pil = Image.fromarray(mask_arr)

        # 固定随机种子仅用于样本内增强的“可复现随机”
        rng = random.Random(self.seed + real)

        img = TF.resize(img, [self.img_size, self.img_size], interpolation=InterpolationMode.BILINEAR, antialias=True)
        mask_pil = TF.resize(mask_pil, [self.img_size, self.img_size], interpolation=InterpolationMode.NEAREST)

        if self.train and rng.random() < 0.5:
            img = TF.hflip(img)
            mask_pil = TF.hflip(mask_pil)

        x = TF.to_tensor(img)  # 0..1 float32 CHW

        if self.normalize:
            x = TF.normalize(x, mean=self.mean, std=self.std)

        y = self._remap_mask(np.array(mask_pil))
        return x, y


def _train_val_indices(n: int, val_ratio: float, seed: int) -> Tuple[Sequence[int], Sequence[int]]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_val = int(round(n * val_ratio))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return train_idx, val_idx


def build_datasets(
    data_root: str,
    *,
    img_size: int,
    val_ratio: float,
    seed: int,
):
    base = OxfordPetSeg(root=data_root, split="trainval", download=True, transform=None)
    n = len(base)
    train_idx, val_idx = _train_val_indices(n, val_ratio=val_ratio, seed=seed)

    train_ds = IndexedOxfordPetSeg(base, train_idx, img_size=img_size, train=True, seed=seed)
    val_ds = IndexedOxfordPetSeg(base, val_idx, img_size=img_size, train=False, seed=seed)

    # Oxford-IIIT trimap：本作业默认三分类
    meta = {"num_classes": 3, "train_size": len(train_ds), "val_size": len(val_ds)}
    return train_ds, val_ds, meta
