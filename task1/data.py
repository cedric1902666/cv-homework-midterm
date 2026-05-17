from __future__ import annotations

from typing import Callable, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from torchvision import datasets

ImageTransform = Callable


def oxford_mean_std() -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    # ImageNet 统计量（与 ImageNet 预训练权重配套）
    return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class OxfordPet(datasets.OxfordIIITPet):
    """统一使用 breed（category）作为标签。"""

    def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        # 注意：不能写 "category"，否则会被当成 iterable[str]（逐字符）。
        kwargs.setdefault("target_types", ("category",))
        super().__init__(*args, **kwargs)


def target_to_int(target) -> int:  # type: ignore[no-untyped-def]
    """torchvision/torch.Tensor/tuple 容错。"""
    t = target
    while isinstance(t, (tuple, list)) and len(t) == 1:
        t = t[0]
    try:
        if hasattr(t, "item"):
            return int(t.item())  # type: ignore[no-any-return]
    except Exception:  # pragma: no cover
        pass
    return int(t)


class IndexedOxfordPet(Dataset):
    """在原 OxfordPet(PIL + label) 上按索引取样，并可分别挂载 train/val 的 transform。"""

    def __init__(self, base: OxfordPet, indices: Sequence[int], transform: ImageTransform | None):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        real = self.indices[idx]
        img, target = self.base[real]
        if self.transform is not None:
            img = self.transform(img)
        return img, target_to_int(target)


def _train_val_indices(n: int, val_ratio: float, seed: int) -> Tuple[Sequence[int], Sequence[int]]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_val = int(round(n * val_ratio))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return train_idx, val_idx


def infer_num_classes(oxford_pil: OxfordPet) -> int:
    labels = getattr(oxford_pil, "_labels", None)
    if isinstance(labels, list) and len(labels) > 0:
        return int(max(labels)) + 1
    # 容错：最坏情况扫一小段样本
    m = -1
    for i in range(min(len(oxford_pil), 1024)):
        _, t = oxford_pil[i]
        m = max(m, target_to_int(t))
    return m + 1


def build_datasets(
    data_root: str,
    *,
    train_transform: ImageTransform,
    eval_transform: ImageTransform,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    oxford_pil = OxfordPet(
        root=data_root,
        split="trainval",
        download=True,
        transform=None,
    )
    num_classes = infer_num_classes(oxford_pil)

    train_idx, val_idx = _train_val_indices(len(oxford_pil), val_ratio=val_ratio, seed=seed)
    train_ds = IndexedOxfordPet(oxford_pil, train_idx, train_transform)
    val_ds = IndexedOxfordPet(oxford_pil, val_idx, eval_transform)

    oxford_test = OxfordPet(root=data_root, split="test", download=True, transform=None)
    # test split 直接使用连续索引映射到同一套 PIL 数据集
    test_ds = IndexedOxfordPet(oxford_test, list(range(len(oxford_test))), eval_transform)

    meta = {"num_classes": num_classes}
    return train_ds, val_ds, test_ds, meta
