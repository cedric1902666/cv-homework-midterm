#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from task2 import VISDRONE_YOLO_CLASS_NAMES


def split_tokens(line: str) -> list[str]:
    # 兼容：逗号分隔 或 空白分隔（VisDrone 资料里两种情况都见过）
    s = line.strip()
    if not s:
        return []
    parts = [p for p in re.split(r"[,\s]+", s) if p]
    return parts


def parse_ann_line(line: str) -> tuple[float, float, float, float, int] | None:
    """
    读取 VisDrone 风格检测标注的一行：
    <left>,<top>,<width>,<height>,[score],[category],[trunc],[occ...]

    返回 (left, top, bw, bh, cls_zero_based)。
    """

    tokens = split_tokens(line)
    if len(tokens) < 5:
        return None

    try:
        left = float(tokens[0])
        top = float(tokens[1])
        bw = float(tokens[2])
        bh = float(tokens[3])
    except ValueError:
        return None

    # 最常见：tokens[5] 是 category（tokens[4] 常为 score）。
    cls = None
    if len(tokens) >= 6:
        cls = _to_int_maybe(tokens[5])
    if cls is None:
        cls = _to_int_maybe(tokens[4])

    if cls is None:
        return None

    nc = len(VISDRONE_YOLO_CLASS_NAMES)

    # 兼容 1..10（官方）或 0..9
    if 1 <= cls <= nc:
        cls0 = cls - 1
    elif 0 <= cls <= nc - 1:
        cls0 = cls
    else:
        return None

    if bw <= 1 or bh <= 1:
        # 极小框通常是噪声（像素级）
        return None

    return left, top, bw, bh, cls0


def _to_int_maybe(x: str) -> int | None:
    try:
        return int(float(x))
    except ValueError:
        return None


def convert_one_image(image_path: Path, ann_path: Path, label_out_path: Path) -> tuple[int, int]:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    lines_written = 0
    skipped = 0

    raw_lines: list[str] = []
    if ann_path.exists():
        raw_lines = ann_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    yolo_lines: list[str] = []
    for line in raw_lines:
        parsed = parse_ann_line(line)
        if parsed is None:
            continue
        left, top, bw, bh, cls0 = parsed

        xc = (left + 0.5 * bw) / max(w, 1)
        yc = (top + 0.5 * bh) / max(h, 1)
        nw = bw / max(w, 1)
        nh = bh / max(h, 1)

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            skipped += 1
            continue
        # 轻微裁剪数值到 [0,1]
        nw = float(min(max(nw, 0.0), 1.0))
        nh = float(min(max(nh, 0.0), 1.0))
        xc = float(min(max(xc, 0.0), 1.0))
        yc = float(min(max(yc, 0.0), 1.0))

        yolo_lines.append(f"{cls0} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        lines_written += 1

    label_out_path.parent.mkdir(parents=True, exist_ok=True)
    label_out_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
    return lines_written, skipped


def main() -> int:
    p = argparse.ArgumentParser(description="VisDrone DET 标注(txt) → YOLO(v8/ultralytics) label(txt)")

    p.add_argument("--images", required=True, type=str, help="图片目录（*.jpg）")
    p.add_argument("--annotations", required=True, type=str, help="VisDrone 标注目录（同名 stem.txt）")
    p.add_argument("--out-root", required=True, type=str, help="YOLO dataset 根目录（会写入 out-root/images/<subset>）")
    p.add_argument("--subset", required=True, type=str, help="通常为 train / val")

    args = p.parse_args()

    images_dir = Path(args.images)
    ann_dir = Path(args.annotations)
    out_root = Path(args.out_root)
    subset = args.subset.strip()

    if not images_dir.exists():
        raise SystemExit(f"images 不存在：{images_dir}")
    if not ann_dir.exists():
        raise SystemExit(f"annotations 不存在：{ann_dir}")

    imgs = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.JPG")))
    if not imgs:
        raise SystemExit(f"未找到 jpg：{images_dir}")

    images_out_dir = out_root / "images" / subset
    labels_out_dir = out_root / "labels" / subset
    images_out_dir.mkdir(parents=True, exist_ok=True)
    labels_out_dir.mkdir(parents=True, exist_ok=True)

    total_boxes = 0
    total_skip = 0

    print(f"[convert_visdrone_to_yolo] subset={subset} images={len(imgs)} → {out_root}", flush=True)

    for img_path in tqdm(imgs, desc=f"convert/{subset}", ncols=100):
        stem = img_path.stem
        ann_path = ann_dir / f"{stem}.txt"
        label_path = labels_out_dir / f"{stem}.txt"

        nbox, skip = convert_one_image(img_path, ann_path, label_path)
        total_boxes += nbox
        total_skip += skip

        dst_img = images_out_dir / img_path.name
        if dst_img.resolve() != img_path.resolve():
            dst_img.unlink(missing_ok=True)
            try:
                dst_img.symlink_to(img_path.resolve())
            except OSError:
                # Windows/权限问题：退一步硬链接或复制都可能失败——提示用户手动复制
                dst_img.write_bytes(img_path.read_bytes())

    print("\nConversion finished.")
    print(f"- subset: {subset}")
    print(f"- images copied/linked → {images_out_dir}")
    print(f"- labels written → {labels_out_dir}")
    print(f"- 图片数: {len(imgs)}")
    print(f"- 写入标注框总计: {total_boxes}（跳过/异常裁剪: {total_skip})")
    print("\n下一步：检查 `task2/datasets/visdrone.template.yaml` 并把 path 指到 --out-root，然后训练。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
