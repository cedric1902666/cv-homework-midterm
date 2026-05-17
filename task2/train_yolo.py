#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    try:
        from ultralytics import YOLO  # noqa: WPS433
    except ImportError as e:  # pragma: no cover
        raise SystemExit("未安装 ultralytics：请先 pip install ultralytics ") from e

    p = argparse.ArgumentParser(description="Task2：使用 Ultralytics(YOLOv8) 在 VisDrone(YOLO格式)上微调")

    p.add_argument("--data", required=True, type=str, help="数据集 yaml（见 task2/datasets/visdrone.template.yaml）")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="初始权重（如 yolov8n.pt / yolov8s.pt）")

    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="", help="留空自动；可写 0 或 cpu")
    p.add_argument("--workers", type=int, default=8)

    p.add_argument("--project", type=str, default=str(ROOT / "runs" / "task2"))
    p.add_argument("--name", type=str, default="visdrone_yolov8")

    p.add_argument("--patience", type=int, default=20, help="EarlyStopping patience（epochs）")
    p.add_argument("--no-plots", action="store_true", help="禁用 ultralytics 自动 plot（加速/无显示环境）")

    args = p.parse_args()

    kw = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        plots=(not args.no_plots),
    )
    if args.device:
        kw["device"] = args.device

    model = YOLO(args.model)
    model.train(**kw)

    out_dir = Path(args.project).expanduser().resolve() / args.name
    print("\nTrain finished.")
    print(f"- 请在目录中查找权重：{out_dir / 'weights'}")

    meta = {"data": str(Path(args.data).resolve()), **{k: v for k, v in vars(args).items()}}
    meta_path = out_dir / "train_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
