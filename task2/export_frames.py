#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    try:
        import cv2  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise SystemExit("未安装 opencv-python") from e

    p = argparse.ArgumentParser(description="从视频截取连续/等间隔帧（用于遮挡片段三连/四连图可视化）")

    p.add_argument("--video", required=True, type=str)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--num-frames", type=int, default=4)
    p.add_argument(
        "--stride",
        type=int,
        default=1,
        help="采样步长（1=导出相邻帧；5=导出每隔 5 帧一次等）",
    )
    p.add_argument("--out-dir", required=True, type=str)

    args = p.parse_args()

    vid_path = Path(args.video)
    out_dir = Path(args.out_dir)

    if not vid_path.exists():
        raise SystemExit(f"video 不存在：{vid_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频：{vid_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    start = max(int(args.start_frame), 0)
    stride = max(int(args.stride), 1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, float(start))

    saved_paths: list[str] = []

    logical_idx = start
    for _ in range(int(args.num_frames)):
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"[warn] read failed @ frame_index={logical_idx} approx_total={frame_count}")
            break

        outp = out_dir / f"f{logical_idx:06d}.jpg"
        cv2.imwrite(str(outp), frame)
        saved_paths.append(str(outp))

        skip = stride - 1  # stride=1 时不丢帧；stride=k 时再 grab k-1 次
        for _ in range(skip):
            cap.grab()
        logical_idx += stride

    cap.release()

    print("\nExport finished.")
    print(f"- fps ~= {fps:.3f}")
    print(f"- wrote {len(saved_paths)} frames -> {out_dir}")
    print(f"- stride={stride} start_frame={start}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
