#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from task2.line_geometry import LineCrossCounter, LineSeg, bbox_center_xyxy


try:
    import cv2  # type: ignore
except ImportError as e:  # pragma: no cover
    raise SystemExit("Missing package: pip install opencv-python") from e

try:
    from ultralytics import YOLO  # type: ignore
except ImportError as e:  # pragma: no cover
    raise SystemExit("Missing package: pip install ultralytics") from e


@dataclass
class TrackFrameStat:
    frame_idx: int
    distinct_crossed: int


def _bgr_color_for_tid(tid: int) -> tuple[int, int, int]:
    h = float((tid * 43) % 180)
    hsv = np.uint8([[[h, 200, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_line_frac(
    frame: np.ndarray,
    x1n: float,
    y1n: float,
    x2n: float,
    y2n: float,
    *,
    color=(0, 0, 255),
    thickness: int = 2,
) -> None:
    h, w = frame.shape[:2]
    p1 = (int(round(x1n * (w - 1))), int(round(y1n * (h - 1))))
    p2 = (int(round(x2n * (w - 1))), int(round(y2n * (h - 1))))
    t = max(int(thickness), 1)
    cv2.line(frame, p1, p2, color, thickness=t, lineType=cv2.LINE_AA)


def _cv2_ascii_text(s: str) -> str:
    """Keep OpenCV Hershey glyphs printable."""
    out: list[str] = []
    for ch in s:
        o = ord(ch)
        if o < 128:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def put_hud(frame: np.ndarray, text: str, *, y_off: int = 24, scale: float = 0.55, thickness: int = 1) -> None:
    sc = float(max(scale, 0.05))
    th = max(int(thickness), 1)
    text = _cv2_ascii_text(text)
    cv2.putText(
        frame,
        text,
        (10, int(y_off)),
        cv2.FONT_HERSHEY_SIMPLEX,
        sc,
        (0, 255, 255),
        th,
        cv2.LINE_AA,
    )


def _short_class_name(names: dict | None, cls_id: int) -> str:
    if cls_id < 0:
        return "?"
    if not names:
        return str(int(cls_id))
    name = names.get(int(cls_id), str(int(cls_id)))
    if isinstance(name, str) and len(name) > 8:
        return name[:8]
    return str(name)


# VisDrone class ids 3–9 treated as motor vehicles for crossing counts.
VISDRONE_MOTOR_VEHICLE_IDS: frozenset[int] = frozenset(range(3, 10))


def _ascii_class_for_cv2(names: dict | None, cls_id: int) -> str:
    raw = _class_name_overlay(names, cls_id, compact=False)
    return _cv2_ascii_text(raw)


def _class_name_overlay(names: dict | None, cls_id: int, *, compact: bool) -> str:
    if cls_id < 0:
        return "?"
    if not names:
        base = str(int(cls_id))
    else:
        base = str(names.get(int(cls_id), int(cls_id)))
    if compact and isinstance(base, str) and len(base) > 8:
        return base[:8]
    return base


def model_name_map(model) -> dict | None:
    n = getattr(model, "names", None)
    if n is None:
        return None
    if isinstance(n, dict):
        out: dict[int, str] = {}
        for k, v in n.items():
            try:
                out[int(k)] = str(v)
            except Exception:  # pragma: no cover
                continue
        return out
    if isinstance(n, (list, tuple)):
        return {i: str(v) for i, v in enumerate(n)}
    return None


def draw_detections_overlay(
    frame_bgr: np.ndarray,
    r,
    *,
    names: dict | None,
    box_thickness: int,
    font_scale: float,
    font_thickness: int,
    label_mode: str,
    show_conf: bool,
) -> None:
    """Lightweight boxes/labels overlay (alternative to ultralytics Results.plot)."""

    boxes = r.boxes if r.boxes is not None else None
    if boxes is None or boxes.xyxy is None:
        return

    xyxy = boxes.xyxy.detach().cpu().numpy()
    cls_t = getattr(boxes, "cls", None)
    ids_t = getattr(boxes, "id", None)
    conf_t = getattr(boxes, "conf", None)

    cls_list = cls_t.detach().cpu().numpy().astype(int).reshape(-1).tolist() if cls_t is not None else None
    id_list = ids_t.detach().cpu().numpy().astype(int).reshape(-1).tolist() if ids_t is not None else None
    conf_list = conf_t.detach().cpu().numpy().reshape(-1).tolist() if conf_t is not None else None

    n = int(xyxy.shape[0])
    bt = max(int(box_thickness), 1)
    fs = float(max(font_scale, 0.08))
    ft = max(int(font_thickness), 1)

    h, w = frame_bgr.shape[:2]

    for i in range(n):
        x1, y1, x2, y2 = [float(v) for v in xyxy[i].tolist()]
        x1i, y1i, x2i, y2i = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        x1i = max(0, min(x1i, w - 1))
        x2i = max(0, min(x2i, w - 1))
        y1i = max(0, min(y1i, h - 1))
        y2i = max(0, min(y2i, h - 1))

        cls_id = int(cls_list[i]) if cls_list is not None else -1
        tid = int(id_list[i]) if id_list is not None else -1

        color = _bgr_color_for_tid(tid) if tid >= 0 else (0, 255, 0)
        cv2.rectangle(frame_bgr, (x1i, y1i), (x2i, y2i), color, thickness=bt, lineType=cv2.LINE_AA)

        cf = float(conf_list[i]) if conf_list is not None else None

        if label_mode == "none":
            continue

        if label_mode == "id":
            if tid < 0:
                caption = "*"
            else:
                caption = str(tid)
        elif label_mode == "id_paren":
            cname = _ascii_class_for_cv2(names, cls_id)
            caption = f"{tid}({cname})" if tid >= 0 else f"*({cname})"
        elif label_mode == "id_cls":
            cname = _short_class_name(names, cls_id)
            caption = f"{tid}:{cname}" if tid >= 0 else f"*{cname}"
        else:
            cname = _short_class_name(names, cls_id)
            if tid >= 0:
                caption = f"ID {tid} {cname}"
            else:
                caption = str(cname)
            if show_conf and cf is not None:
                caption = f"{caption} {cf:.2f}"

        caption = _cv2_ascii_text(caption)

        (tw, th), bl = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        tx = max(5, min(x1i, w - tw - 5))
        ty = max(th + 5, min(y1i - 3, h - 5))

        pad = 1
        cv2.rectangle(
            frame_bgr,
            (tx - pad, ty - th - pad - bl),
            (tx + tw + pad, ty + pad),
            (0, 0, 0),
            thickness=-1,
        )
        cv2.putText(frame_bgr, caption, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), ft, cv2.LINE_AA)


def clamp01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def line_nudge_horizontal_left_by_length_ratio(
    ax: float,
    bx: float,
    ay: float,
    by: float,
    length_divisor: float,
    w_px: int,
    h_px: int,
) -> tuple[float, float]:
    """Shift segment endpoints left by (euclidean length in px) / length_divisor."""

    dd = float(length_divisor)
    if dd <= 0:
        raise ValueError("length_divisor must be positive")
    if int(w_px) < 2 or int(h_px) < 2:
        return clamp01(ax), clamp01(bx)
    ww = float(int(w_px) - 1)
    hh = float(int(h_px) - 1)
    seg_len_px = math.hypot((bx - ax) * ww, (by - ay) * hh)
    dx_px = -(seg_len_px / dd)
    dn = dx_px / ww if ww > 0 else 0.0
    return clamp01(ax + dn), clamp01(bx + dn)


def unwrap_line_px(w: int, h: int, ax: float, ay: float, bx: float, by: float) -> LineSeg:
    return LineSeg(
        x1=clamp01(ax) * (w - 1),
        y1=clamp01(ay) * (h - 1),
        x2=clamp01(bx) * (w - 1),
        y2=clamp01(by) * (h - 1),
        eps=max(3.0, 1e-3 * math.hypot(w, h)),
    )


def main() -> int:
    p = argparse.ArgumentParser(description="YOLO tracking, overlay, virtual line crossing count")

    p.add_argument("--weights", required=True, help="Weights .pt path")
    p.add_argument("--source", required=True, help="Input video path")
    p.add_argument("--out", required=True, help="Output mp4 path")

    p.add_argument(
        "--line",
        required=True,
        help="Normalized line x1,y1,x2,y2 in [0,1]^4",
    )

    p.add_argument(
        "--line-shift-x",
        type=float,
        default=0.0,
        help="Add delta to both endpoint x after parsing line (clamped)",
    )

    p.add_argument(
        "--line-shift-left-relative",
        type=float,
        default=0.0,
        metavar="N",
        help="After probe resolution: shift left by segment_pixel_length/N (applied after line-shift-x)",
    )

    p.add_argument(
        "--cross-count-classes",
        type=str,
        default="motor_vehicle",
        choices=["all", "motor_vehicle"],
        help="Crossing count: motor_vehicle uses VisDrone cls 3–9 only",
    )

    p.add_argument("--imgsz", type=int, default=960, help="Inference image size")
    p.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Ultralytics tracker yaml")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.50)

    p.add_argument("--json-out", type=str, default="", help="Stats JSON path (default: next to mp4)")

    viz = p.add_argument_group("Visualization")

    viz.add_argument("--viz", type=str, default="custom", choices=["custom", "ultra"])
    viz.add_argument("--box-thickness", type=int, default=1)
    viz.add_argument(
        "--label-mode",
        type=str,
        default="id_paren",
        choices=["id_paren", "id", "id_cls", "full", "none"],
        help="id_paren renders id(class) with ASCII parentheses",
    )

    viz.add_argument("--show-conf", action="store_true")
    viz.add_argument("--font-scale", type=float, default=0.45)
    viz.add_argument("--font-thickness", type=int, default=1)
    viz.add_argument("--vl-thickness", type=int, default=2)
    viz.add_argument("--hud-scale", type=float, default=0.60)
    viz.add_argument("--hud-thickness", type=int, default=1)

    args = p.parse_args()

    ax, ay, bx, by = [float(x) for x in args.line.replace(";", ",").split(",")]
    sx = float(args.line_shift_x)
    ax = clamp01(ax + sx)
    bx = clamp01(bx + sx)
    weights = Path(args.weights)
    src = Path(args.source)
    out_vid = Path(args.out)

    if not weights.exists():
        raise SystemExit(f"weights not found: {weights}")
    if not src.exists():
        raise SystemExit(f"source not found: {src}")

    out_vid.parent.mkdir(parents=True, exist_ok=True)
    json_out = Path(args.json_out) if args.json_out else out_vid.with_name(out_vid.stem + "_track_stats.json")

    model = YOLO(str(weights))

    cap_probe = cv2.VideoCapture(str(src))
    fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 25.0)
    w_probe = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h_probe = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap_probe.release()

    rn = float(args.line_shift_left_relative)
    if rn != 0.0:
        if rn <= 0:
            raise SystemExit("--line-shift-left-relative N requires N > 0")
        if int(w_probe) < 2 or int(h_probe) < 2:
            print(
                "[WARN] video probe failed; skipped line-shift-left-relative.",
                file=sys.stderr,
            )
        else:
            ax, bx = line_nudge_horizontal_left_by_length_ratio(
                ax, bx, ay, by, rn, w_probe, h_probe
            )

    writer = None
    counter_px: LineCrossCounter | None = None

    stats: list[TrackFrameStat] = []

    gen = model.track(
        source=str(src),
        tracker=args.tracker,
        persist=True,
        stream=True,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        verbose=False,
    )

    frame_idx = 0
    last_det_n = 0

    try:
        for r in gen:
            frame_idx += 1

            if args.viz == "ultra":
                frame = r.plot()
            else:
                ori = getattr(r, "orig_img", None)
                if ori is None:
                    frame = r.plot()
                else:
                    frame = ori.copy()

            hh, ww = frame.shape[:2]

            if counter_px is None:
                counter_px = LineCrossCounter(unwrap_line_px(ww, hh, ax, ay, bx, by))

            draw_line_frac(frame, ax, ay, bx, by, color=(0, 0, 255), thickness=args.vl_thickness)

            if args.viz != "ultra":
                draw_detections_overlay(
                    frame,
                    r,
                    names=model_name_map(model),
                    box_thickness=int(args.box_thickness),
                    font_scale=float(args.font_scale),
                    font_thickness=int(args.font_thickness),
                    label_mode=str(args.label_mode),
                    show_conf=bool(args.show_conf),
                )

            boxes = r.boxes if r.boxes is not None else None
            if boxes is None or boxes.xyxy is None:
                xyxy_np = np.zeros((0, 4), dtype=float)
                ids_list: list[int] = []
            else:
                xyxy_np = boxes.xyxy.detach().cpu().numpy()
                ids_t = getattr(boxes, "id", None)
                ids_list = (
                    ids_t.detach().cpu().numpy().reshape(-1).astype(int).tolist()
                    if ids_t is not None
                    else []
                )

            last_det_n = int(xyxy_np.shape[0])

            if xyxy_np.shape[0] > 0 and len(ids_list) == xyxy_np.shape[0]:
                cls_t = getattr(boxes, "cls", None)
                cls_np = cls_t.detach().cpu().numpy().astype(int).reshape(-1).tolist() if cls_t is not None else None
                for i_row in range(xyxy_np.shape[0]):
                    cid = int(cls_np[i_row]) if cls_np else -1
                    if (
                        args.cross_count_classes == "motor_vehicle"
                        and cid not in VISDRONE_MOTOR_VEHICLE_IDS
                    ):
                        continue
                    xyxy_row = xyxy_np[i_row]
                    cx, cy = bbox_center_xyxy(xyxy_row)
                    counter_px.update(int(ids_list[i_row]), float(cx), float(cy))

            hud_cross = "[VEH]" if args.cross_count_classes == "motor_vehicle" else "[ALL]"
            put_hud(
                frame,
                (
                    f"{hud_cross} distinct_cross_line={counter_px.distinct_crossed if counter_px else 0} "
                    f"det={last_det_n} frame={frame_idx}"
                ),
                y_off=26,
                scale=float(args.hud_scale),
                thickness=int(args.hud_thickness),
            )

            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_vid), fourcc, max(fps, 1e-3), (ww, hh))
                if not writer.isOpened():
                    raise RuntimeError(f"VideoWriter 无法打开输出：{out_vid}")

            writer.write(frame)

            stats.append(TrackFrameStat(frame_idx=frame_idx, distinct_crossed=counter_px.distinct_crossed))

    finally:
        if writer is not None:
            writer.release()

    payload = {
        "weights": str(weights.resolve()),
        "source": str(src.resolve()),
        "out_video": str(out_vid.resolve()),
        "imgsz": args.imgsz,
        "tracker": args.tracker,
        "conf": args.conf,
        "iou": args.iou,
        "line_frac": {"x1": ax, "y1": ay, "x2": bx, "y2": by},
        "line_shift_x": float(args.line_shift_x),
        "line_shift_left_relative": float(args.line_shift_left_relative),
        "cross_count_classes": args.cross_count_classes,
        "probe_video": {"fps": fps, "w": w_probe, "h": h_probe},
        "final_distinct_crossed": stats[-1].distinct_crossed if stats else 0,
        "frames_processed": frame_idx,
        "viz": {
            "mode": args.viz,
            "box_thickness": int(args.box_thickness),
            "label_mode": str(args.label_mode),
            "font_scale": float(args.font_scale),
            "font_thickness": int(args.font_thickness),
            "vl_thickness": int(args.vl_thickness),
            "hud_scale": float(args.hud_scale),
            "hud_thickness": int(args.hud_thickness),
            "show_conf": bool(args.show_conf),
        },
    }

    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = json_out.with_suffix(".csv")
    csv_path.write_text("frame,distinct_crossed\n", encoding="utf-8")
    with csv_path.open("a", encoding="utf-8") as f:
        for s in stats:
            f.write(f"{s.frame_idx},{s.distinct_crossed}\n")

    print("Tracking finished.")
    print(f"- video: {out_vid}")
    print(f"- stats: {json_out}")
    print(f"- curve: {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
