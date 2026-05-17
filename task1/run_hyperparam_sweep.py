#!/usr/bin/env python3
"""Batch hyperparameter jobs for Task1; writes sweep_results.json/csv under runs/task1/_sweep_summary_*."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = ROOT / "task1" / "train.py"
_print_lock = threading.Lock()


def _plog(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def parse_gpu_ids(s: str) -> list[str]:
    if not (s or "").strip():
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def build_grid(preset: str) -> list[dict]:
    if preset == "lr_only":
        return [
            {"lr": 1e-4, "backbone_lr_mult": 0.1, "tag": "sweep_baseline_lr1e-4"},
            {"lr": 3e-4, "backbone_lr_mult": 0.1, "tag": "sweep_baseline_lr3e-4"},
            {"lr": 1e-3, "backbone_lr_mult": 0.1, "tag": "sweep_baseline_lr1e-3"},
        ]

    if preset == "lr_backbone":
        specs = []
        for lr in (1e-4, 3e-4, 1e-3):
            for bm in (0.05, 0.1):
                bm_tag = str(bm).replace(".", "p")
                lr_tag = {1e-4: "1e-4", 3e-4: "3e-4", 1e-3: "1e-3"}[lr]
                specs.append({"lr": lr, "backbone_lr_mult": bm, "tag": f"sweep_lr{lr_tag}_bm{bm_tag}"})
        return specs

    if preset == "lr_extended":
        return [
            {"lr": 5e-5, "backbone_lr_mult": 0.1, "tag": "sweep_baseline_lr5e-5"},
            {"lr": 1e-4, "backbone_lr_mult": 0.1, "tag": "sweep_baseline_lr1e-4"},
            {"lr": 3e-4, "backbone_lr_mult": 0.1, "tag": "sweep_baseline_lr3e-4"},
            {"lr": 1e-3, "backbone_lr_mult": 0.1, "tag": "sweep_baseline_lr1e-3"},
        ]

    raise ValueError(f"unknown preset: {preset}")


def run_single_training(
    *,
    idx: int,
    total: int,
    item: dict,
    epochs: int,
    batch_size: int,
    arch: str,
    seed: int,
    use_wandb: bool,
    wandb_project: str,
    wandb_group: str,
    gpu_id: str | None,
    skip_existing: bool,
    dry_run: bool,
) -> tuple[int, dict | None]:
    """
    返回 (exit_code, row)。
    exit_code：dry-run / skip 且无错误时为 0；训练失败为非 0。
    """
    run_name = item["tag"]
    out_run = ROOT / "runs" / "task1" / run_name
    metrics_path = out_run / "final_metrics.json"

    cmd = [
        sys.executable,
        str(TRAIN_PY),
        "--arch",
        arch,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--lr",
        str(item["lr"]),
        "--backbone-lr-mult",
        str(item["backbone_lr_mult"]),
        "--seed",
        str(seed),
        "--run-name",
        run_name,
    ]
    if use_wandb:
        cmd += ["--wandb", "--wandb-project", wandb_project]

    env = os.environ.copy()
    env["WANDB_RUN_GROUP"] = wandb_group
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_id

    gpu_hint = f" GPU={gpu_id}" if gpu_id is not None else ""
    _plog(f"[{idx}/{total}] {run_name}{gpu_hint}")
    _plog("  " + " ".join(cmd))

    if dry_run:
        return 0, None

    if skip_existing and metrics_path.is_file():
        _plog("  skip-existing\n")
        with metrics_path.open(encoding="utf-8") as f:
            m = json.load(f)
        return 0, {
            "run_name": run_name,
            "cuda_visible_devices": gpu_id or "",
            "lr": item["lr"],
            "backbone_lr_mult": item["backbone_lr_mult"],
            "epochs": epochs,
            "batch_size": batch_size,
            "best_val_acc": m.get("best_val_acc"),
            "test_acc": m.get("test_acc"),
            "skipped": True,
        }

    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if r.returncode != 0:
        _plog(f"\nERROR exit={r.returncode} {run_name}\n")
        return r.returncode, None

    if not metrics_path.is_file():
        _plog(f"\nERROR missing {metrics_path}\n")
        return 1, None

    with metrics_path.open(encoding="utf-8") as f:
        m = json.load(f)
    _plog("  done\n")
    return 0, {
        "run_name": run_name,
        "cuda_visible_devices": gpu_id or "",
        "lr": item["lr"],
        "backbone_lr_mult": item["backbone_lr_mult"],
        "epochs": epochs,
        "batch_size": batch_size,
        "best_val_acc": m.get("best_val_acc"),
        "test_acc": m.get("test_acc"),
        "skipped": False,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Task1 hyperparameter grid runner")
    p.add_argument(
        "--preset",
        type=str,
        default="lr_only",
        choices=["lr_only", "lr_backbone", "lr_extended"],
        help="lr_only (3 heads); lr_backbone (6 combos); lr_extended (4 heads)",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "resnet34"])
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", type=str, default="cv_hw2_task1")
    p.add_argument("--wandb-group", type=str, default="", help="wandb group name (default: auto)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Comma-separated device ids, e.g. 0,1. Required with --parallel.",
    )
    p.add_argument(
        "--parallel",
        action="store_true",
        help="Run one training job per listed GPU (round-robin assignment).",
    )

    args = p.parse_args()

    if not TRAIN_PY.is_file():
        raise SystemExit(f"train.py not found: {TRAIN_PY}")

    gpu_ids = parse_gpu_ids(args.gpus)
    if args.parallel and not gpu_ids:
        raise SystemExit("--parallel requires --gpus, e.g. --gpus 0,1")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    group = args.wandb_group or f"task1_hyperparam_{stamp}"
    grid = build_grid(args.preset)

    sweep_meta_dir = ROOT / "runs" / "task1" / f"_sweep_summary_{stamp}"
    sweep_meta_dir.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict] = []

    _plog("\n======== Task1 hyperparameter sweep ========")
    _plog(f"preset={args.preset} jobs={len(grid)} epochs/job={args.epochs}")
    _plog(f"wandb RUN GROUP = {group}")
    if args.parallel:
        _plog(f"parallel GPUs={gpu_ids} max_workers={len(gpu_ids)}")
    elif gpu_ids:
        _plog(f"sequential CUDA_VISIBLE_DEVICES={gpu_ids[0]}")
    else:
        _plog("sequential (default CUDA device visibility)")
    _plog("========================================\n")

    def dispatch(idx: int, item: dict) -> tuple[int, int, dict | None]:
        """返回 (job_index, exit_code, row)"""
        if gpu_ids:
            gid = gpu_ids[(idx - 1) % len(gpu_ids)]
        else:
            gid = None
        code, row = run_single_training(
            idx=idx,
            total=len(grid),
            item=item,
            epochs=args.epochs,
            batch_size=args.batch_size,
            arch=args.arch,
            seed=args.seed,
            use_wandb=args.wandb,
            wandb_project=args.wandb_project,
            wandb_group=group,
            gpu_id=gid,
            skip_existing=args.skip_existing,
            dry_run=args.dry_run,
        )
        return idx - 1, code, row

    worst = 0
    parallel_exit = 0

    if args.dry_run:
        for i, item in enumerate(grid, start=1):
            _, code, _ = dispatch(i, item)
            worst = max(worst, code)
    elif args.parallel:
        slots = len(gpu_ids)
        indexed_results: dict[int, tuple[int, dict | None]] = {}
        with ThreadPoolExecutor(max_workers=slots) as ex:
            futures = [
                ex.submit(dispatch, i, item)
                for i, item in enumerate(grid, start=1)
            ]
            for fut in as_completed(futures):
                j0, code, row = fut.result()
                worst = max(worst, code)
                indexed_results[j0] = (code, row)
        for j in range(len(grid)):
            if j not in indexed_results:
                continue
            code, row = indexed_results[j]
            if row is not None:
                rows_out.append(row)
        if worst != 0:
            _plog("\nWARNING: some jobs failed; see logs above.\n")
            parallel_exit = worst
    else:
        for i, item in enumerate(grid, start=1):
            _, code, row = dispatch(i, item)
            worst = max(worst, code)
            if row is not None:
                rows_out.append(row)
            if code != 0:
                return code

    csv_path = sweep_meta_dir / "sweep_results.csv"
    json_path = sweep_meta_dir / "sweep_results.json"

    payload = {
        "wandb_project": args.wandb_project,
        "wandb_run_group": group,
        "preset": args.preset,
        "epochs": args.epochs,
        "arch": args.arch,
        "parallel": args.parallel,
        "gpus": gpu_ids,
        "rows": rows_out,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    if rows_out:
        keys = list(rows_out[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in rows_out:
                w.writerow(row)

    _plog("\nSummary written:")
    _plog(f"   {json_path}")
    if rows_out:
        _plog(f"   {csv_path}")
    _plog("\nFilter wandb runs by the RUN GROUP name above.\n")

    return parallel_exit if args.parallel else 0


if __name__ == "__main__":
    raise SystemExit(main())
