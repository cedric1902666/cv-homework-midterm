#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import wandb  # type: ignore
except ImportError:  # pragma: no cover
    wandb = None

from task3.data import build_datasets
from task3.loss import CombinedLoss, DiceLoss
from task3.metrics import mean_iou
from task3.model import UNet


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> tuple[float, float, float]:
    model.eval()
    loss_ce = nn.CrossEntropyLoss()
    dice_eval = DiceLoss(num_classes=num_classes)

    ce_sum = 0.0
    dice_sum = 0.0
    miou_sum = 0.0
    n_seen = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)

        ce_b = loss_ce(logits, y).item()
        dice_b = dice_eval(logits, y).item()
        miou_b = mean_iou(logits, y, num_classes=num_classes).item()

        bs = x.shape[0]
        ce_sum += ce_b * bs
        dice_sum += dice_b * bs
        miou_sum += miou_b * bs
        n_seen += bs

    denom = max(n_seen, 1)
    return ce_sum / denom, dice_sum / denom, miou_sum / denom


@dataclass(frozen=True)
class Row:
    epoch: int
    train_loss: float
    val_ce: float
    val_dice: float
    val_miou: float


def pick_loss(mode: str, num_classes: int) -> nn.Module:
    mode = mode.lower().strip()
    if mode == "ce":
        return nn.CrossEntropyLoss()
    if mode == "dice":
        return DiceLoss(num_classes=num_classes)
    if mode == "both":
        return CombinedLoss(num_classes=num_classes, ce_weight=1.0, dice_weight=1.0)
    raise ValueError("loss-mode 必须是 ce / dice / both")


def train_one_epoch(model, loader, loss_fn, opt, scaler, device, use_amp: bool, grad_clip: float) -> float:
    model.train()
    loss_sum = 0.0
    seen = 0

    amp_dt = device.type
    for x, y in tqdm(loader, desc="train", ncols=100):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=amp_dt, enabled=use_amp):
            logits = model(x)

            # DiceLoss / CombinedLoss / CE 都接收 logits + long mask
            loss = loss_fn(logits, y)

        scaler.scale(loss).backward()

        if grad_clip > 0:
            if scaler.is_enabled():
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(opt)
        scaler.update()

        bs = x.shape[0]
        loss_sum += float(loss.detach().float().cpu().item()) * bs
        seen += bs

    return loss_sum / max(seen, 1)


def main() -> int:
    p = argparse.ArgumentParser(description="Task3：从零 U-Net + CE/Dice/组合损失 + val mIoU")

    p.add_argument("--data-root", type=str, default=str(ROOT / "data"))

    p.add_argument("--loss-mode", type=str, default="ce", choices=["ce", "dice", "both"])

    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)

    p.add_argument("--img-size", type=int, default=160)
    p.add_argument("--base-ch", type=int, default=64)

    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-workers", type=int, default=4)

    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", type=str, default="cv_hw2_task3")

    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--run-name", type=str, default="")

    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = torch.cuda.is_available()
    use_amp = device.type == "cuda"

    set_seed(args.seed)

    train_ds, val_ds, meta = build_datasets(
        args.data_root,
        img_size=args.img_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    num_classes = int(meta["num_classes"])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )

    model = UNet(in_channels=3, num_classes=num_classes, features=tuple([args.base_ch * (2**i) for i in range(4)])).to(device)

    loss_fn = pick_loss(args.loss_mode, num_classes=num_classes).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"unet_{args.loss_mode}_{ts}"

    out_root = Path(args.out_dir) if args.out_dir else (ROOT / "runs" / "task3" / run_name)
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = {
        **vars(args),
        "device": str(device),
        "num_classes": num_classes,
        "train_size": int(meta["train_size"]),
        "val_size": int(meta["val_size"]),
        "cwd": os.getcwd(),
    }
    with (out_root / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    csv_path = out_root / "metrics.csv"

    wb_active = False
    if args.wandb:
        if wandb is None:
            raise RuntimeError("未安装 wandb：pip install wandb")

        wandb.init(project=args.wandb_project, name=run_name, config=cfg)
        wb_active = True

    best_miou = -1.0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        tl = train_one_epoch(
            model,
            train_loader,
            loss_fn,
            opt,
            scaler,
            device,
            use_amp=use_amp,
            grad_clip=float(args.grad_clip),
        )

        val_ce, val_dice, val_miou = evaluate(model, val_loader, device, num_classes=num_classes)

        row = Row(epoch=epoch, train_loss=float(tl), val_ce=float(val_ce), val_dice=float(val_dice), val_miou=float(val_miou))

        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(row).keys()))
            if write_header:
                w.writeheader()
            w.writerow(asdict(row))

        if wb_active:
            wandb.log(
                {
                    "epoch": epoch,
                    "train/loss": tl,
                    "val/ce": val_ce,
                    "val/dice_eval": val_dice,
                    "val/miou": val_miou,
                },
                step=global_step,
            )

        global_step += 1

        ckpt_last = {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg}
        torch.save(ckpt_last, out_root / "last.pt")

        if val_miou >= best_miou:
            best_miou = float(val_miou)
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "best_val_miou": best_miou, "cfg": cfg},
                out_root / "best.pt",
            )

        print(f"[epoch {epoch}/{args.epochs}] train_loss={tl:.4f} val_miou={val_miou:.4f} best={best_miou:.4f}")

    final_payload = {"best_val_miou": best_miou, "loss_mode": args.loss_mode}
    with (out_root / "final_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(final_payload, f, ensure_ascii=False, indent=2)

    if wb_active:
        wandb.log({"best/val_miou": best_miou}, step=global_step)
        wandb.finish()

    print(f"Done: {out_root}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
