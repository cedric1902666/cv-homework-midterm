from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task1.data import build_datasets, oxford_mean_std
from task1.model import PetClassifier

try:
    import wandb  # type: ignore
except ImportError:  # pragma: no cover
    wandb = None


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.numel())
        loss_sum += float(loss.item()) * int(y.numel())
    denom = max(total, 1)
    return loss_sum / denom, correct / denom


def make_transforms(train_augments: bool):
    mean, std = oxford_mean_std()
    norm = [T.Normalize(mean=mean, std=std)]
    if train_augments:
        tfm_train = T.Compose(
            [
                T.Resize(256),
                T.RandomCrop(224),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                *norm,
            ]
        )
    else:
        tfm_train = T.Compose([T.Resize((224, 224)), T.ToTensor(), *norm])

    tfm_eval = T.Compose([T.Resize((224, 224)), T.ToTensor(), *norm])
    return tfm_train, tfm_eval


def group_params(model: nn.Module) -> Tuple[Iterable[nn.Parameter], Iterable[nn.Parameter]]:
    head = []
    backbone = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("fc."):
            head.append(p)
        else:
            backbone.append(p)
    return backbone, head


@dataclass(frozen=True)
class HistoryRow:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


def main() -> int:
    p = argparse.ArgumentParser(description="Oxford-IIIT Pet classification (ResNet-18/34)")

    p.add_argument("--data-root", type=str, default=str(Path(__file__).resolve().parents[1] / "data"))

    p.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "resnet34"])
    p.add_argument(
        "--scratch",
        action="store_true",
        help="Train from scratch (no ImageNet weights)",
    )
    p.add_argument("--use-se", action="store_true", default=False, help="在 layer4 后插入 SE-block")

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--quick", action="store_true", help="Short sanity run")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr-mult", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.0)

    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--no-aug", action="store_true", help="Disable train-time augmentation")

    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--run-name", type=str, default="")

    p.add_argument("--wandb", action="store_true", help="开启 wandb 记录（需 `wandb login`）")
    p.add_argument("--wandb-project", type=str, default="cv_hw2_task1")

    p.add_argument("--skip-test", action="store_true", help="跳过官方 test split 的最终评测（不推荐）")

    args = p.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch_size = max(args.batch_size, 64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = torch.cuda.is_available()

    pretrained = not args.scratch
    set_seed(args.seed)

    tfm_train, tfm_eval = make_transforms(train_augments=not args.no_aug)

    train_ds, val_ds, test_ds, meta = build_datasets(
        args.data_root,
        train_transform=tfm_train,
        eval_transform=tfm_eval,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    num_classes = int(meta["num_classes"])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(args.num_workers > 0),
    )

    model = PetClassifier(
        arch=args.arch,
        num_classes=num_classes,
        pretrained=pretrained,
        use_se=args.use_se,
    ).to(device)

    backbone_params, head_params = group_params(model)
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * args.backbone_lr_mult},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = max(len(train_loader), 1)
    total_steps = int(args.epochs * steps_per_epoch)
    warmup_steps = max(int(round(0.10 * total_steps)), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        t = step - warmup_steps
        denom = max(total_steps - warmup_steps, 1)
        return float(0.5 * (1.0 + math.cos(math.pi * min(t / denom, 1.0))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    use_amp = device.type == "cuda"
    amp_device_type = device.type  # CPU 上会做 no-op AMP（等价关闭）
    scaler = torch.amp.GradScaler(amp_device_type, enabled=use_amp)

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_bits = ["scratch" if args.scratch else "imagenet", "se" if args.use_se else "nose", args.arch]
    run_name = args.run_name or f"{'__'.join(run_bits)}_{ts}"

    workspace = Path(__file__).resolve().parents[1]
    out_root = Path(args.out_dir) if args.out_dir else (workspace / "runs" / "task1" / run_name)
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = {
        **vars(args),
        "device": str(device),
        "pretrained_used": pretrained,
        "num_classes": num_classes,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "warmup_steps": warmup_steps,
        "total_sched_steps": total_steps,
        "cwd": os.getcwd(),
    }

    best_path = out_root / "best.pt"
    last_path = out_root / "last.pt"
    csv_path = out_root / "metrics.csv"
    metrics_json = out_root / "final_metrics.json"

    with (out_root / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    wb_active = False
    if args.wandb:
        if wandb is None:
            raise RuntimeError("未安装 wandb：请先 pip install wandb")

        wandb.init(project=args.wandb_project, name=run_name, config=cfg)
        wb_active = True

    global_step = 0
    best_val = -1.0

    test_loader = None
    if not args.skip_test:
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
            persistent_workers=(args.num_workers > 0),
        )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        correct = 0
        loss_sum = 0.0

        pb = tqdm(train_loader, desc=f"train {epoch}/{args.epochs}", ncols=100)
        for x, y in pb:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=amp_device_type, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            preds = logits.detach().float().argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
            loss_sum += float(loss.item()) * int(y.numel())

            global_step += 1
            if wb_active:
                wandb.log(
                    {
                        "train/loss_step": float(loss.item()),
                        "train/lr": float(sched.get_last_lr()[0]),
                    },
                    step=global_step,
                )

            denom = max(total, 1)
            pb.set_postfix(loss=f"{loss_sum/denom:.4f}", acc=f"{correct/denom:.3f}")

        train_loss = loss_sum / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate(model, val_loader, device)

        row = HistoryRow(
            epoch=epoch,
            train_loss=float(train_loss),
            train_acc=float(train_acc),
            val_loss=float(val_loss),
            val_acc=float(val_acc),
        )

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
                    "train/loss_epoch": train_loss,
                    "train/acc_epoch": train_acc,
                    "val/loss": val_loss,
                    "val/acc": val_acc,
                },
                step=global_step,
            )

        last_payload = {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg}
        torch.save(last_payload, last_path)

        if val_acc >= best_val:
            best_val = float(val_acc)
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "val_acc": best_val,
                    "cfg": cfg,
                },
                best_path,
            )

    sd_best = torch.load(best_path, map_location=device)["model"]
    model.load_state_dict(sd_best)

    test_metrics = None
    if test_loader is not None:
        test_loss, test_acc = evaluate(model, test_loader, device)
        test_metrics = {"test_loss": test_loss, "test_acc": test_acc}

    metrics_out = {"best_val_acc": best_val, **(test_metrics or {})}
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(metrics_out, f, ensure_ascii=False, indent=2)

    if wb_active:
        wandb.log({k.replace("_", "/"): v for k, v in metrics_out.items()}, step=global_step)
        wandb.finish()

    print(f"Done. Output directory: {out_root}")
    print(f"Best val acc: {best_val:.4f}")
    if test_metrics is not None:
        print(f"Test acc (best-val checkpoint): {test_metrics['test_acc']:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
