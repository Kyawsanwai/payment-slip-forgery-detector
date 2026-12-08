#!/usr/bin/env python3
"""PyTorch training CLI for Baseline 1, Baseline 2, and Proposed Dual-Stream U-Net.

Supports Google Colab T4 GPU workflows:
- Automatic fp16 mixed precision (torch.amp) on CUDA
- Per-epoch checkpointing & --resume to survive Colab session timeouts
- Safe .tar/.tar.gz/.zip dataset staging onto fast local /content SSD
- On-the-fly social-media JPEG augmentation (Clean, Q90, Q75, Q50)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.datasets import ReceiptTamperDataset
from src.models.forensic_nets import TORCH_AVAILABLE, build_model

STAGE_MARKER = ".staged_complete"


def extract_archive_safely(archive_path: str | Path, dest_dir: str | Path) -> Path:
    """Safely extract a .zip or .tar/.tar.gz dataset archive onto local SSD.

    Validates every member path against path traversal and skips re-extraction if
    already staged in dest_dir.
    """
    archive = Path(archive_path)
    dest = Path(dest_dir).resolve()
    marker = dest / STAGE_MARKER
    if marker.exists():
        return dest
    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {archive}")

    dest.mkdir(parents=True, exist_ok=True)
    lower = archive.name.lower()

    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                if info.filename.startswith("/") or ((info.external_attr >> 16) & 0o170000) == 0o120000:
                    raise ValueError(f"Unsafe path traversal or symlink in archive: {info.filename}")
                target = (dest / info.filename).resolve()
                if not target.is_relative_to(dest):
                    raise ValueError(f"Unsafe path traversal in archive: {info.filename}")
            zf.extractall(dest)
    elif lower.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(archive, "r:*") as tf:
            members = tf.getmembers()
            for member in members:
                if member.name.startswith("/") or member.issym() or member.islnk():
                    raise ValueError(f"Unsafe path traversal or link in archive: {member.name}")
                target = (dest / member.name).resolve()
                if not target.is_relative_to(dest):
                    raise ValueError(f"Unsafe path traversal in archive: {member.name}")
            for member in members:
                tf.extract(member, dest)
    else:
        raise ValueError(f"Unsupported archive format: {archive.name}")

    marker.write_text(archive.name, encoding="utf-8")
    return dest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train visual forensic segmentation model.")
    parser.add_argument("--data", type=str, default="data/synthetic", help="Dataset directory (use /content/... on Colab)")
    parser.add_argument(
        "--stage-archive",
        type=str,
        default=None,
        help="Optional .tar/.tar.gz/.zip archive (e.g. on Google Drive) to unpack into --data before training",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="proposed_dual_stream",
        choices=["baseline1_resnet18", "baseline1_mobilenet", "baseline2_unet", "proposed_dual_stream"],
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=str, default="checkpoints/best.pt", help="Best checkpoint output path")
    parser.add_argument("--init-from", type=str, default=None, help="Pretrained checkpoint to fine-tune from (weights only, fresh optimizer)")
    parser.add_argument("--resume", action="store_true", help="Resume from <out_stem>_last.pt if present")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA fp16 mixed precision")
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic train/val split across resumes")
    parser.add_argument("--num-workers", type=int, default=-1, help="DataLoader workers (-1 = 2 on CUDA, 0 otherwise)")
    parser.add_argument("--max-samples", type=int, default=None)
    return parser


def dice_loss(logits, targets, eps: float = 1.0):
    """Compute Dice loss strictly over tampered samples (targets.sum > 0).

    Authentic images (all-zero masks) are supervised cleanly by BCE so their
    negative gradients never vanish under 1 / (probs.sum() + eps)^2.
    """
    import torch

    logits = logits.float()
    targets = targets.float()
    pos_mask = targets.sum(dim=(1, 2, 3)) > 0.5
    if not torch.any(pos_mask):
        return logits.sum() * 0.0
    probs = torch.sigmoid(logits[pos_mask])
    t = targets[pos_mask]
    inter = (probs * t).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + eps
    return (1.0 - (2.0 * inter + eps) / denom).mean()


def forward_batch(model, arch: str, batch: dict, device: str):
    if arch.startswith("baseline1"):
        return model(batch["ela_noise"].to(device, non_blocking=True))
    if arch == "baseline2_unet":
        return model(batch["rgb"].to(device, non_blocking=True))
    return model(
        batch["rgb"].to(device, non_blocking=True),
        batch["forensic"].to(device, non_blocking=True),
    )


def last_checkpoint_path(out_path: Path) -> Path:
    return out_path.with_name(f"{out_path.stem}_last{out_path.suffix}")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.stage_archive:
        staged = extract_archive_safely(args.stage_archive, args.data)
        print(f"Dataset archive staged -> {staged}")

    if not TORCH_AVAILABLE:
        raise SystemExit("PyTorch is required for training. Run in Google Colab or install requirements.txt.")

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = (device in ("cuda", "mps")) and not args.no_amp
    use_scaler = (device == "cuda") and use_amp
    num_workers = (2 if device == "cuda" else 0) if args.num_workers < 0 else args.num_workers

    ds_train = ReceiptTamperDataset(
        args.data,
        size=512,
        augment_qualities=(None, 90, 75, 50),
        max_samples=args.max_samples,
        rgb_only=(args.arch == "baseline2_unet"),
    )
    ds_val = ReceiptTamperDataset(
        args.data,
        size=512,
        augment_qualities=None,
        max_samples=args.max_samples,
        rgb_only=(args.arch == "baseline2_unet"),
    )
    if len(ds_train) < 2:
        raise SystemExit(f"Need at least 2 samples in {args.data}, found {len(ds_train)}.")

    pos_count = sum(1 for it in ds_train.items if it["label"])
    neg_count = max(1, len(ds_train.items) - pos_count)
    img_pos_w = min(6.0, max(1.0, neg_count / float(max(1, pos_count))))
    img_pos_weight = torch.tensor([img_pos_w], device=device)
    pix_pos_weight = torch.tensor([8.0], device=device)

    val_len = max(1, int(0.2 * len(ds_train)))
    train_len = len(ds_train) - val_len
    split_gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(ds_train), generator=split_gen).tolist()
    train_ds = Subset(ds_train, perm[:train_len])
    val_ds = Subset(ds_val, perm[train_len:])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    model = build_model(args.arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = last_checkpoint_path(out_path)

    start_epoch = 1
    best_val = float("inf")
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if use_scaler and "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val", float("inf")))
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        else:
            for _ in range(start_epoch - 1):
                scheduler.step()
        print(f"Resumed {args.arch} from {last_path} at epoch {start_epoch} (best_val={best_val:.4f})", flush=True)
    elif args.init_from:
        init_path = Path(args.init_from)
        if not init_path.exists():
            raise SystemExit(f"--init-from checkpoint not found: {init_path}")
        state = torch.load(init_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state"] if isinstance(state, dict) and "model_state" in state else state)
        print(f"Initialized {args.arch} weights from {init_path} for fine-tuning (lr={args.lr})", flush=True)

    if start_epoch > args.epochs:
        print(f"Already reached target epochs ({args.epochs}). Best checkpoint: {out_path}")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_batches = len(train_loader)
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            masks = batch["mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True).unsqueeze(1)
            with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                pix_logits, img_logit = forward_batch(model, args.arch, batch, device)
            pix_f, img_f = pix_logits.float(), img_logit.float()
            loss_pix = 0.5 * F.binary_cross_entropy_with_logits(pix_f, masks, pos_weight=pix_pos_weight) + 0.5 * dice_loss(pix_f, masks)
            loss_img = F.binary_cross_entropy_with_logits(img_f, labels, pos_weight=img_pos_weight)
            loss = loss_pix + 0.3 * loss_img
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            tr_loss += float(loss.item())
            if step == 1 or step % 20 == 0 or step == n_batches:
                print(
                    f"  [{args.arch}] Epoch {epoch:02d}/{args.epochs} | batch {step}/{n_batches} | loss={loss.item():.4f}",
                    flush=True,
                )

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                masks = batch["mask"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True).unsqueeze(1)
                with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                    pix_logits, img_logit = forward_batch(model, args.arch, batch, device)
                pix_f, img_f = pix_logits.float(), img_logit.float()
                loss_pix = 0.5 * F.binary_cross_entropy_with_logits(pix_f, masks, pos_weight=pix_pos_weight) + 0.5 * dice_loss(pix_f, masks)
                loss_img = F.binary_cross_entropy_with_logits(img_f, labels, pos_weight=img_pos_weight)
                val_loss += float((loss_pix + 0.3 * loss_img).item())

        tr_avg = tr_loss / max(1, n_batches)
        val_avg = val_loss / max(1, len(val_loader))
        curr_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        amp_tag = "fp16" if use_amp else "fp32"
        print(
            f"Epoch {epoch:02d}/{args.epochs} [{device}/{amp_tag}] | lr={curr_lr:.2e} | train_loss={tr_avg:.4f} | val_loss={val_avg:.4f}",
            flush=True,
        )

        if val_avg < best_val:
            best_val = val_avg
            torch.save(
                {
                    "arch": str(args.arch),
                    "epoch": int(epoch),
                    "val_loss": float(val_avg),
                    "model_state": model.state_dict(),
                },
                out_path,
            )

        # Save per-epoch resume checkpoint so Colab disconnects never lose training progress
        torch.save(
            {
                "arch": str(args.arch),
                "epoch": int(epoch),
                "best_val": float(best_val),
                "val_loss": float(val_avg),
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
            },
            last_path,
        )

    print(f"Saved best checkpoint ({args.arch}, val_loss={best_val:.4f}) -> {out_path}")


if __name__ == "__main__":
    main()
