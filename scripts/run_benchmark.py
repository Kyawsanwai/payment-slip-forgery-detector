#!/usr/bin/env python3
"""Run Clean / Q90 / Q75 / Q50 / Social-Media compression degradation benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.compression import recompress_pair
from src.data.synthetic import ATTACK_TYPES, generate_receipt_sample
from src.eval.metrics import compute_image_metrics, compute_pixel_metrics
from src.pipeline import ReceiptForensicPipeline


CONDITIONS = (
    ("Clean (Base)", None, None),
    ("JPEG Q90", 90, None),
    ("JPEG Q75", 75, None),
    ("JPEG Q50", 50, None),
    ("Viber (Q72)", None, "viber"),
    ("Messenger (Q65)", None, "messenger"),
    ("Telegram (Q78)", None, "telegram"),
)


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _load_disk_eval_samples(
    data_dir: str | Path,
    split: str | None = "test",
    samples: int = 80,
    max_native_side: int = 1024,
) -> list[tuple[Image.Image, Image.Image, int, dict]]:
    """Load real dataset samples (e.g. FindItAgain test split) for in-domain benchmarking."""
    root = Path(data_dir)
    meta_file = root / "metadata.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"Expected metadata.json in {root}")

    records = json.loads(meta_file.read_text(encoding="utf-8"))
    if split:
        filtered = [r for r in records if str(r.get("split", "")).lower() == split.lower()]
        if filtered:
            records = filtered

    # Balance forged and authentic samples up to `samples` when possible
    forged = [r for r in records if r.get("tampered")]
    auth = [r for r in records if not r.get("tampered")]
    if samples > 0 and len(records) > samples:
        half = samples // 2
        picked_f = forged[:half]
        picked_a = auth[: samples - len(picked_f)]
        selected = picked_f + picked_a
    else:
        selected = forged + auth

    dataset: list[tuple[Image.Image, Image.Image, int, dict]] = []
    for r in selected:
        with Image.open(root / r["image"]) as im:
            img = im.convert("RGB")
        mask_rel = r.get("mask")
        if mask_rel and (root / mask_rel).exists():
            with Image.open(root / mask_rel) as mk:
                mask = mk.convert("L")
        else:
            mask = Image.new("L", img.size, 0)

        if max_native_side and max(img.size) > max_native_side:
            w, h = img.size
            scale = max_native_side / float(max(w, h))
            new_sz = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
            img = img.resize(new_sz, resample=Image.Resampling.BILINEAR)
            mask = mask.resize(new_sz, resample=Image.Resampling.NEAREST)

        dataset.append((img, mask, int(bool(r.get("tampered", False))), r))
    return dataset


def run_benchmark(
    samples: int = 24,
    seed: int = 42,
    checkpoint: str | None = None,
    arch: str = "proposed_dual_stream",
    device: str = "auto",
    ocr_backend: str = "auto",
    realistic_flat: bool = False,
    data_dir: str | None = None,
    split: str | None = "test",
) -> str:
    resolved_device = _resolve_device(device)
    pipe = ReceiptForensicPipeline(
        checkpoint_path=checkpoint,
        arch=arch,
        ocr_backend=ocr_backend,
        device=resolved_device,
    )

    if data_dir:
        dataset = _load_disk_eval_samples(data_dir, split=split, samples=samples)
        source_tag = f"{Path(data_dir).name}:{split or 'all'}"
    else:
        dataset = []
        for i in range(samples):
            is_tampered = (i % 2) == 1
            attack = ATTACK_TYPES[(i // 2) % len(ATTACK_TYPES)] if is_tampered else None
            img, mask, meta = generate_receipt_sample(
                seed=seed + i,
                tampered=is_tampered,
                attack_type=attack,
                realistic_flat=realistic_flat,
            )
            dataset.append((img, mask, int(is_tampered), meta))
        source_tag = "kbz_realistic_flat" if realistic_flat else "kbz_synthetic"

    lines = [
        f"### Compression Degradation Benchmark (`{pipe.model_backend}` + `{pipe.ocr.backend}`, data=`{source_tag}`, n={len(dataset)})",
        "",
        "| Compression Tier | ROC-AUC | Accuracy | FPR | Pixel IoU | Pixel F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label, quality, platform in CONDITIONS:
        y_true: list[int] = []
        y_scores: list[float] = []
        gt_masks: list[np.ndarray] = []
        pred_maps: list[np.ndarray] = []

        for img, mask, yt, _ in dataset:
            c_img, c_mask = recompress_pair(img, mask, quality=quality, platform=platform)
            res = pipe.analyze(c_img)
            y_true.append(yt)
            y_scores.append(res["tamper_score"])
            gt_arr = (np.asarray(c_mask, dtype=np.float32) > 127.5).astype(np.float32)
            gt_masks.append(gt_arr)
            pred_maps.append(res["heatmap"])

        img_m = compute_image_metrics(y_true, y_scores)
        pix_m = compute_pixel_metrics(gt_masks, pred_maps)
        lines.append(
            f"| {label} | {img_m['roc_auc']:.4f} | {img_m['accuracy']:.4f} | "
            f"{img_m['fpr']:.4f} | {pix_m['iou']:.4f} | {pix_m['f1']:.4f} |"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Q90/Q75/Q50 and messaging-app degradation benchmark.")
    parser.add_argument("--samples", type=int, default=24, help="Number of balanced test slips")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional trained PyTorch checkpoint")
    parser.add_argument("--arch", type=str, default="proposed_dual_stream")
    parser.add_argument("--device", type=str, default="auto", help="Inference device: auto, cuda, mps, or cpu")
    parser.add_argument("--ocr-backend", type=str, default="auto", choices=["auto", "easyocr", "paddleocr", "morphology"])
    parser.add_argument("--realistic-flat", action="store_true", help="Benchmark on realistic #FFFFFF KBZPay slips")
    parser.add_argument("--data", type=str, default=None, help="Optional dataset dir with metadata.json (e.g. /content/datasets/finditagain)")
    parser.add_argument("--split", type=str, default="test", help="Split filter when using --data (e.g. test, val, or empty for all)")
    parser.add_argument("--save-md", type=str, default=None, help="Optional path to save Markdown report")
    args = parser.parse_args()

    table = run_benchmark(
        samples=args.samples,
        seed=args.seed,
        checkpoint=args.checkpoint,
        arch=args.arch,
        device=args.device,
        ocr_backend=args.ocr_backend,
        realistic_flat=args.realistic_flat,
        data_dir=args.data,
        split=args.split or None,
    )
    print(table)
    if args.save_md:
        Path(args.save_md).write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
