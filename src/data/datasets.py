"""Dataset adapters for Synthetic receipts, FindItAgain (ICDAR 2023), and DocTamper."""

from __future__ import annotations

import json
from pathlib import Path
import random
import numpy as np
from PIL import Image

from .compression import recompress_pair
from ..features.extractors import extract_all_features, letterbox_512

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ReceiptTamperDataset:
    """Unified indexable dataset for Synthetic, FindItAgain, and DocTamper layouts.

    Works both standalone (pure NumPy/Pillow) and directly with PyTorch DataLoader.
    """

    def __init__(
        self,
        root_dir: str | Path,
        size: int = 512,
        augment_qualities: tuple[int | None, ...] | None = None,
        max_samples: int | None = None,
        max_native_side: int | None = 1024,
        rgb_only: bool = False,
    ) -> None:
        self.root = Path(root_dir)
        self.size = size
        self.augment_qualities = augment_qualities
        self.max_native_side = max_native_side
        self.rgb_only = rgb_only
        self.items = self._discover_items()
        if max_samples is not None:
            self.items = self.items[:max_samples]

    def _discover_items(self) -> list[dict]:
        meta_file = self.root / "metadata.json"
        if meta_file.exists():
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
            return [
                {
                    "image": self.root / r["image"],
                    "mask": (self.root / r["mask"]) if r.get("mask") else None,
                    "label": int(bool(r.get("tampered", False))),
                    "attack_type": r.get("attack_type", "unknown"),
                }
                for r in raw
            ]

        # Generic FindItAgain / DocTamper layout: images/ (+ optional masks/)
        img_dir = self.root / "images" if (self.root / "images").is_dir() else self.root
        mask_dir = self.root / "masks" if (self.root / "masks").is_dir() else None
        items: list[dict] = []
        for path in sorted(img_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            mask_path = None
            if mask_dir is not None:
                for ext in (".png", ".jpg", ".bmp"):
                    cand = mask_dir / f"{path.stem}{ext}"
                    if cand.exists():
                        mask_path = cand
                        break
            is_forged = mask_path is not None
            items.append({"image": path, "mask": mask_path, "label": int(is_forged), "attack_type": "external"})
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        rec = self.items[idx]
        with Image.open(rec["image"]) as im:
            img = im.convert("RGB")

        if rec["mask"] is not None and rec["mask"].exists():
            with Image.open(rec["mask"]) as mk:
                mask = mk.convert("L")
        else:
            mask = Image.new("L", img.size, 0)

        # Cap huge scanned receipts (e.g. FindItAgain 3000-4000px PNGs) before CPU ELA/SRM/DCT
        if self.max_native_side and max(img.size) > self.max_native_side:
            w, h = img.size
            scale = self.max_native_side / float(max(w, h))
            new_sz = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
            img = img.resize(new_sz, resample=Image.Resampling.BILINEAR)
            mask = mask.resize(new_sz, resample=Image.Resampling.NEAREST)

        if self.augment_qualities:
            q = random.choice(self.augment_qualities)
            if q is not None:
                img, mask = recompress_pair(img, mask, quality=q)

        if self.rgb_only:
            rgb_native = np.asarray(img, dtype=np.float32) / 255.0
            rgb_lb, _ = letterbox_512(rgb_native, size=self.size)
            rgb_512 = np.transpose(rgb_lb, (2, 0, 1)).astype(np.float32)
            ela_noise_512 = np.zeros((1, 1, 1), dtype=np.float32)
            forensic_512 = np.zeros((1, 1, 1), dtype=np.float32)
        else:
            feats = extract_all_features(img, size=self.size)
            rgb_512 = feats["rgb_512"]
            ela_noise_512 = feats["ela_noise_512"]
            forensic_512 = feats["forensic_512"]

        mask_arr = (np.asarray(mask, dtype=np.float32) > 127.5).astype(np.float32)
        mask_512, _ = letterbox_512(mask_arr, size=self.size, nearest=True)
        label = int(rec["label"] or (mask_arr.max() > 0.5))

        return {
            "rgb": rgb_512,
            "ela_noise": ela_noise_512,
            "forensic": forensic_512,
            "mask": mask_512[None, :, :].astype(np.float32),
            "label": np.float32(label),
            "path": str(rec["image"]),
        }
