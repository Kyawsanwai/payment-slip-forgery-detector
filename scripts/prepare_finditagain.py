#!/usr/bin/env python3
"""Convert the ICDAR 2023 FindItAgain (findit2.zip) dataset into binary pixel masks.

Produces `<out>/images/`, `<out>/masks/`, and `<out>/metadata.json` directly readable
by `src.data.datasets.ReceiptTamperDataset` and `scripts/train.py`.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
import shutil
import sys
import urllib.request
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train import extract_archive_safely

FINDITAGAIN_URL = "https://l3i-share.univ-lr.fr/2023Finditagain/findit2.zip"


def _is_unmodified_source_region(region_attrs: dict) -> bool:
    """Return True if a VIA region explicitly marks an unmodified donor/original area."""
    if not isinstance(region_attrs, dict):
        return False
    for k, v in region_attrs.items():
        kl = str(k).lower()
        vl = str(v).strip().lower()
        if "modified" in kl and vl in ("0", "false", "no"):
            return True
        if "original" in kl and vl in ("1", "true", "yes"):
            return True
    return False


def rasterize_via_forgery_mask(size: tuple[int, int], annotation_raw: str) -> Image.Image:
    """Rasterize FindItAgain VIA-format JSON forgery annotations onto a binary L mask."""
    mask = Image.new("L", size, 0)
    raw = (annotation_raw or "").strip()
    if not raw or raw in ("0", "{}", "[]", "None", "null"):
        return mask

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            parsed = json.loads(raw.replace("'", '"'))

    regions = parsed.get("regions", []) if isinstance(parsed, dict) else parsed
    if isinstance(regions, dict):
        regions = list(regions.values())
    if not isinstance(regions, list):
        return mask

    draw = ImageDraw.Draw(mask)
    w, h = size
    for reg in regions:
        if not isinstance(reg, dict):
            continue
        if _is_unmodified_source_region(reg.get("region_attributes", {})):
            continue
        shape = reg.get("shape_attributes", reg)
        if not isinstance(shape, dict):
            continue

        name = str(shape.get("name", "rect")).lower()
        if name == "polygon" or ("all_points_x" in shape and "all_points_y" in shape):
            xs = shape.get("all_points_x", [])
            ys = shape.get("all_points_y", [])
            if len(xs) >= 3 and len(xs) == len(ys):
                pts = [(max(0, min(w - 1, int(round(x)))), max(0, min(h - 1, int(round(y))))) for x, y in zip(xs, ys)]
                draw.polygon(pts, fill=255)
        elif all(k in shape for k in ("x", "y", "width", "height")):
            x0 = max(0, int(round(float(shape["x"]))))
            y0 = max(0, int(round(float(shape["y"]))))
            x1 = min(w - 1, int(round(float(shape["x"]) + float(shape["width"]))))
            y1 = min(h - 1, int(round(float(shape["y"]) + float(shape["height"]))))
            if x1 > x0 and y1 > y0:
                draw.rectangle([x0, y0, x1, y1], fill=255)
        elif all(k in shape for k in ("x1", "y1", "x2", "y2")):
            x0, y0 = max(0, int(shape["x1"])), max(0, int(shape["y1"]))
            x1, y1 = min(w - 1, int(shape["x2"])), min(h - 1, int(shape["y2"]))
            if x1 > x0 and y1 > y0:
                draw.rectangle([x0, y0, x1, y1], fill=255)

    return mask


def _find_image_file(src_root: Path, split_name: str, filename: str) -> Path | None:
    direct = src_root / split_name / filename
    if direct.exists():
        return direct
    for cand in src_root.rglob(Path(filename).name):
        if cand.is_file() and "__MACOSX" not in cand.parts and not cand.name.startswith("._"):
            return cand
    return None


def convert_finditagain(src_dir: str | Path, out_dir: str | Path, splits: tuple[str, ...] = ("train", "val", "test")) -> Path:
    """Convert an unpacked FindItAgain directory into ReceiptTamperDataset format."""
    src_root = Path(src_dir)
    out_root = Path(out_dir)
    img_out = out_root / "images"
    mask_out = out_root / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    # Locate directory containing train.txt / val.txt / test.txt (handles nested zip root folder)
    index_root = src_root
    if not any((src_root / f"{s}.txt").exists() for s in splits):
        for cand in src_root.rglob("train.txt"):
            if "__MACOSX" in cand.parts or cand.name.startswith("._"):
                continue
            index_root = cand.parent
            break

    records: list[dict] = []
    forged_count = 0
    for split in splits:
        split_file = index_root / f"{split}.txt"
        if not split_file.exists():
            continue
        with split_file.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
                fname = norm.get("image") or norm.get("filename") or ""
                if not fname:
                    continue
                img_path = _find_image_file(index_root, split, fname)
                if img_path is None:
                    continue

                is_forged = norm.get("forged", "0") in ("1", "true", "True", "yes")
                ann_str = norm.get("forgery annotations", "") or norm.get("annotations", "")

                with Image.open(img_path) as im:
                    size = im.size

                mask = rasterize_via_forgery_mask(size, ann_str) if is_forged else Image.new("L", size, 0)
                if is_forged:
                    forged_count += 1

                stem = f"{split}_{img_path.stem}"
                dst_img_rel = f"images/{stem}{img_path.suffix.lower()}"
                dst_mask_rel = f"masks/{stem}.png"
                shutil.copy2(img_path, out_root / dst_img_rel)
                mask.save(out_root / dst_mask_rel, format="PNG")

                records.append(
                    {
                        "id": stem,
                        "split": split,
                        "image": dst_img_rel,
                        "mask": dst_mask_rel,
                        "tampered": bool(is_forged),
                        "attack_type": "finditagain_real" if is_forged else "authentic",
                    }
                )

    meta_path = out_root / "metadata.json"
    meta_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Prepared FindItAgain: {len(records)} receipts ({forged_count} forged) -> {meta_path}")
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ICDAR 2023 FindItAgain dataset with binary pixel masks.")
    parser.add_argument("--zip", dest="zip_path", type=str, default=None, help="Path to findit2.zip archive")
    parser.add_argument("--src", type=str, default=None, help="Path to already-unpacked FindItAgain directory")
    parser.add_argument("--out", type=str, default="data/finditagain", help="Output dataset directory")
    parser.add_argument("--download", action="store_true", help="Download official findit2.zip before converting")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="Splits to include")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if args.download and not args.zip_path:
        zip_target = out_dir.parent / "findit2.zip"
        zip_target.parent.mkdir(parents=True, exist_ok=True)
        if not zip_target.exists():
            print(f"Downloading {FINDITAGAIN_URL} -> {zip_target} ...")
            urllib.request.urlretrieve(FINDITAGAIN_URL, zip_target)
        args.zip_path = str(zip_target)

    if args.zip_path:
        unpack_dir = out_dir.parent / "_finditagain_raw"
        src_dir = extract_archive_safely(args.zip_path, unpack_dir)
    elif args.src:
        src_dir = Path(args.src)
    else:
        raise SystemExit("Provide --zip <path>, --src <dir>, or --download.")

    convert_finditagain(src_dir, out_dir, splits=tuple(args.splits))


if __name__ == "__main__":
    main()
