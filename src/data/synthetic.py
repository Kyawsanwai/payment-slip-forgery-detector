"""Anonymized synthetic mobile e-wallet receipt generator with pixel-level tamper masks.

Generates 0% real customer data across fictional wallet themes and applies the four
thesis forgery modes: text_replacement, copy_move, splicing, and inpainting.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .compression import recompress_jpeg

ATTACK_TYPES = ("text_replacement", "copy_move", "splicing", "inpainting")

WALLET_THEMES = (
    {"name": "PayWave Demo", "bg": (244, 247, 252), "header": (24, 90, 219), "accent": (16, 148, 86)},
    {"name": "KPay Sandbox", "bg": (245, 248, 246), "header": (14, 116, 144), "accent": (15, 118, 110)},
    {"name": "MetroWallet Test", "bg": (248, 246, 252), "header": (79, 70, 229), "accent": (22, 163, 74)},
)

_REGULAR_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans.ttf",
)
_BOLD_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _BOLD_CANDIDATES if bold else _REGULAR_CANDIDATES
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=font)
    return int(x0), int(y0), int(x1), int(y1)


def _render_base_receipt(
    rng: random.Random,
    theme: dict,
    width: int = 540,
    height: int = 900,
    amount_val: int | None = None,
) -> tuple[Image.Image, dict]:
    img = Image.new("RGB", (width, height), theme["bg"])
    draw = ImageDraw.Draw(img)

    # Top colored banner + centered receipt card with subtle e-wallet guilloche security pattern
    draw.rectangle([0, 0, width, 165], fill=theme["header"])
    card = (28, 110, width - 28, height - 45)
    draw.rounded_rectangle(card, radius=20, fill=(248, 249, 252), outline=(224, 229, 238), width=2)

    card_arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    in_card = (yy >= 182) & (yy <= height - 60) & (xx >= 36) & (xx <= width - 36)
    wave = 7.5 * np.sin(2.0 * np.pi * (xx + yy) / 14.0) * np.cos(2.0 * np.pi * (xx - yy) / 18.0)
    for c in range(3):
        card_arr[:, :, c] = np.where(in_card, np.clip(card_arr[:, :, c] + wave, 0.0, 255.0), card_arr[:, :, c])
    img = Image.fromarray(card_arr.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(26, bold=True)
    f_sub = _load_font(18, bold=False)
    f_amt = _load_font(42, bold=True)
    f_lbl = _load_font(18, bold=False)
    f_val = _load_font(20, bold=True)
    f_small = _load_font(15, bold=False)

    draw.text((40, 34), theme["name"], fill=(255, 255, 255), font=f_title)
    draw.text((40, 70), "Synthetic Payment Receipt (0% Real Data)", fill=(219, 234, 254), font=f_small)

    # Status pill
    draw.rounded_rectangle([185, 136, 355, 174], radius=18, fill=(232, 250, 240))
    draw.text((206, 145), "Transfer Success", fill=theme["accent"], font=f_sub)

    if amount_val is None:
        amount_val = rng.choice([15000, 25500, 45000, 68000, 95000, 120500, 240000])
    amount_str = f"-{amount_val:,} MMK"
    amt_xy = (118, 206)
    draw.text(amt_xy, amount_str, fill=(17, 24, 39), font=f_amt)
    amt_bbox = _text_box(draw, amt_xy, amount_str, f_amt)

    draw.line([(56, 282), (width - 56, 282)], fill=(232, 236, 242), width=2)

    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    hh = rng.randint(8, 22)
    mm = rng.randint(10, 59)
    ss = rng.randint(10, 59)
    ts_str = f"2026-{month:02d}-{day:02d} {hh:02d}:{mm:02d}:{ss:02d}"
    txn_str = f"TXN{rng.randint(10000000, 99999999)}"
    sender_str = f"09-***-**{rng.randint(1000, 9999)}"
    recv_str = f"Merchant #{rng.randint(100, 999)}"
    note_str = rng.choice(["Order Payment", "Invoice Settlement", "Shop Purchase", "Delivery Fee"])

    rows = [
        ("Transaction Time", ts_str, "timestamp"),
        ("Transaction No.", txn_str, "transaction_id"),
        ("From Account", sender_str, "sender"),
        ("Paid To", recv_str, "recipient"),
        ("Payment Method", "Wallet Balance", "method"),
        ("Note", note_str, "note"),
    ]

    fields: dict[str, dict] = {"amount": {"text": amount_str, "bbox": list(amt_bbox), "xy": list(amt_xy)}}
    y = 318
    for label, val, key in rows:
        draw.text((58, y), label, fill=(107, 114, 128), font=f_lbl)
        vx = 250
        draw.text((vx, y), val, fill=(17, 24, 39), font=f_val)
        fields[key] = {"text": val, "bbox": list(_text_box(draw, (vx, y), val, f_val)), "xy": [vx, y]}
        draw.line([(58, y + 48), (width - 58, y + 48)], fill=(241, 245, 249), width=1)
        y += 72

    draw.text(
        (58, height - 102),
        "Verification Ref: AUTO-SYNTHETIC-TEST-SLIP",
        fill=(148, 163, 184),
        font=f_small,
    )

    # Subtle realistic sensor/render grain so uniform areas aren't zero-variance synthetic flats
    arr = np.asarray(img, dtype=np.int16)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.integers(-2, 3, size=arr.shape, dtype=np.int16)
    noisy_img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")

    # Initial wallet export JPEG compression (authentic single-compression baseline)
    base_jpeg = recompress_jpeg(noisy_img, quality=92, subsampling=2)
    return base_jpeg, fields


def _apply_tamper(
    base_img: Image.Image,
    fields: dict,
    attack_type: str,
    rng: random.Random,
    theme: dict,
) -> tuple[Image.Image, Image.Image, str]:
    img = base_img.copy()
    mask = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(img)
    mask_draw = ImageDraw.Draw(mask)

    target_field = rng.choice(["amount", "timestamp", "transaction_id"])
    if attack_type in ("splicing", "inpainting"):
        target_field = "amount"
    elif attack_type == "copy_move":
        target_field = rng.choice(["transaction_id", "timestamp"])

    x0, y0, x1, y1 = fields[target_field]["bbox"]
    pad_x, pad_y = 18, 16
    box = (
        max(38, x0 - pad_x),
        max(186, y0 - pad_y),
        min(img.width - 38, x1 + pad_x),
        min(img.height - 62, y1 + pad_y),
    )

    if attack_type == "text_replacement":
        # Paint flat color-picked rectangle (erasing security micro-texture) + draw shifted/mismatched digits
        is_amt = target_field == "amount"
        orig_text = fields[target_field]["text"]
        if is_amt:
            new_val = rng.choice([750000, 880000, 950000, 1250000])
            new_text = f"-{new_val:,} MMK"
            f_norm = _load_font(42, bold=True)
            f_bad = _load_font(50, bold=True)
            draw.rectangle(box, fill=(254, 254, 255))
            tx, ty = fields["amount"]["xy"]
            draw.text((tx, ty - 5), new_text[:4], fill=(15, 20, 35), font=f_bad)
            prefix_w = draw.textlength(new_text[:4], font=f_bad)
            draw.text((tx + int(prefix_w) + 2, ty + 2), new_text[4:], fill=(17, 24, 39), font=f_norm)
            nb = _text_box(draw, (tx, ty - 5), new_text, f_bad)
            tbox = (min(box[0], nb[0] - 4), min(box[1], nb[1] - 4), max(box[2], nb[2] + 4), max(box[3], nb[3] + 4))
            mask_draw.rectangle(tbox, fill=255)
        else:
            f_norm = _load_font(20, bold=True)
            f_bad = _load_font(25, bold=True)
            draw.rectangle(box, fill=(254, 254, 255))
            tx, ty = fields[target_field]["xy"]
            split = max(3, len(orig_text) // 2)
            forged_tail = "".join(str(rng.randint(0, 9)) if c.isdigit() else c for c in orig_text[split:])
            draw.text((tx, ty), orig_text[:split], fill=(17, 24, 39), font=f_norm)
            pw = draw.textlength(orig_text[:split], font=f_norm)
            draw.text((tx + int(pw) + 1, ty - 4), forged_tail, fill=(10, 15, 28), font=f_bad)
            mask_draw.rectangle((box[0], box[1] - 4, min(img.width - 38, box[2] + 10), box[3] + 4), fill=255)

    elif attack_type == "copy_move":
        # Clone a same-scale value patch from a different row with marquee padding and vertical misalignment
        src_field = "timestamp" if target_field == "transaction_id" else "transaction_id"
        sx0, sy0, sx1, sy1 = fields[src_field]["bbox"]
        crop_box = (
            max(40, sx0 + 10),
            max(186, sy0 - 12),
            min(img.width - 40, sx0 + 105),
            min(img.height - 62, sy1 + 12),
        )
        patch = base_img.crop(crop_box)
        paste_x = min(img.width - 40 - patch.width, x0 + 36)
        paste_y = max(186, y0 - 18)
        img.paste(patch, (paste_x, paste_y))
        mask_draw.rectangle((paste_x, paste_y, paste_x + patch.width, paste_y + patch.height), fill=255)

    elif attack_type == "splicing":
        # Splice a donor amount box with shifted card tint and heavy Q45 compression artifacts
        pw, ph = box[2] - box[0], box[3] - box[1]
        donor = Image.new("RGB", (pw, ph), (235, 243, 255))
        d_draw = ImageDraw.Draw(donor)
        forged_amt = f"-{rng.choice([850000, 990000, 1450000]):,} MMK"
        d_draw.text((16, max(4, (ph - 44) // 2)), forged_amt, fill=(18, 22, 36), font=_load_font(42, bold=True))
        donor_q45 = recompress_jpeg(donor, quality=45, subsampling=2)
        img.paste(donor_q45, (box[0], box[1]))
        mask_draw.rectangle(box, fill=255)

    elif attack_type == "inpainting":
        # Simulate AI/content-aware background erase (blur + cool-white fill) and forged digit overlay
        region = img.crop(box).filter(ImageFilter.GaussianBlur(radius=6.0))
        r_arr = np.asarray(region, dtype=np.float32)
        smooth_fill = np.clip(0.25 * r_arr + 0.75 * np.array([239.0, 245.0, 254.0]), 0, 255).astype(np.uint8)
        img.paste(Image.fromarray(smooth_fill), (box[0], box[1]))
        f_forged = _load_font(48, bold=True)
        tx, ty = fields["amount"]["xy"]
        forged_amt = f"-{rng.choice([550000, 720000, 980000]):,} MMK"
        draw.text((tx, ty - 4), forged_amt, fill=(18, 22, 36), font=f_forged)
        nb = _text_box(draw, (tx, ty - 4), forged_amt, f_forged)
        tbox = (min(box[0], nb[0] - 4), min(box[1], nb[1] - 4), max(box[2], nb[2] + 4), max(box[3], nb[3] + 4))
        mask_draw.rectangle(tbox, fill=255)
    else:
        raise ValueError(f"Unsupported attack_type '{attack_type}'. Expected one of {ATTACK_TYPES}")

    return img, mask, target_field


def generate_receipt_sample(
    seed: int = 0,
    tampered: bool = False,
    attack_type: str | None = None,
) -> tuple[Image.Image, Image.Image, dict]:
    """Generate a single synthetic receipt, its pixel mask, and metadata."""
    rng = random.Random(seed)
    theme = WALLET_THEMES[seed % len(WALLET_THEMES)]
    base_img, fields = _render_base_receipt(rng, theme)

    if not tampered:
        mask = Image.new("L", base_img.size, 0)
        meta = {
            "seed": seed,
            "wallet": theme["name"],
            "tampered": False,
            "attack_type": "authentic",
            "tampered_field": None,
            "fields": fields,
        }
        return base_img, mask, meta

    chosen_attack = attack_type or ATTACK_TYPES[seed % len(ATTACK_TYPES)]
    forged_img, mask, target_field = _apply_tamper(base_img, fields, chosen_attack, rng, theme)
    meta = {
        "seed": seed,
        "wallet": theme["name"],
        "tampered": True,
        "attack_type": chosen_attack,
        "tampered_field": target_field,
        "fields": fields,
    }
    return forged_img, mask, meta


def generate_dataset(out_dir: str | Path, count: int = 300, seed: int = 42) -> Path:
    """Generate a balanced synthetic dataset (50% authentic, 50% forged across 4 attacks)."""
    root = Path(out_dir)
    img_dir = root / "images"
    mask_dir = root / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for i in range(count):
        is_tampered = (i % 2) == 1
        attack = ATTACK_TYPES[(i // 2) % len(ATTACK_TYPES)] if is_tampered else None
        img, mask, meta = generate_receipt_sample(seed=seed + i, tampered=is_tampered, attack_type=attack)
        stem = f"slip_{i:04d}_{meta['attack_type']}"
        img_rel = f"images/{stem}.jpg"
        mask_rel = f"masks/{stem}.png"
        # Save final export at Q90 so authentic/tampered share container format
        img.save(root / img_rel, format="JPEG", quality=90, subsampling=2)
        mask.save(root / mask_rel, format="PNG")
        meta["id"] = stem
        meta["image"] = img_rel
        meta["mask"] = mask_rel
        records.append(meta)

    meta_path = root / "metadata.json"
    meta_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return meta_path
