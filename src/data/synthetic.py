"""Anonymized synthetic mobile e-wallet receipt generator with pixel-level tamper masks.

Generates 0% real customer data (default: KBZPay-style mobile receipt layout, plus
optional generic multi-wallet templates) and applies the four thesis forgery modes:
text_replacement, copy_move, splicing, and inpainting.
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

_SYNTHETIC_NAMES = (
    "Aung Min",
    "Su Hlaing",
    "Kyaw Zin",
    "May Thandar",
    "Htet Aung",
    "Nandar Win",
    "Thura Lin",
    "Ei Mon",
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
_SANS_POOL_CANDIDATES = (
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/roboto/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
_AVAILABLE_SANS_FONTS = tuple(p for p in _SANS_POOL_CANDIDATES if Path(p).exists())


def _load_font(
    size: int,
    bold: bool = False,
    font_path: str | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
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


def _draw_synthetic_qr(draw: ImageDraw.ImageDraw, x0: int, y0: int, size: int, rng: random.Random) -> None:
    """Draw a deterministic synthetic 21x21 QR-like matrix (0% real payment payload)."""
    n = 21
    cell = size // n
    # Finder squares (top-left, top-right, bottom-left)
    for fx, fy in ((0, 0), (n - 7, 0), (0, n - 7)):
        draw.rectangle([x0 + fx * cell, y0 + fy * cell, x0 + (fx + 7) * cell, y0 + (fy + 7) * cell], fill=(20, 20, 20))
        draw.rectangle([x0 + (fx + 1) * cell, y0 + (fy + 1) * cell, x0 + (fx + 6) * cell, y0 + (fy + 6) * cell], fill=(255, 255, 255))
        draw.rectangle([x0 + (fx + 2) * cell, y0 + (fy + 2) * cell, x0 + (fx + 5) * cell, y0 + (fy + 5) * cell], fill=(20, 20, 20))

    for r in range(n):
        for c in range(n):
            in_finder = (r < 8 and c < 8) or (r < 8 and c >= n - 8) or (r >= n - 8 and c < 8)
            if not in_finder and rng.random() < 0.48:
                draw.rectangle([x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell], fill=(20, 20, 20))


def _render_kbz_style_receipt(
    rng: random.Random,
    width: int = 540,
    height: int = 1080,
    amount_val: float | None = None,
    realistic_flat: bool = False,
) -> tuple[Image.Image, dict]:
    """Render an anonymized KBZPay-style mobile payment slip (0% real customer data).

    When realistic_flat=True, uses a pure #FFFFFF background (no synthetic guilloche
    texture) and varies phone screenshot resolution so neural networks learn real
    compression, font, and layout cues rather than synthetic background shortcuts.
    """
    kbz_blue = rng.choice([(11, 88, 168), (0, 82, 165), (16, 92, 174)]) if realistic_flat else (11, 88, 168)
    bg_color = rng.choice([(255, 255, 255), (254, 254, 255), (253, 254, 255)]) if realistic_flat else (250, 251, 253)
    img = Image.new("RGB", (width, height), bg_color)

    if not realistic_flat:
        # Subtle security micro-texture for zero-training heuristic demos
        arr = np.asarray(img, dtype=np.float32)
        yy, xx = np.mgrid[0:height, 0:width]
        in_body = (yy >= 48) & (yy <= height - 8) & (xx >= 8) & (xx <= width - 8)
        wave = 7.0 * np.sin(2.0 * np.pi * (xx + yy) / 14.0) * np.cos(2.0 * np.pi * (xx - yy) / 18.0)
        for c in range(3):
            arr[:, :, c] = np.where(in_body, np.clip(arr[:, :, c] + wave, 0.0, 255.0), arr[:, :, c])
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Rotate sans-serif fonts & screen variants ("<- Details" vs Post-Transfer) in realistic_flat mode
    font_path = rng.choice(_AVAILABLE_SANS_FONTS) if (realistic_flat and _AVAILABLE_SANS_FONTS) else None
    is_details_screen = realistic_flat and (rng.random() < 0.5)
    dy = rng.randint(-10, 14) if realistic_flat else 0
    if is_details_screen:
        dy += 58

    # Top blue mobile status bar (+ optional "<- Details" navigation bar)
    header_h = 114 if is_details_screen else 46
    draw.rectangle([0, 0, width, header_h], fill=kbz_blue)
    f_stat = _load_font(16, bold=True, font_path=font_path)
    draw.text((24, 14), f"{rng.randint(1, 22):d}:{rng.randint(10, 59):02d}", fill=(255, 255, 255), font=f_stat)
    draw.text((width - 110, 14), f"4G  {rng.randint(32, 98)}%", fill=(255, 255, 255), font=f_stat)
    if is_details_screen:
        f_nav = _load_font(23, bold=False, font_path=font_path)
        draw.text((26, 66), "<-   Details", fill=(255, 255, 255), font=f_nav)

    # Centered blue checkmark circle + "Payment Successful"
    cx, cy, r = width // 2, 134 + dy, 36 if is_details_screen else 38
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=kbz_blue)
    draw.line([(cx - 16, cy + 2), (cx - 4, cy + 14), (cx + 18, cy - 12)], fill=(255, 255, 255), width=5)

    f_ok = _load_font(22, bold=False, font_path=font_path)
    ok_txt = "Payment Successful"
    ok_w = draw.textlength(ok_txt, font=f_ok)
    draw.text(((width - ok_w) / 2, 188 + dy), ok_txt, fill=(43, 96, 142), font=f_ok)

    # Centered large hero amount: "-45,000.00 (Ks)"
    if amount_val is None:
        amount_val = float(rng.choice([1000, 5000, 12000, 15000, 25500, 45000, 85000, 120500, 250000]))
    amt_num = f"-{amount_val:,.2f}"
    hero_sz = rng.randint(43, 48) if realistic_flat else 46
    f_hero = _load_font(hero_sz, bold=False, font_path=font_path)
    f_unit = _load_font(18, bold=False, font_path=font_path)
    num_w = draw.textlength(amt_num, font=f_hero)
    unit_w = draw.textlength(" (Ks)", font=f_unit)
    amt_x = int((width - (num_w + unit_w)) / 2)
    amt_y = 236 + dy
    draw.text((amt_x, amt_y), amt_num, fill=(20, 20, 20), font=f_hero)
    draw.text((amt_x + int(num_w) + 4, amt_y + int(hero_sz * 0.50)), "(Ks)", fill=(65, 65, 65), font=f_unit)
    amt_bbox = _text_box(draw, (amt_x, amt_y), amt_num, f_hero)

    # Thin divider line below hero amount
    draw.line([(44, 316 + dy), (width - 44, 316 + dy)], fill=(230, 233, 238), width=1)

    # 6-row key-value detail table (left gray label, right-aligned dark value)
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    hh = rng.randint(8, 22)
    mm = rng.randint(10, 59)
    ss = rng.randint(10, 59)
    ts_str = f"{day:02d}/{month:02d}/2026 {hh:02d}:{mm:02d}:{ss:02d}"
    txn_str = "0100" + "".join(str(rng.randint(0, 9)) for _ in range(16))
    tx_type = rng.choice(["Transfer", "Payment", "Quick Pay"])
    rec_name = rng.choice(_SYNTHETIC_NAMES)
    rec_phone = f"(******{rng.randint(1000, 9999)})"
    recipient = f"{rec_name} {rec_phone}"
    row_amt = f"{amt_num} Ks"
    note_str = rng.choice(["Bill", "Order", "Payment", "Delivery"])

    val_sz = rng.randint(18, 20) if realistic_flat else 19
    f_lbl = _load_font(18, bold=False, font_path=font_path)
    f_val = _load_font(val_sz, bold=False, font_path=font_path)
    rows = [
        ("Transaction Time", ts_str, "timestamp"),
        ("Transaction No." if is_details_screen else "Transaction No", txn_str, "transaction_id"),
        ("Transaction Type", tx_type, "tx_type"),
        ("Transfer To", recipient, "recipient"),
        ("Amount", row_amt, "row_amount"),
        ("Notes", note_str, "note"),
    ]

    fields: dict[str, dict] = {
        "amount": {
            "text": amt_num,
            "bbox": list(amt_bbox),
            "xy": [amt_x, amt_y],
            "font_size": hero_sz,
            "bold": False,
            "font_path": font_path,
        },
    }
    y = 344 + dy
    right_margin = width - 44
    for label, val, key in rows:
        draw.text((44, y), label, fill=(140, 145, 152), font=f_lbl)
        if key == "recipient" and is_details_screen and rng.random() < 0.65:
            # Two-line Transfer To matching Android KBZPay Details layout
            w1 = draw.textlength(rec_name, font=f_val)
            w2 = draw.textlength(rec_phone, font=f_val)
            vx1, vx2 = int(right_margin - w1), int(right_margin - w2)
            draw.text((vx1, y), rec_name, fill=(40, 44, 52), font=f_val)
            draw.text((vx2, y + 24), rec_phone, fill=(40, 44, 52), font=f_val)
            b1 = _text_box(draw, (vx1, y), rec_name, f_val)
            b2 = _text_box(draw, (vx2, y + 24), rec_phone, f_val)
            fields[key] = {
                "text": val,
                "bbox": [min(b1[0], b2[0]), b1[1], max(b1[2], b2[2]), b2[3]],
                "xy": [vx1, y],
                "font_size": val_sz,
                "bold": False,
                "font_path": font_path,
            }
            y += 66
        else:
            vw = draw.textlength(val, font=f_val)
            vx = int(right_margin - vw)
            draw.text((vx, y), val, fill=(40, 44, 52), font=f_val)
            fields[key] = {
                "text": val,
                "bbox": list(_text_box(draw, (vx, y), val, f_val)),
                "xy": [vx, y],
                "font_size": val_sz,
                "bold": False,
                "font_path": font_path,
            }
            y += 46

    def _draw_footer_badge(badge_y: int, badge_s: int = 98) -> None:
        badge_x = 148
        draw.rounded_rectangle([badge_x, badge_y, badge_x + badge_s, badge_y + badge_s], radius=18, fill=kbz_blue)
        draw.text((badge_x + 15, badge_y + 20), "KBZ", fill=(255, 255, 255), font=_load_font(26, bold=True, font_path=font_path))
        draw.text((badge_x + 24, badge_y + 52), "Mock", fill=(219, 234, 254), font=_load_font(20, bold=False, font_path=font_path))

        draw.line([(width // 2, badge_y + 8), (width // 2, badge_y + badge_s - 8)], fill=(224, 228, 234), width=1)
        _draw_synthetic_qr(draw, width // 2 + 24, badge_y, badge_s, rng)

        cap_txt = "Scan to verify payment"
        f_cap = _load_font(16, bold=False, font_path=font_path)
        cap_w = draw.textlength(cap_txt, font=f_cap)
        draw.text(((width - cap_w) / 2, badge_y + badge_s + 16), cap_txt, fill=(43, 96, 142), font=f_cap)

    btn_sz = rng.randint(22, 27) if realistic_flat else 22
    f_btn = _load_font(btn_sz, bold=False, font_path=font_path)
    btn_x0, btn_x1 = 138, width - 138
    if is_details_screen:
        # Details screen footer: light outlined "Save E-receipt" button + optional verification badge/QR
        btn_y0 = min(height - 250, max(y + 28, 710))
        draw.rounded_rectangle(
            [btn_x0, btn_y0, btn_x1, btn_y0 + 54],
            radius=8,
            fill=(248, 249, 251),
            outline=(220, 224, 230),
            width=2,
        )
        sv_txt = "Save E-receipt"
        sv_bw = draw.textlength(sv_txt, font=f_btn)
        draw.text(
            ((width - sv_bw) / 2, btn_y0 + 14),
            sv_txt,
            fill=(22, 25, 30) if realistic_flat else (45, 48, 54),
            font=f_btn,
        )
        if rng.random() < 0.80:
            _draw_footer_badge(min(height - 154, btn_y0 + 128), badge_s=104)
    else:
        # Post-transfer verification block: anonymized KPay-style badge + synthetic QR code + OK / Save buttons
        _draw_footer_badge(706 + dy, badge_s=98)

        draw.rounded_rectangle([btn_x0, 888, btn_x1, 942], radius=8, fill=kbz_blue)
        ok_bw = draw.textlength("OK", font=f_btn)
        draw.text(((width - ok_bw) / 2, 902), "OK", fill=(255, 255, 255), font=f_btn)

        draw.rounded_rectangle([btn_x0, 966, btn_x1, 1020], radius=8, fill=(236, 236, 238))
        sv_txt = "Save E-receipt"
        sv_bw = draw.textlength(sv_txt, font=f_btn)
        draw.text(((width - sv_bw) / 2, 980), sv_txt, fill=(65, 68, 74), font=f_btn)

    if realistic_flat:
        scale = rng.choice([1.0, 1.2, 1.3333333])
        if scale > 1.01:
            new_w, new_h = int(round(width * scale)), int(round(height * scale))
            img = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
            for info in fields.values():
                info["bbox"] = [int(round(v * scale)) for v in info["bbox"]]
                info["xy"] = [int(round(v * scale)) for v in info["xy"]]
                info["font_size"] = int(round(info["font_size"] * scale))

    init_q = rng.choice([78, 82, 86, 90, 92, 95]) if realistic_flat else 92
    base_jpeg = recompress_jpeg(img, quality=init_q, subsampling=2)
    return base_jpeg, fields


def _render_generic_receipt(
    rng: random.Random,
    theme: dict,
    width: int = 540,
    height: int = 900,
    amount_val: int | None = None,
    realistic_flat: bool = False,
) -> tuple[Image.Image, dict]:
    img = Image.new("RGB", (width, height), theme["bg"])
    draw = ImageDraw.Draw(img)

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

    fields: dict[str, dict] = {
        "amount": {"text": amount_str, "bbox": list(amt_bbox), "xy": list(amt_xy), "font_size": 42, "bold": True},
    }
    y = 318
    for label, val, key in rows:
        draw.text((58, y), label, fill=(107, 114, 128), font=f_lbl)
        vx = 250
        draw.text((vx, y), val, fill=(17, 24, 39), font=f_val)
        fields[key] = {
            "text": val,
            "bbox": list(_text_box(draw, (vx, y), val, f_val)),
            "xy": [vx, y],
            "font_size": 20,
            "bold": True,
        }
        draw.line([(58, y + 48), (width - 58, y + 48)], fill=(241, 245, 249), width=1)
        y += 72

    draw.text((58, height - 102), "Verification Ref: AUTO-SYNTHETIC-TEST-SLIP", fill=(148, 163, 184), font=f_small)
    if realistic_flat:
        scale = rng.choice([1.0, 1.3333333])
        if scale > 1.01:
            new_w, new_h = int(round(width * scale)), int(round(height * scale))
            img = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
            for info in fields.values():
                info["bbox"] = [int(round(v * scale)) for v in info["bbox"]]
                info["xy"] = [int(round(v * scale)) for v in info["xy"]]
                info["font_size"] = int(round(info["font_size"] * scale))

    base_jpeg = recompress_jpeg(img, quality=92, subsampling=2)
    return base_jpeg, fields


def _apply_tamper(
    base_img: Image.Image,
    fields: dict,
    attack_type: str,
    rng: random.Random,
    is_kbz: bool,
    realistic_flat: bool = False,
) -> tuple[Image.Image, Image.Image, str]:
    img = base_img.copy()
    mask = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(img)
    mask_draw = ImageDraw.Draw(mask)

    if realistic_flat and is_kbz and "row_amount" in fields:
        # Spread ALL 4 attacks evenly across numerical fields so models cannot memorize the hero amount box
        candidate_fields = ["amount", "timestamp", "transaction_id", "row_amount"]
        target_field = rng.choice(candidate_fields)
    else:
        target_field = rng.choice(["amount", "timestamp", "transaction_id"])
        if attack_type in ("splicing", "inpainting"):
            target_field = "amount"
        elif attack_type == "copy_move":
            target_field = rng.choice(["transaction_id", "timestamp"])

    finfo = fields[target_field]
    x0, y0, x1, y1 = finfo["bbox"]
    pad_x, pad_y = 18, 14
    box = (
        max(32, x0 - pad_x),
        max(150, y0 - pad_y),
        min(img.width - 32, x1 + pad_x),
        min(img.height - 120, y1 + pad_y),
    )

    fsize = int(finfo["font_size"])
    fbold = bool(finfo["bold"])
    base_font_path = finfo.get("font_path")

    def _forged_text_for(field_name: str) -> str:
        if field_name == "amount":
            val = rng.choice([550000, 720000, 850000, 990000, 1450000])
            return f"-{val:,.2f}" if is_kbz else f"-{val:,} MMK"
        if field_name == "row_amount":
            val = rng.choice([550000, 720000, 850000, 990000])
            return f"-{val:,.2f} Ks"
        if field_name == "transaction_id":
            return "0100" + "".join(str(rng.randint(0, 9)) for _ in range(16))
        return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026 {rng.randint(8, 22):02d}:{rng.randint(10, 59):02d}:{rng.randint(10, 59):02d}"

    if attack_type == "text_replacement":
        is_amt = target_field == "amount"
        orig_text = finfo["text"]
        f_norm = _load_font(fsize, bold=fbold, font_path=base_font_path)
        alt_font = rng.choice(_AVAILABLE_SANS_FONTS) if (realistic_flat and _AVAILABLE_SANS_FONTS) else base_font_path
        f_bad = _load_font(int(round(fsize * 1.20)), bold=fbold, font_path=alt_font)
        draw.rectangle(box, fill=(255, 255, 255))
        tx, ty = finfo["xy"]
        if is_amt:
            new_text = _forged_text_for("amount")
            draw.text((tx, ty - 5), new_text[:4], fill=(15, 20, 35), font=f_bad)
            prefix_w = draw.textlength(new_text[:4], font=f_bad)
            draw.text((tx + int(prefix_w) + 2, ty + 2), new_text[4:], fill=(20, 22, 30), font=f_norm)
            nb = _text_box(draw, (tx, ty - 5), new_text, f_bad)
            tbox = (min(box[0], nb[0] - 4), min(box[1], nb[1] - 4), max(box[2], nb[2] + 4), max(box[3], nb[3] + 4))
            mask_draw.rectangle(tbox, fill=255)
        else:
            split = max(3, len(orig_text) // 2)
            forged_tail = "".join(str(rng.randint(0, 9)) if c.isdigit() else c for c in orig_text[split:])
            draw.text((tx, ty), orig_text[:split], fill=(36, 40, 48), font=f_norm)
            pw = draw.textlength(orig_text[:split], font=f_norm)
            draw.text((tx + int(pw) + 1, ty - 6), forged_tail, fill=(14, 18, 28), font=f_bad)
            mask_draw.rectangle((box[0], box[1] - 6, min(img.width - 32, box[2] + 10), box[3] + 4), fill=255)

    elif attack_type == "copy_move":
        src_field = "timestamp" if target_field != "timestamp" else "transaction_id"
        sx0, sy0, sx1, sy1 = fields[src_field]["bbox"]
        crop_box = (
            max(40, sx0 + 8),
            max(150, sy0 - 12),
            min(img.width - 36, sx0 + 104),
            min(img.height - 120, sy1 + 12),
        )
        patch = base_img.crop(crop_box)
        paste_x = min(img.width - 36 - patch.width, x0 + 24)
        paste_y = max(150, y0 - 14)
        img.paste(patch, (paste_x, paste_y))
        mask_draw.rectangle((paste_x, paste_y, paste_x + patch.width, paste_y + patch.height), fill=255)

    elif attack_type == "splicing":
        pw, ph = max(20, box[2] - box[0]), max(20, box[3] - box[1])
        donor_bg = (252, 254, 255) if realistic_flat else (235, 243, 255)
        donor = Image.new("RGB", (pw, ph), donor_bg)
        d_draw = ImageDraw.Draw(donor)
        forged_txt = _forged_text_for(target_field)
        alt_font = rng.choice(_AVAILABLE_SANS_FONTS) if (realistic_flat and _AVAILABLE_SANS_FONTS) else base_font_path
        d_draw.text((12, max(4, (ph - fsize) // 2)), forged_txt, fill=(18, 22, 36), font=_load_font(fsize, bold=fbold, font_path=alt_font))
        donor_q45 = recompress_jpeg(donor, quality=45, subsampling=2)
        img.paste(donor_q45, (box[0], box[1]))
        mask_draw.rectangle(box, fill=255)

    elif attack_type == "inpainting":
        region = img.crop(box).filter(ImageFilter.GaussianBlur(radius=6.0))
        r_arr = np.asarray(region, dtype=np.float32)
        fill_rgb = np.array([254.0, 254.0, 255.0]) if realistic_flat else np.array([239.0, 245.0, 254.0])
        smooth_fill = np.clip(0.25 * r_arr + 0.75 * fill_rgb, 0, 255).astype(np.uint8)
        img.paste(Image.fromarray(smooth_fill), (box[0], box[1]))
        alt_font = rng.choice(_AVAILABLE_SANS_FONTS) if (realistic_flat and _AVAILABLE_SANS_FONTS) else base_font_path
        f_forged = _load_font(int(round(fsize * 1.12)), bold=fbold, font_path=alt_font)
        tx, ty = finfo["xy"]
        forged_txt = _forged_text_for(target_field)
        draw.text((tx, ty - 4), forged_txt, fill=(18, 22, 36), font=f_forged)
        nb = _text_box(draw, (tx, ty - 4), forged_txt, f_forged)
        tbox = (min(box[0], nb[0] - 4), min(box[1], nb[1] - 4), max(box[2], nb[2] + 4), max(box[3], nb[3] + 4))
        mask_draw.rectangle(tbox, fill=255)
    else:
        raise ValueError(f"Unsupported attack_type '{attack_type}'. Expected one of {ATTACK_TYPES}")

    return img, mask, target_field


def generate_receipt_sample(
    seed: int = 0,
    tampered: bool = False,
    attack_type: str | None = None,
    template: str = "kbz_style",
    realistic_flat: bool = False,
) -> tuple[Image.Image, Image.Image, dict]:
    """Generate a single synthetic receipt, its pixel mask, and metadata."""
    rng = random.Random(seed)
    use_kbz = (template == "kbz_style") or (template == "all" and (seed % 2 == 0))

    if use_kbz:
        base_img, fields = _render_kbz_style_receipt(rng, realistic_flat=realistic_flat)
        wallet_name = "KBZPay Mock (0% Real Data)"
    else:
        theme = WALLET_THEMES[seed % len(WALLET_THEMES)]
        base_img, fields = _render_generic_receipt(rng, theme, realistic_flat=realistic_flat)
        wallet_name = theme["name"]

    if not tampered:
        mask = Image.new("L", base_img.size, 0)
        meta = {
            "seed": seed,
            "wallet": wallet_name,
            "template": "kbz_style" if use_kbz else "generic",
            "realistic_flat": realistic_flat,
            "tampered": False,
            "attack_type": "authentic",
            "tampered_field": None,
            "fields": fields,
        }
        return base_img, mask, meta

    chosen_attack = attack_type or ATTACK_TYPES[seed % len(ATTACK_TYPES)]
    forged_img, mask, target_field = _apply_tamper(
        base_img, fields, chosen_attack, rng, is_kbz=use_kbz, realistic_flat=realistic_flat
    )
    meta = {
        "seed": seed,
        "wallet": wallet_name,
        "template": "kbz_style" if use_kbz else "generic",
        "realistic_flat": realistic_flat,
        "tampered": True,
        "attack_type": chosen_attack,
        "tampered_field": target_field,
        "fields": fields,
    }
    return forged_img, mask, meta


def generate_dataset(
    out_dir: str | Path,
    count: int = 300,
    seed: int = 42,
    template: str = "kbz_style",
    realistic_flat: bool = False,
) -> Path:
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
        img, mask, meta = generate_receipt_sample(
            seed=seed + i,
            tampered=is_tampered,
            attack_type=attack,
            template=template,
            realistic_flat=realistic_flat,
        )
        stem = f"slip_{i:04d}_{meta['attack_type']}"
        img_rel = f"images/{stem}.jpg"
        mask_rel = f"masks/{stem}.png"
        img.save(root / img_rel, format="JPEG", quality=90, subsampling=2)
        mask.save(root / mask_rel, format="PNG")
        meta["id"] = stem
        meta["image"] = img_rel
        meta["mask"] = mask_rel
        records.append(meta)

    meta_path = root / "metadata.json"
    meta_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return meta_path
