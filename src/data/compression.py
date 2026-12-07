"""Automated JPEG & social-media re-compression simulator (Viber, Messenger, Telegram, Q90/Q75/Q50)."""

from __future__ import annotations

import io
from PIL import Image

# (max_long_side_px, jpeg_quality) approximating messaging app pipelines
PLATFORM_PRESETS: dict[str, tuple[int, int]] = {
    "telegram": (1280, 78),
    "viber": (1280, 72),
    "messenger": (960, 65),
}


def _resize_max_side(
    img: Image.Image,
    max_side: int | None,
    resample: Image.Resampling,
) -> Image.Image:
    if not max_side or max(img.size) <= max_side:
        return img
    w, h = img.size
    scale = max_side / float(max(w, h))
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return img.resize(new_size, resample=resample)


def recompress_jpeg(
    img: Image.Image,
    quality: int = 75,
    max_side: int | None = None,
    subsampling: int = 2,
) -> Image.Image:
    """Re-save an RGB image through JPEG compression with optional downscaling."""
    if not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality must be in [1, 100], got {quality}")
    rgb = img.convert("RGB")
    rgb = _resize_max_side(rgb, max_side, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=int(quality), subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as reloaded:
        return reloaded.convert("RGB")


def simulate_platform(img: Image.Image, platform: str) -> Image.Image:
    """Apply a named messaging-app re-compression preset."""
    key = platform.strip().lower()
    if key not in PLATFORM_PRESETS:
        raise ValueError(f"Unknown platform '{platform}'. Choose from {list(PLATFORM_PRESETS)}")
    max_side, quality = PLATFORM_PRESETS[key]
    return recompress_jpeg(img, quality=quality, max_side=max_side, subsampling=2)


def recompress_pair(
    img: Image.Image,
    mask: Image.Image | None = None,
    quality: int | None = None,
    platform: str | None = None,
) -> tuple[Image.Image, Image.Image | None]:
    """Re-compress image and resize ground-truth binary mask in lockstep."""
    if platform is not None:
        key = platform.strip().lower()
        if key not in PLATFORM_PRESETS:
            raise ValueError(f"Unknown platform '{platform}'.")
        max_side, q = PLATFORM_PRESETS[key]
    elif quality is not None:
        max_side, q = None, quality
    else:
        return img.convert("RGB"), mask.convert("L") if mask is not None else None

    out_img = recompress_jpeg(img, quality=q, max_side=max_side, subsampling=2)
    out_mask = None
    if mask is not None:
        out_mask = _resize_max_side(mask.convert("L"), max_side, Image.Resampling.NEAREST)
    return out_img, out_mask
