"""Native-resolution multi-domain forensic feature extraction (ELA, SRM, 8x8 DCT).

All forensic cues are extracted at native image resolution FIRST so the original 8x8
JPEG DCT block grid and text aspect ratios are preserved before 512x512 letterboxing.
"""

from __future__ import annotations

import io
import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import convolve, median_filter, uniform_filter

# Three canonical Fridrich Spatial Rich Model (SRM) high-pass residual kernels
_SRM_KERNELS = (
    np.array([[0.0, 0.0, 0.0], [-1.0, 2.0, -1.0], [0.0, 0.0, 0.0]], dtype=np.float32) / 2.0,
    np.array([[0.0, -1.0, 0.0], [0.0, 2.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32) / 2.0,
    np.array([[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]], dtype=np.float32) / 4.0,
)


def compute_ela(img: Image.Image, quality: int = 90, scale: float = 15.0) -> np.ndarray:
    """Compute native-resolution Error Level Analysis map in [0, 1], shape (H, W, 3)."""
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    with Image.open(buf) as recomp:
        recomp_arr = np.asarray(recomp.convert("RGB"), dtype=np.float32)
    orig_arr = np.asarray(rgb, dtype=np.float32)
    diff = np.abs(orig_arr - recomp_arr) / 255.0
    return np.clip(diff * scale, 0.0, 1.0).astype(np.float32)


def compute_srm_residuals(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 3-channel SRM noise residuals in [-1, 1] and local noise variance in [0, 1]."""
    channels = []
    for k in _SRM_KERNELS:
        res = convolve(gray, k, mode="reflect")
        # Truncate large text edges so high-pass noise residuals remain sensitive to subtle edits
        channels.append(np.clip(res * 5.0, -1.0, 1.0))
    srm_signed = np.stack(channels, axis=-1).astype(np.float32)

    hp_energy = np.mean(srm_signed ** 2, axis=-1)
    local_var = uniform_filter(hp_energy, size=9, mode="reflect")
    p99 = float(np.percentile(local_var, 99.5)) + 1e-6
    noise_var = np.clip(local_var / p99, 0.0, 1.0).astype(np.float32)
    return srm_signed, noise_var


def compute_dct_anomaly(gray: np.ndarray) -> np.ndarray:
    """Compute 8x8 JPEG DCT mid/high-frequency AC inconsistency map at native grid alignment."""
    h, w = gray.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    padded = np.pad(gray, ((0, pad_h), (0, pad_w)), mode="edge")
    bh, bw = padded.shape[0] // 8, padded.shape[1] // 8

    blocks = padded.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3) - 0.5
    coeffs = np.abs(dctn(blocks, axes=(-2, -1), norm="ortho"))

    # Sum AC frequency coefficients (u + v >= 2) per 8x8 block
    u, v = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    ac_mask = (u + v) >= 2
    ac_energy = coeffs[:, :, ac_mask].mean(axis=-1)

    local_med = median_filter(ac_energy, size=5, mode="reflect")
    inconsistency = np.abs(ac_energy - local_med)
    upsampled = np.repeat(np.repeat(inconsistency, 8, axis=0), 8, axis=1)[:h, :w]

    scale = float(np.percentile(upsampled, 99.0)) + 1e-6
    return np.clip(upsampled / scale, 0.0, 1.0).astype(np.float32)


def _resize_float_array(arr: np.ndarray, new_w: int, new_h: int, nearest: bool) -> np.ndarray:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    if arr.ndim == 2:
        pil = Image.fromarray(arr.astype(np.float32), mode="F")
        return np.asarray(pil.resize((new_w, new_h), resample=resample), dtype=np.float32)
    # Multi-channel (H, W, C)
    chs = [
        np.asarray(Image.fromarray(arr[:, :, c].astype(np.float32), mode="F").resize((new_w, new_h), resample=resample), dtype=np.float32)
        for c in range(arr.shape[2])
    ]
    return np.stack(chs, axis=-1)


def letterbox_512(
    arr: np.ndarray,
    size: int = 512,
    nearest: bool = False,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Aspect-preserving resize + symmetric padding to (size, size[, C])."""
    orig_h, orig_w = arr.shape[:2]
    scale = size / float(max(orig_h, orig_w))
    new_h = max(1, int(round(orig_h * scale)))
    new_w = max(1, int(round(orig_w * scale)))
    resized = _resize_float_array(arr, new_w=new_w, new_h=new_h, nearest=nearest)

    top = (size - new_h) // 2
    left = (size - new_w) // 2
    out_shape = (size, size) if arr.ndim == 2 else (size, size, arr.shape[2])
    canvas = np.full(out_shape, pad_value, dtype=np.float32)
    canvas[top : top + new_h, left : left + new_w] = resized

    meta = {
        "orig_h": orig_h,
        "orig_w": orig_w,
        "top": top,
        "left": left,
        "new_h": new_h,
        "new_w": new_w,
        "size": size,
    }
    return canvas, meta


def unletterbox_mask(mask_512: np.ndarray, meta: dict) -> np.ndarray:
    """Invert letterbox_512 to recover a native-resolution (orig_h, orig_w) heatmap."""
    top, left = meta["top"], meta["left"]
    cropped = mask_512[top : top + meta["new_h"], left : left + meta["new_w"]]
    return _resize_float_array(cropped, new_w=meta["orig_w"], new_h=meta["orig_h"], nearest=False)


def extract_all_features(img: Image.Image, size: int = 512, ela_quality: int = 90) -> dict:
    """Extract native forensic maps and 512x512 model-ready CHW float32 tensors."""
    rgb_img = img.convert("RGB")
    rgb_native = np.asarray(rgb_img, dtype=np.float32) / 255.0
    gray_native = (0.299 * rgb_native[:, :, 0] + 0.587 * rgb_native[:, :, 1] + 0.114 * rgb_native[:, :, 2]).astype(np.float32)

    ela_native = compute_ela(rgb_img, quality=ela_quality)
    srm_native, noise_var_native = compute_srm_residuals(gray_native)
    dct_native = compute_dct_anomaly(gray_native)
    ela_lum_native = ela_native.max(axis=-1)

    rgb_lb, meta = letterbox_512(rgb_native, size=size)
    ela_lb, _ = letterbox_512(ela_native, size=size)
    noise_lb, _ = letterbox_512(noise_var_native, size=size)
    srm_lb, _ = letterbox_512(srm_native, size=size)
    dct_lb, _ = letterbox_512(dct_native, size=size)
    ela_lum_lb, _ = letterbox_512(ela_lum_native, size=size)

    rgb_512 = np.transpose(rgb_lb, (2, 0, 1)).astype(np.float32)
    ela_noise_512 = np.concatenate(
        [np.transpose(ela_lb, (2, 0, 1)), noise_lb[None, :, :]],
        axis=0,
    ).astype(np.float32)
    forensic_512 = np.concatenate(
        [np.transpose(srm_lb, (2, 0, 1)), dct_lb[None, :, :], ela_lum_lb[None, :, :]],
        axis=0,
    ).astype(np.float32)

    return {
        "rgb_native": rgb_native,
        "gray_native": gray_native,
        "ela": ela_native,
        "ela_lum": ela_lum_native,
        "srm": srm_native,
        "noise_var": noise_var_native,
        "dct_map": dct_native,
        "rgb_512": rgb_512,
        "ela_noise_512": ela_noise_512,
        "forensic_512": forensic_512,
        "letterbox_meta": meta,
    }
