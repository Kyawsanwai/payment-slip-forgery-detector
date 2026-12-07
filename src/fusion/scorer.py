"""Decision fusion and forensic red-overlay heatmap rendering."""

from __future__ import annotations

import base64
import io
import numpy as np
from PIL import Image, ImageDraw


def fuse_predictions(
    heatmap_native: np.ndarray,
    visual_score: float,
    ocr_out: dict,
    visual_weight: float = 0.65,
    ocr_weight: float = 0.35,
) -> dict:
    """Combine visual forensic heatmap and OCR layout flags into a unified verdict."""
    h, w = heatmap_native.shape
    ocr_score = float(ocr_out.get("ocr_score", 0.0))
    enriched_fields: list[dict] = []
    overlap_boost = 0.0

    for item in ocr_out.get("suspicious_fields", []):
        x1, y1, x2, y2 = item["bbox"]
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        patch = heatmap_native[y1c:y2c, x1c:x2c]
        vis_local = float(np.percentile(patch, 90)) if patch.size > 0 else 0.0
        if vis_local > 0.35:
            overlap_boost = max(overlap_boost, 0.15 * vis_local)
        enriched = dict(item)
        enriched["visual_overlap"] = round(vis_local, 3)
        enriched_fields.append(enriched)

    # Also add a visual-only hotspot box if visual forensics strongly fires where OCR had no flag
    peak_val = float(heatmap_native.max()) if heatmap_native.size > 0 else 0.0
    if visual_score >= 0.48 and peak_val >= 0.45 and not enriched_fields:
        ys, xs = np.where(heatmap_native >= max(0.38, 0.65 * peak_val))
        if ys.size > 0:
            enriched_fields.append(
                {
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    "field": "Visual Forensic Hotspot",
                    "reason": f"localized ELA/SRM/DCT anomaly (peak={peak_val:.2f})",
                    "severity": round(float(visual_score), 3),
                    "visual_overlap": round(peak_val, 3),
                }
            )

    # Strong single-branch evidence (either clear visual tampering or severe OCR drift) should elevate score
    weighted = visual_weight * visual_score + ocr_weight * ocr_score + overlap_boost
    dominant = 0.82 * max(visual_score, ocr_score)
    tamper_score = float(np.clip(max(weighted, dominant), 0.0, 1.0))

    if tamper_score >= 0.62:
        verdict = "FORGED"
    elif tamper_score >= 0.40:
        verdict = "SUSPICIOUS"
    else:
        verdict = "AUTHENTIC"

    return {
        "verdict": verdict,
        "tamper_score": round(tamper_score, 4),
        "visual_score": round(float(visual_score), 4),
        "ocr_score": round(ocr_score, 4),
        "suspicious_fields": enriched_fields,
    }


def render_red_overlay(
    img: Image.Image,
    heatmap_native: np.ndarray,
    suspicious_fields: list[dict] | None = None,
    threshold: float = 0.25,
    max_alpha: float = 0.62,
) -> Image.Image:
    """Blend a forensic red/amber probability heatmap and suspicious field boxes onto the slip."""
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    heat = np.clip(heatmap_native.astype(np.float32), 0.0, 1.0)
    if heat.shape != base.shape[:2]:
        heat = np.asarray(
            Image.fromarray(heat, mode="F").resize((base.shape[1], base.shape[0]), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

    mask = np.clip((heat - threshold) / max(1e-5, 1.0 - threshold), 0.0, 1.0)
    alpha = (mask * max_alpha)[:, :, None]

    # Red-to-amber forensic tint
    overlay_color = np.zeros_like(base)
    overlay_color[:, :, 0] = 245.0
    overlay_color[:, :, 1] = (1.0 - mask) * 95.0
    overlay_color[:, :, 2] = 20.0

    blended = np.clip(base * (1.0 - alpha) + overlay_color * alpha, 0.0, 255.0).astype(np.uint8)
    out = Image.fromarray(blended, mode="RGB")

    if suspicious_fields:
        draw = ImageDraw.Draw(out)
        for item in suspicious_fields:
            x1, y1, x2, y2 = item["bbox"]
            draw.rectangle([x1, y1, x2, y2], outline=(220, 38, 38), width=3)
    return out


def image_to_base64_png(img: Image.Image) -> str:
    """Encode a PIL image to a base64 PNG string (without data URI prefix)."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
