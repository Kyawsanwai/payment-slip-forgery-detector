"""Zero-training multi-domain forensic heatmap scorer (ELA + SRM + substrate consistency).

Used automatically when no trained PyTorch checkpoint is present so the local demo
and benchmark run out of the box.
# shortcut: heuristic multi-domain scorer calibrated for receipt cards; upgrade by
# training Proposed_DualStreamUNet on DocTamper + FindItAgain + synthetic slips.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter


class HeuristicForensicScorer:
    """Zero-ink-bleed background substrate + SRM/ELA/chroma anomaly detector."""

    def predict(self, features: dict) -> tuple[np.ndarray, float]:
        rgb = features["rgb_native"]
        gray = features["gray_native"]
        ela_lum = features["ela_lum"]
        srm = features["srm"]
        h, w = gray.shape

        # Card body interior (below top header banner & status pill, above footer watermark)
        interior = np.zeros((h, w), dtype=np.float32)
        y0, y1 = int(h * 0.21), int(h * 0.86)
        x0, x1 = int(w * 0.09), int(w * 0.91)
        interior[y0:y1, x0:x1] = 1.0

        # Mask dark text strokes, divider lines, and dense graphic blocks (QR codes / logos / buttons)
        local_bg = uniform_filter(gray, size=31, mode="reflect")
        dense_graphic = uniform_filter((gray < 0.80).astype(np.float32), size=45, mode="reflect") > 0.16
        ink_or_line = ((local_bg - gray) > 0.032) | (gray < 0.86) | dense_graphic
        bg = (1.0 - maximum_filter(ink_or_line.astype(np.float32), size=17)) * interior

        # 1. Micro-texture wipeout (detects flat paint-over & Gaussian/AI inpainting even at Q50)
        bg_med = float(np.median(gray[bg > 0.5])) if np.any(bg > 0.5) else 0.97
        bg_gray = np.where(bg > 0.5, gray, bg_med)
        res = np.abs(bg_gray - gaussian_filter(bg_gray, sigma=2.5)) * bg
        w_bg = uniform_filter(bg, size=27, mode="reflect")
        valid = (w_bg > 0.20) & (interior > 0.5)
        local_tex = (uniform_filter(res, size=27, mode="reflect") / np.maximum(0.12, w_bg)) * valid
        card_tex = float(np.median(local_tex[valid])) if np.any(valid) else 0.0
        tex_drop = (
            np.clip((card_tex - local_tex) / max(0.0035, 0.45 * card_tex) - 0.45, 0.0, 1.0)
            * (card_tex > 0.004)
            * valid
        )

        # 2. Local background chroma/luminance shift (survives aggressive JPEG Q50 re-compression)
        w95 = uniform_filter(bg, size=95, mode="reflect")
        vc = (w_bg > 0.18) & (w95 > 0.25) & (interior > 0.5)
        sq_diff = np.zeros((h, w), dtype=np.float32)
        for c in range(3):
            m27 = uniform_filter(rgb[:, :, c] * bg, size=27, mode="reflect") / np.maximum(0.12, w_bg)
            m95 = uniform_filter(rgb[:, :, c] * bg, size=95, mode="reflect") / np.maximum(0.12, w95)
            sq_diff += (m27 - m95) ** 2
        chroma_anom = np.clip((np.sqrt(sq_diff) * vc - 0.011) / 0.022, 0.0, 1.0)

        # 3. SRM high-pass patch-seam & luminance ELA excess on background pixels
        ela_rgb = features["ela"]
        ela_y = 0.299 * ela_rgb[:, :, 0] + 0.587 * ela_rgb[:, :, 1] + 0.114 * ela_rgb[:, :, 2]
        hp = (0.65 * np.mean(np.abs(srm), axis=-1) + 0.35 * ela_y) * bg
        w19 = uniform_filter(bg, size=19, mode="reflect")
        valid_hp = valid & (w19 > 0.25)
        hp_loc = (uniform_filter(hp, size=19, mode="reflect") / np.maximum(0.15, w19)) * valid_hp
        hp_med = float(np.median(hp_loc[valid_hp])) if np.any(valid_hp) else 0.0
        seam_anom = np.clip((hp_loc - hp_med - 0.014) / max(0.025, 1.6 * hp_med + 0.015), 0.0, 1.0) * valid_hp

        # Combine and bridge across interior digit strokes for crisp pixel-level localization
        raw = np.maximum.reduce([0.90 * tex_drop, 0.95 * chroma_anom, 0.85 * seam_anom]) * interior
        bridged = maximum_filter(raw, size=17) * interior
        heatmap = np.clip(gaussian_filter(bridged, sigma=8.0) * 1.45, 0.0, 1.0).astype(np.float32)

        vals = heatmap[y0:y1, x0:x1].ravel()
        k = max(35, int(0.006 * vals.size))
        top_k_mean = float(np.mean(np.partition(vals, -k)[-k:]))
        visual_score = float(np.clip(top_k_mean * 1.25, 0.0, 1.0))
        return heatmap, visual_score
