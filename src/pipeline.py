"""Unified end-to-end payment slip forgery detection & localization pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from .features.extractors import extract_all_features, unletterbox_mask
from .fusion.scorer import fuse_predictions, render_red_overlay
from .models.forensic_nets import TORCH_AVAILABLE, build_model
from .models.heuristic import HeuristicForensicScorer
from .ocr.consistency import OCRLayoutAnalyzer


def _is_mobile_ewallet_screenshot(rgb: Image.Image) -> bool:
    """Detect tall portrait mobile e-wallet screenshots with a colored header bar."""
    w, h = rgb.size
    if h / max(1.0, float(w)) < 1.85:
        return False
    arr = np.asarray(rgb, dtype=np.float32)
    top = arr[: max(8, int(0.04 * h)), int(0.15 * w) : int(0.85 * w), :]
    if top.size == 0:
        return False
    sat = float(np.mean(top.max(axis=2) - top.min(axis=2)))
    return sat >= 45.0


class ReceiptForensicPipeline:
    """Runs native-res forensic extraction, visual segmentation, OCR drift check, and fusion."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        arch: str = "auto",
        ocr_backend: str = "auto",
        device: str = "cpu",
    ) -> None:
        self.arch = "proposed_dual_stream" if arch == "auto" else arch
        self.device = device
        self.ocr = OCRLayoutAnalyzer(backend=ocr_backend)
        self.heuristic = HeuristicForensicScorer()
        self.torch_model = None
        self.model_backend = "heuristic_ela_srm_dct"

        if checkpoint_path is not None and Path(checkpoint_path).exists() and TORCH_AVAILABLE:
            import torch

            state = torch.load(checkpoint_path, map_location=device, weights_only=True)
            resolved_arch = (
                state["arch"]
                if (arch == "auto" and isinstance(state, dict) and "arch" in state)
                else self.arch
            )
            self.arch = resolved_arch
            model = build_model(resolved_arch)
            model.load_state_dict(state["model_state"] if isinstance(state, dict) and "model_state" in state else state)
            model.to(device).eval()
            self.torch_model = model
            self.model_backend = f"pytorch:{resolved_arch}"

    def _predict_visual(self, features: dict, mask_app_footer: bool = False) -> tuple[np.ndarray, float]:
        if self.torch_model is None:
            return self.heuristic.predict(features)

        import torch

        with torch.no_grad():
            if self.arch.startswith("baseline1"):
                x = torch.from_numpy(features["ela_noise_512"]).unsqueeze(0).to(self.device)
                pix_logits, img_logit = self.torch_model(x)
            elif self.arch == "baseline2_unet":
                x = torch.from_numpy(features["rgb_512"]).unsqueeze(0).to(self.device)
                pix_logits, img_logit = self.torch_model(x)
            else:
                rgb = torch.from_numpy(features["rgb_512"]).unsqueeze(0).to(self.device)
                forensic = torch.from_numpy(features["forensic_512"]).unsqueeze(0).to(self.device)
                pix_logits, img_logit = self.torch_model(rgb, forensic)

            prob_512 = torch.sigmoid(pix_logits)[0, 0].cpu().numpy()
            img_prob = float(torch.sigmoid(img_logit)[0, 0].cpu().item())

        heatmap_native = np.clip(unletterbox_mask(prob_512, features["letterbox_meta"]), 0.0, 1.0)
        if mask_app_footer:
            # Exclude phone status bar (top 10%) and app footer chrome (Save E-receipt / QR badge)
            h = heatmap_native.shape[0]
            y0, y1 = int(0.10 * h), int(0.66 * h)
            heatmap_native[:y0, :] = 0.0
            heatmap_native[y1:, :] = 0.0
            vals = heatmap_native[y0:y1, :].ravel()
            if vals.size == 0:
                vals = heatmap_native.ravel()
        else:
            vals = heatmap_native.ravel()
        k_frac = 0.02 if mask_app_footer else 0.01
        k = max(25, int(k_frac * vals.size))
        mask_score = float(np.mean(np.partition(vals, -k)[-k:]))
        visual_score = float(np.clip(0.90 * mask_score + 0.10 * img_prob, 0.0, 1.0))
        return heatmap_native, visual_score

    def analyze(self, img: Image.Image) -> dict:
        """Analyze a PIL receipt image and return scores, verdict, flags, and visual overlays."""
        rgb = img.convert("RGB")
        # Match ReceiptTamperDataset's max_native_side=1024 cap for neural models (keep OCR at full native res)
        visual_img = rgb
        if self.torch_model is not None and max(rgb.size) > 1024:
            w, h = rgb.size
            scale = 1024.0 / float(max(w, h))
            visual_img = rgb.resize((max(8, int(round(w * scale))), max(8, int(round(h * scale)))), resample=Image.Resampling.BILINEAR)

        features = extract_all_features(visual_img, size=512)
        heatmap_vis, visual_score = self._predict_visual(
            features,
            mask_app_footer=_is_mobile_ewallet_screenshot(rgb),
        )
        if visual_img.size != rgb.size:
            heatmap_native = np.asarray(
                Image.fromarray(heatmap_vis, mode="F").resize(rgb.size, resample=Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            ela_uint8 = np.clip(features["ela"] * 255.0, 0, 255).astype(np.uint8)
            ela_img = Image.fromarray(ela_uint8, mode="RGB").resize(rgb.size, resample=Image.Resampling.BILINEAR)
        else:
            heatmap_native = heatmap_vis
            ela_uint8 = np.clip(features["ela"] * 255.0, 0, 255).astype(np.uint8)
            ela_img = Image.fromarray(ela_uint8, mode="RGB")

        ocr_out = self.ocr.analyze(rgb)
        fused = fuse_predictions(heatmap_native, visual_score, ocr_out)
        overlay = render_red_overlay(rgb, heatmap_native, fused["suspicious_fields"])

        return {
            **fused,
            "model_backend": self.model_backend,
            "ocr_backend": ocr_out["backend"],
            "heatmap": heatmap_native,
            "overlay_image": overlay,
            "ela_image": ela_img,
            "image_size": [rgb.width, rgb.height],
        }
