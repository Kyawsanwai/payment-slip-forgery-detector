"""End-to-end unit tests for synthetic tampering, compression, features, OCR, metrics, and API."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from app.api import handle_analyze_json, handle_demo_sample
from src.data.compression import recompress_jpeg, recompress_pair, simulate_platform
from src.data.datasets import ReceiptTamperDataset
from src.data.synthetic import ATTACK_TYPES, generate_dataset, generate_receipt_sample
from src.eval.metrics import compute_image_metrics, compute_pixel_metrics
from src.features.extractors import extract_all_features, unletterbox_mask
from src.ocr.consistency import OCRLayoutAnalyzer
from src.pipeline import ReceiptForensicPipeline


class TestPaymentSlipForensics(unittest.TestCase):
    def test_synthetic_authentic_and_all_four_attacks(self) -> None:
        auth_img, auth_mask, auth_meta = generate_receipt_sample(seed=10, tampered=False)
        self.assertEqual(auth_img.mode, "RGB")
        self.assertEqual(auth_mask.size, auth_img.size)
        self.assertEqual(int(np.asarray(auth_mask).max()), 0)
        self.assertFalse(auth_meta["tampered"])

        for idx, attack in enumerate(ATTACK_TYPES):
            img, mask, meta = generate_receipt_sample(seed=20 + idx, tampered=True, attack_type=attack)
            self.assertEqual(img.size, mask.size)
            self.assertGreater(int((np.asarray(mask) > 127).sum()), 100, f"Empty mask for {attack}")
            self.assertEqual(meta["attack_type"], attack)
            self.assertTrue(meta["tampered"])

    def test_compression_and_platform_presets(self) -> None:
        img, mask, _ = generate_receipt_sample(seed=7, tampered=True, attack_type="splicing")
        for q in (90, 75, 50):
            c_img = recompress_jpeg(img, quality=q)
            self.assertEqual(c_img.size, img.size)
        for plat in ("viber", "messenger", "telegram"):
            p_img = simulate_platform(img, plat)
            self.assertEqual(p_img.mode, "RGB")
            p_img2, p_mask2 = recompress_pair(img, mask, platform=plat)
            self.assertEqual(p_img2.size, p_mask2.size)

    def test_native_feature_extraction_and_letterbox_roundtrip(self) -> None:
        img, _, _ = generate_receipt_sample(seed=3, tampered=False)
        feats = extract_all_features(img, size=512)
        h, w = img.height, img.width
        self.assertEqual(feats["ela"].shape, (h, w, 3))
        self.assertEqual(feats["srm"].shape, (h, w, 3))
        self.assertEqual(feats["dct_map"].shape, (h, w))
        self.assertEqual(feats["rgb_512"].shape, (3, 512, 512))
        self.assertEqual(feats["ela_noise_512"].shape, (4, 512, 512))
        self.assertEqual(feats["forensic_512"].shape, (5, 512, 512))

        dummy_512 = np.ones((512, 512), dtype=np.float32)
        restored = unletterbox_mask(dummy_512, feats["letterbox_meta"])
        self.assertEqual(restored.shape, (h, w))

    def test_ocr_flags_text_replacement_drift_over_authentic(self) -> None:
        ocr = OCRLayoutAnalyzer(backend="morphology")
        auth_img, _, _ = generate_receipt_sample(seed=15, tampered=False)
        forged_img, _, _ = generate_receipt_sample(seed=15, tampered=True, attack_type="text_replacement")
        res_auth = ocr.analyze(auth_img)
        res_forged = ocr.analyze(forged_img)
        self.assertLess(res_auth["ocr_score"], 0.30, f"Unexpected false OCR flag: {res_auth}")
        self.assertGreater(res_forged["ocr_score"], res_auth["ocr_score"])

    def test_pipeline_separates_authentic_and_tampered_and_api_handlers(self) -> None:
        pipe = ReceiptForensicPipeline()
        auth_scores = []
        forged_scores = []
        for i in range(6):
            a_img, _, _ = generate_receipt_sample(seed=100 + i, tampered=False)
            f_img, _, _ = generate_receipt_sample(seed=100 + i, tampered=True, attack_type=ATTACK_TYPES[i % 4])
            auth_scores.append(pipe.analyze(a_img)["tamper_score"])
            forged_scores.append(pipe.analyze(f_img)["tamper_score"])

        self.assertGreater(
            float(np.mean(forged_scores)),
            float(np.mean(auth_scores)) + 0.10,
            f"Weak separation: auth={auth_scores}, forged={forged_scores}",
        )

        # Verify API handlers end-to-end
        demo_out = handle_demo_sample({"tampered": True, "attack": "splicing", "stress": "viber", "seed": 42})
        self.assertIn(demo_out["verdict"], ("AUTHENTIC", "SUSPICIOUS", "FORGED"))
        self.assertTrue(len(demo_out["heatmap_overlay_b64"]) > 100)

        sample_img, _, _ = generate_receipt_sample(seed=12, tampered=False)
        buf = io.BytesIO()
        sample_img.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        api_out = handle_analyze_json({"image_b64": b64, "stress": "q75"})
        self.assertEqual(api_out["stress_applied"], "q75")
        self.assertEqual(api_out["image_size"], [sample_img.width, sample_img.height])

    def test_dataset_generation_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generate_dataset(tmp, count=4, seed=9)
            ds = ReceiptTamperDataset(tmp, size=512)
            self.assertEqual(len(ds), 4)
            sample = ds[1]
            self.assertEqual(sample["forensic"].shape, (5, 512, 512))
            self.assertEqual(sample["mask"].shape, (1, 512, 512))

        img_m = compute_image_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)
        self.assertEqual(img_m["roc_auc"], 1.0)
        self.assertEqual(img_m["accuracy"], 1.0)
        self.assertEqual(img_m["fpr"], 0.0)

        gt = np.zeros((16, 16), dtype=np.float32)
        gt[4:10, 4:10] = 1.0
        pix_m = compute_pixel_metrics([gt], [gt], threshold=0.5)
        self.assertEqual(pix_m["iou"], 1.0)
        self.assertEqual(pix_m["f1"], 1.0)

    def test_cli_help_entrypoints(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for rel in ("scripts/generate_dataset.py", "scripts/run_benchmark.py", "scripts/train.py", "app/api.py"):
            proc = subprocess.run(
                [sys.executable, str(root / rel), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{rel} --help failed: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
