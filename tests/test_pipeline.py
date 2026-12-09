"""End-to-end unit tests for synthetic tampering, compression, features, OCR, metrics, and API."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from app.api import FASTAPI_AVAILABLE, _resolve_static_asset, app, handle_analyze_json, handle_demo_sample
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

        # Verify EasyOCR word-row scorer ignores status bar, currency units, and +/-2px jitter
        empty_morph = {"ocr_score": 0.0, "suspicious_fields": [], "backend": "easyocr"}
        clean_boxes = [
            {"x1": 24, "y1": 14, "x2": 70, "y2": 32, "text": "08:42"},
            {"x1": 430, "y1": 12, "x2": 510, "y2": 36, "text": "4G 84%"},
            {"x1": 150, "y1": 240, "x2": 340, "y2": 286, "text": "-45,000.00"},
            {"x1": 345, "y1": 264, "x2": 390, "y2": 284, "text": "(Ks)"},
            {"x1": 260, "y1": 344, "x2": 360, "y2": 364, "text": "07/12/2026"},
            {"x1": 368, "y1": 345, "x2": 450, "y2": 366, "text": "18:02:47"},
        ]
        self.assertEqual(ocr._score_word_rows(clean_boxes, empty_morph, img_height=1080)["ocr_score"], 0.0)
        drifted_boxes = [
            {"x1": 260, "y1": 344, "x2": 360, "y2": 364, "text": "07/12/2026"},
            {"x1": 368, "y1": 336, "x2": 450, "y2": 356, "text": "18:02:47"},
        ]
        self.assertGreater(ocr._score_word_rows(drifted_boxes, empty_morph, img_height=1080)["ocr_score"], 0.3)

        # Verify multi-resolution realistic-flat KBZPay slips ("Quick Pay", "-45,000.00 (Ks)") have 0 false flags
        for seed in (104, 110, 112, 608, 618, 918, 922, 926):
            flat_auth, _, _ = generate_receipt_sample(seed=seed, tampered=False, realistic_flat=True)
            self.assertLess(ocr.analyze(flat_auth)["ocr_score"], 0.30)

        # Verify erased leading hero digit creates detectable sign-to-digit gap
        from PIL import ImageDraw

        erased_img, _, erased_meta = generate_receipt_sample(seed=502, tampered=False, realistic_flat=True)
        ax0, ay0, ax1, ay1 = erased_meta["fields"]["amount"]["bbox"]
        amt_str = erased_meta["fields"]["amount"]["text"]
        # Mask first digit after leading '-' using exact minus prefix width
        lead_w = int(round((ax1 - ax0) * (1.75 / max(5, len(amt_str)))))
        erase_x0 = ax0 + max(6, int(round((ax1 - ax0) * (0.65 / max(5, len(amt_str))))))
        ImageDraw.Draw(erased_img).rectangle([erase_x0, ay0 - 2, ax0 + lead_w, ay1 + 2], fill=(255, 255, 255))
        self.assertGreaterEqual(ocr.analyze(erased_img)["ocr_score"], 0.70)

        # Verify semantic cross-field amount equality and malformed formatting rules
        match_boxes = [
            {"x1": 195, "y1": 278, "x2": 327, "y2": 310, "text": "-12,000.00"},
            {"x1": 337, "y1": 296, "x2": 361, "y2": 310, "text": "(Ks)"},
            {"x1": 300, "y1": 595, "x2": 420, "y2": 615, "text": "-12,000.00 Ks"},
        ]
        self.assertEqual(ocr._score_word_rows(match_boxes, empty_morph, img_height=1024)["ocr_score"], 0.0)
        mismatch_boxes = [
            {"x1": 195, "y1": 278, "x2": 327, "y2": 310, "text": "-20,000.00"},
            {"x1": 300, "y1": 595, "x2": 420, "y2": 615, "text": "-12,000.00 Ks"},
        ]
        self.assertGreaterEqual(ocr._score_word_rows(mismatch_boxes, empty_morph, img_height=1024)["ocr_score"], 0.90)
        malformed_boxes = [
            {"x1": 164, "y1": 278, "x2": 295, "y2": 310, "text": "- 2,000"},
            {"x1": 308, "y1": 278, "x2": 327, "y2": 309, "text": "0"},
            {"x1": 300, "y1": 595, "x2": 420, "y2": 615, "text": "-12,000.00 Ks"},
        ]
        self.assertGreaterEqual(ocr._score_word_rows(malformed_boxes, empty_morph, img_height=1024)["ocr_score"], 0.90)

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
        for rel in (
            "scripts/generate_dataset.py",
            "scripts/generate_thesis_figures.py",
            "scripts/prepare_finditagain.py",
            "scripts/run_benchmark.py",
            "scripts/train.py",
            "app/api.py",
        ):
            proc = subprocess.run(
                [sys.executable, str(root / rel), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{rel} --help failed: {proc.stderr}")

    def test_realistic_flat_kbz_and_finditagain_converter(self) -> None:
        from PIL import Image
        from scripts.prepare_finditagain import convert_finditagain, rasterize_via_forgery_mask

        img, mask, meta = generate_receipt_sample(seed=5, tampered=True, attack_type="splicing", realistic_flat=True)
        self.assertTrue(meta["realistic_flat"])
        self.assertEqual(img.size, mask.size)
        self.assertGreater(int((np.asarray(mask) > 127).sum()), 100)

        gen_img, gen_mask, gen_meta = generate_receipt_sample(
            seed=5, tampered=False, template="generic", realistic_flat=True
        )
        self.assertEqual(gen_img.size, gen_mask.size)
        self.assertEqual(int(np.asarray(gen_mask).max()), 0)
        self.assertEqual(gen_meta["template"], "generic")

        from src.pipeline import _is_mobile_ewallet_screenshot

        kbz_auth, _, _ = generate_receipt_sample(seed=5, tampered=False, template="kbz_style", realistic_flat=True)
        self.assertTrue(_is_mobile_ewallet_screenshot(kbz_auth))
        self.assertFalse(_is_mobile_ewallet_screenshot(gen_img))
        self.assertFalse(_is_mobile_ewallet_screenshot(Image.new("RGB", (600, 1200), (245, 245, 245))))

        # Verify FindItAgain VIA rect + polygon rasterization & unmodified donor exclusion
        via_json = (
            '{"regions": ['
            '{"shape_attributes": {"name": "rect", "x": 10, "y": 10, "width": 20, "height": 15}, '
            '"region_attributes": {"Modified area": "yes"}},'
            '{"shape_attributes": {"name": "rect", "x": 50, "y": 50, "width": 20, "height": 15}, '
            '"region_attributes": {"Original area": "yes"}}'
            "]}"
        )
        m = np.asarray(rasterize_via_forgery_mask((100, 100), via_json))
        self.assertEqual(int(m[15, 15]), 255)
        self.assertEqual(int(m[55, 55]), 0)

        # Verify real FindItAgain Python-dict syntax with True/False booleans
        py_dict_via = (
            "{'filename': 'X00016469622.png', 'regions': ["
            "{'shape_attributes': {'name': 'rect', 'x': 20, 'y': 20, 'width': 15, 'height': 15}, "
            "'region_attributes': {'Modified area': {'CPI': True}}}]}"
        )
        m2 = np.asarray(rasterize_via_forgery_mask((100, 100), py_dict_via))
        self.assertEqual(int(m2[25, 25]), 255)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src = tmp_p / "raw"
            (src / "train").mkdir(parents=True)
            Image.new("RGB", (100, 100), (255, 255, 255)).save(src / "train" / "r1.png")
            Image.new("RGB", (100, 100), (255, 255, 255)).save(src / "train" / "r2.png")
            (src / "train.txt").write_text(
                "image,digital annotation,handwritten annotation,forged,forgery annotations\n"
                "r1.png,0,0,0,0\n"
                f'r2.png,1,0,1,"{via_json.replace(chr(34), chr(34) * 2)}"\n',
                encoding="utf-8",
            )
            out_dir = tmp_p / "converted"
            convert_finditagain(src, out_dir, splits=("train",))
            ds = ReceiptTamperDataset(out_dir, size=512)
            self.assertEqual(len(ds), 2)
            self.assertEqual(int(ds[0]["label"]), 0)
            self.assertEqual(int(ds[1]["label"]), 1)
            self.assertGreater(float(ds[1]["mask"].max()), 0.5)

            from scripts.run_benchmark import run_benchmark

            md = run_benchmark(samples=2, data_dir=str(out_dir), split="train", device="cpu", ocr_backend="morphology")
            self.assertIn("data=`converted:train`, n=2", md)

    def test_web_demo_assets_report_exports_and_docker_config(self) -> None:
        root = Path(__file__).resolve().parents[1]
        html = (root / "app" / "static" / "index.html").read_text(encoding="utf-8")
        for token in ("exportJsonBtn", "printReportBtn", "@media print", "buildPlainEnglishSummary"):
            self.assertIn(token, html)

        referenced = set(re.findall(r"/assets/([A-Za-z0-9_./-]+)", html))
        self.assertGreaterEqual(len(referenced), 2)
        for rel in referenced:
            resolved = _resolve_static_asset(rel)
            self.assertIsNotNone(resolved, f"Missing static asset: {rel}")

        # Verify directory traversal is blocked
        self.assertIsNone(_resolve_static_asset("../api.py"))
        self.assertIsNone(_resolve_static_asset("%2e%2e/api.py"))
        self.assertIsNone(_resolve_static_asset("does_not_exist.png"))

        dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("EXPOSE 7860", dockerfile)
        self.assertIn("uvicorn app.api:app", dockerfile)
        self.assertTrue((root / ".dockerignore").is_file())

        if FASTAPI_AVAILABLE and app is not None:
            from fastapi import HTTPException
            from app.api import health, index, serve_asset

            self.assertIn("Payment Slip Forgery Detector", index())
            self.assertEqual(health()["status"], "ok")
            first_asset = sorted(referenced)[0]
            resp_file = serve_asset(first_asset)
            self.assertEqual(Path(resp_file.path).name, Path(first_asset).name)
            with self.assertRaises(HTTPException) as ctx:
                serve_asset("..%2Fapi.py")
            self.assertEqual(ctx.exception.status_code, 404)

            TestClient = None
            try:
                from fastapi.testclient import TestClient
            except (ImportError, RuntimeError):
                TestClient = None
            if TestClient is not None:
                client = TestClient(app)
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get(f"/assets/{first_asset}").status_code, 200)
                self.assertEqual(client.get("/assets/..%2Fapi.py").status_code, 404)


if __name__ == "__main__":
    unittest.main()
