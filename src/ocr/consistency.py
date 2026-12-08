"""Native-resolution OCR layout consistency branch.

Flags digit baseline drift, font-height anomalies, and irregular horizontal spacing in
numerical receipt fields (amount, timestamp, transaction ID). Uses EasyOCR or PaddleOCR
when installed, with a native connected-component glyph analyzer fallback.
"""

from __future__ import annotations

import re
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label, uniform_filter

_NUMERIC_RE = re.compile(r"[\d,.:/\-]{3,}")
_TOKEN_RE = re.compile(r"[\d\-]")
_AMOUNT_STR_RE = re.compile(r"([+\-]?\s*\d[\d,\s]*(?:\.\d{1,2})?)")


class OCRLayoutAnalyzer:
    """Detects typographical & alignment anomalies at native receipt resolution."""

    def __init__(self, backend: str = "auto") -> None:
        self.requested_backend = backend
        self._reader = None
        self.backend = self._resolve_backend(backend)

    def _resolve_backend(self, requested: str) -> str:
        if requested in ("auto", "easyocr"):
            try:
                import easyocr  # noqa: F401

                return "easyocr"
            except ImportError:
                if requested == "easyocr":
                    raise
        if requested == "paddleocr":
            try:
                import paddleocr  # noqa: F401

                return "paddleocr"
            except ImportError:
                raise
        return "morphology"

    def _get_easyocr_reader(self):
        if self._reader is None:
            import easyocr

            use_gpu = False
            try:
                import torch

                use_gpu = bool(torch.cuda.is_available())
            except ImportError:
                pass
            self._reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
        return self._reader

    def analyze(self, img: Image.Image) -> dict:
        """Analyze native-resolution image and return ocr_score and suspicious_fields."""
        rgb = img.convert("RGB")
        if self.backend == "easyocr":
            return self._analyze_easyocr(rgb)
        if self.backend == "paddleocr":
            return self._analyze_paddleocr(rgb)
        return self._analyze_glyph_morphology(rgb)

    def _analyze_easyocr(self, img: Image.Image) -> dict:
        reader = self._get_easyocr_reader()
        detections = reader.readtext(np.asarray(img), detail=1)
        boxes = []
        for quad, text, conf in detections:
            if conf < 0.25 or not _TOKEN_RE.search(text):
                continue
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            boxes.append(
                {
                    "x1": int(min(xs)),
                    "y1": int(min(ys)),
                    "x2": int(max(xs)),
                    "y2": int(max(ys)),
                    "text": text.strip(),
                }
            )
        # Complement word-level EasyOCR boxes with intra-word glyph inspection
        morph = self._analyze_glyph_morphology(img)
        return self._score_word_rows(boxes, morph, img_height=img.height)

    def _analyze_paddleocr(self, img: Image.Image) -> dict:
        from paddleocr import PaddleOCR

        if self._reader is None:
            self._reader = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
        res = self._reader.ocr(np.asarray(img), cls=False)
        boxes = []
        for line in (res or []):
            for quad, (text, conf) in (line or []):
                if conf < 0.25 or not _TOKEN_RE.search(text):
                    continue
                xs = [p[0] for p in quad]
                ys = [p[1] for p in quad]
                boxes.append(
                    {
                        "x1": int(min(xs)),
                        "y1": int(min(ys)),
                        "x2": int(max(xs)),
                        "y2": int(max(ys)),
                        "text": text.strip(),
                    }
                )
        morph = self._analyze_glyph_morphology(img)
        return self._score_word_rows(boxes, morph, img_height=img.height)

    def _score_word_rows(
        self,
        word_boxes: list[dict],
        morph_result: dict,
        img_height: int | None = None,
    ) -> dict:
        flagged = list(morph_result["suspicious_fields"])
        # Filter to receipt-body boxes with >=2 digits (excludes status bar & currency units like "(Ks)")
        filtered = []
        for b in word_boxes:
            if sum(ch.isdigit() for ch in b.get("text", "")) < 2:
                continue
            if img_height and (b["y1"] < int(0.12 * img_height) or b["y2"] > int(0.88 * img_height)):
                continue
            filtered.append(b)

        rows: list[list[dict]] = []
        for b in sorted(filtered, key=lambda d: (d["y1"] + d["y2"]) * 0.5):
            cy = 0.5 * (b["y1"] + b["y2"])
            h = max(1, b["y2"] - b["y1"])
            placed = False
            for r in rows:
                rcy = float(np.mean([0.5 * (x["y1"] + x["y2"]) for x in r]))
                rh = float(np.mean([max(1, x["y2"] - x["y1"]) for x in r]))
                if abs(cy - rcy) <= 0.7 * max(h, rh):
                    r.append(b)
                    placed = True
                    break
            if not placed:
                rows.append([b])

        for r in rows:
            if len(r) < 2:
                continue
            r.sort(key=lambda d: d["x1"])
            row_med_h = float(np.median([max(1, b["y2"] - b["y1"]) for b in r]))
            # Split into adjacent word groups so left-column and right-column boxes aren't compared
            segments: list[list[dict]] = [[r[0]]]
            for b in r[1:]:
                if (b["x1"] - segments[-1][-1]["x2"]) > max(32.0, 2.2 * row_med_h):
                    segments.append([b])
                else:
                    segments[-1].append(b)

            for seg in segments:
                if len(seg) < 2:
                    continue
                hs = np.array([b["y2"] - b["y1"] for b in seg], dtype=np.float32)
                y2s = np.array([b["y2"] for b in seg], dtype=np.float32)
                med_h = float(np.median(hs)) + 1e-5
                drift_px = float(np.max(y2s) - np.min(y2s))
                drift = drift_px / med_h
                h_diff = float(np.max(np.abs(hs - med_h))) / med_h
                # Threshold above EasyOCR/CRAFT's natural +/-2-3px box jitter under JPEG compression
                if (drift_px >= 5.0 and drift > 0.24) or h_diff > 0.28:
                    bbox = [
                        min(b["x1"] for b in seg),
                        min(b["y1"] for b in seg),
                        max(b["x2"] for b in seg),
                        max(b["y2"] for b in seg),
                    ]
                    sev = float(np.clip(max((drift - 0.12) * 2.4, (h_diff - 0.16) * 2.0), 0.0, 1.0))
                    flagged.append(
                        {
                            "bbox": bbox,
                            "text": " ".join(b["text"] for b in seg),
                            "reason": f"OCR row drift={drift_px:.1f}px ({drift:.0%}), height_var={h_diff:.0%}",
                            "severity": round(sev, 3),
                        }
                    )

        flagged.extend(self._check_semantic_amounts(word_boxes, img_height=img_height))
        score = max([morph_result["ocr_score"]] + [f["severity"] for f in flagged]) if flagged else 0.0
        return {"ocr_score": round(float(np.clip(score, 0.0, 1.0)), 4), "suspicious_fields": flagged, "backend": self.backend}

    def _check_semantic_amounts(self, word_boxes: list[dict], img_height: int | None) -> list[dict]:
        """Verify Hero Amount formatting and cross-field equality with Detail Amount rows."""
        if not word_boxes:
            return []
        eff_h = float(img_height or max(b["y2"] for b in word_boxes))
        body = [
            b for b in word_boxes
            if 0.14 * eff_h <= 0.5 * (b["y1"] + b["y2"]) <= 0.85 * eff_h
        ]
        if not body:
            return []

        rows: list[list[dict]] = []
        for b in sorted(body, key=lambda d: 0.5 * (d["y1"] + d["y2"])):
            cy = 0.5 * (b["y1"] + b["y2"])
            h = max(1, b["y2"] - b["y1"])
            placed = False
            for r in rows:
                rcy = float(np.mean([0.5 * (x["y1"] + x["y2"]) for x in r]))
                rh = float(np.mean([max(1, x["y2"] - x["y1"]) for x in r]))
                if abs(cy - rcy) <= 0.65 * max(h, rh):
                    r.append(b)
                    placed = True
                    break
            if not placed:
                rows.append([b])

        findings: list[dict] = []
        hero_parsed: tuple[float, str, list[int]] | None = None
        detail_candidates: list[tuple[float, str, list[int]]] = []

        for r in rows:
            r.sort(key=lambda d: d["x1"])
            row_h = float(np.median([max(1, b["y2"] - b["y1"]) for b in r]))
            row_cy = float(np.median([0.5 * (b["y1"] + b["y2"]) for b in r]))
            is_hero = row_h >= 0.024 * eff_h and row_cy <= 0.44 * eff_h
            # On non-hero rows, only inspect the rightmost cluster (skipping left-column labels)
            if not is_hero:
                segs: list[list[dict]] = [[r[0]]]
                for b in r[1:]:
                    if (b["x1"] - segs[-1][-1]["x2"]) > max(32.0, 2.2 * row_h):
                        segs.append([b])
                    else:
                        segs[-1].append(b)
                toks = segs[-1]
            else:
                toks = r

            core_toks = [
                b for b in toks
                if b["text"].strip().lower() not in ("ks", "(ks)", "mmk", "thb", "usd")
            ]
            if not core_toks:
                continue
            raw_joined = " ".join(b["text"].strip() for b in core_toks)
            has_unit = len(core_toks) < len(toks) or bool(re.search(r"\b(ks|mmk|thb|usd)\b", raw_joined, re.I))
            cleaned = re.sub(r"\(?[kK][sS]\)?|MMK|THB|USD", "", raw_joined).strip()
            if any(ch in cleaned for ch in ("/", ":", "*")) or re.search(r"\d{10,}", re.sub(r"[\s+\-]", "", cleaned)):
                continue
            m = _AMOUNT_STR_RE.search(cleaned)
            if not m:
                continue
            amt_raw = m.group(1).strip()
            if not (is_hero or has_unit or "," in amt_raw or "." in amt_raw):
                continue
            bbox = [
                min(b["x1"] for b in core_toks),
                min(b["y1"] for b in core_toks),
                max(b["x2"] for b in core_toks),
                max(b["y2"] for b in core_toks),
            ]
            unsigned = re.sub(r"^[+\-]\s*", "", amt_raw)
            if is_hero and (
                re.search(r",\d{4,}", amt_raw)
                or re.search(r",\d{3}\s+\d", amt_raw)
                or re.search(r"\d\s+\d", unsigned)
            ):
                findings.append(
                    {
                        "bbox": bbox,
                        "field": "Amount",
                        "reason": f"malformed currency format '{amt_raw}'",
                        "severity": 0.92,
                    }
                )
            try:
                val = abs(float(re.sub(r"[,\s]", "", amt_raw)))
            except ValueError:
                continue
            if is_hero and hero_parsed is None:
                hero_parsed = (val, amt_raw, bbox)
            elif not is_hero:
                detail_candidates.append((val, amt_raw, bbox))

        if hero_parsed is not None and detail_candidates:
            h_val, h_raw, h_bbox = hero_parsed
            # Only flag mismatch if no detail row matches hero (avoids non-amount currency rows like fees)
            has_match = any(abs(h_val - d_val) <= 0.01 for d_val, _, _ in detail_candidates)
            if not has_match:
                d_val, d_raw, _ = detail_candidates[-1]
                findings.append(
                    {
                        "bbox": h_bbox,
                        "field": "Amount",
                        "reason": f"cross-field amount mismatch (hero={h_raw} vs detail={d_raw})",
                        "severity": 0.96,
                    }
                )
        return findings

    def _analyze_glyph_morphology(self, img: Image.Image) -> dict:
        """Connected-component glyph alignment & height analyzer at native resolution.
        # shortcut: morphology-based glyph check when EasyOCR/PaddleOCR is absent;
        # install easyocr in requirements.txt for full semantic text recognition.
        """
        arr = np.asarray(img, dtype=np.float32) / 255.0
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        h, w = gray.shape

        # Focus on the receipt card interior (skipping colored top header & footer buttons)
        y_min, y_max = int(h * 0.18), int(h * 0.88)
        x_min, x_max = int(w * 0.08), int(w * 0.94)
        crop = gray[y_min:y_max, x_min:x_max]
        scale = w / 540.0

        # Mask out dense graphic blocks (QR codes, barcodes, app badges) without clipping large hero digits
        win_bg = max(15, int(round(29 * scale)) | 1)
        win_qr = max(45, int(round(85 * scale)) | 1)
        local_bg = uniform_filter(crop, size=win_bg, mode="reflect")
        dense_graphic = uniform_filter((crop < 0.72).astype(np.float32), size=win_qr, mode="reflect") > 0.32
        ink = ((local_bg - crop) > 0.14) & (crop < 0.72) & (~dense_graphic)
        labeled, num = label(ink)
        if num == 0:
            return {"ocr_score": 0.0, "suspicious_fields": [], "backend": self.backend}

        min_gh, max_gh = max(6, int(round(8 * scale))), int(round(72 * scale))
        min_gw, max_gw = max(2, int(round(3 * scale))), int(round(58 * scale))
        min_area = max(20, int(round(30 * scale * scale)))

        glyphs: list[dict] = []
        sign_candidates: list[dict] = []
        min_sign_w = max(5, int(round(6 * scale)))
        max_sign_h = max(4, int(round(18 * scale)))
        for slc in find_objects(labeled):
            if slc is None:
                continue
            sy, sx = slc
            gh = sy.stop - sy.start
            gw = sx.stop - sx.start
            gx1, gy1 = sx.start + x_min, sy.start + y_min
            gx2, gy2 = sx.stop + x_min, sy.stop + y_min
            gcy = 0.5 * (gy1 + gy2)
            if 2 <= gh <= max_sign_h and gw >= min_sign_w and gw >= 1.4 * gh:
                sign_candidates.append(
                    {"x1": gx1, "y1": gy1, "x2": gx2, "y2": gy2, "h": gh, "w": gw, "cy": gcy}
                )
            if not (min_gh <= gh <= max_gh and min_gw <= gw <= max_gw):
                continue
            if gh * gw < min_area:
                continue
            glyphs.append(
                {"x1": gx1, "y1": gy1, "x2": gx2, "y2": gy2, "h": gh, "w": gw, "cy": gcy}
            )

        # Group glyphs into horizontal text rows
        rows: list[list[dict]] = []
        for g in sorted(glyphs, key=lambda d: d["cy"]):
            placed = False
            for r in rows:
                rcy = float(np.median([x["cy"] for x in r]))
                rh = float(np.median([x["h"] for x in r]))
                if abs(g["cy"] - rcy) <= 0.65 * max(g["h"], rh):
                    r.append(g)
                    placed = True
                    break
            if not placed:
                rows.append([g])

        suspicious: list[dict] = []
        for r in rows:
            if len(r) < 4:
                continue
            r.sort(key=lambda d: d["x1"])
            row_med_h = float(np.median([g["h"] for g in r]))

            # Split row into contiguous tokens/columns (e.g., left label vs right value)
            segments: list[list[dict]] = [[r[0]]]
            for g in r[1:]:
                gap = g["x1"] - segments[-1][-1]["x2"]
                if gap > max(26.0 * scale, 2.0 * row_med_h):
                    segments.append([g])
                else:
                    segments[-1].append(g)

            for seg in segments:
                if len(seg) < 4:
                    continue
                seg_x1 = min(g["x1"] for g in seg)
                seg_y1 = min(g["y1"] for g in seg)
                seg_x2 = max(g["x2"] for g in seg)
                seg_y2 = max(g["y2"] for g in seg)
                # Horizontal text fields of >=4 glyphs are wider than tall (rejects QR/badge fragments)
                if (seg_x2 - seg_x1) < 1.5 * max(1, seg_y2 - seg_y1):
                    continue

                hs = np.array([g["h"] for g in seg], dtype=np.float32)
                p80_h = float(np.percentile(hs, 80))
                p90_h = float(np.percentile(hs, 90))

                # Target numerical/value fields: hero amount row OR right-hand value column
                is_hero_amount = p80_h >= 24.0 * scale
                is_value_col = seg_x1 >= int(w * 0.40)
                if not (is_hero_amount or is_value_col):
                    continue

                # Detect mixed-case English prose (e.g. "Payment", "Quick Pay", "Su Hlaing")
                # BEFORE dropping shorter lowercase letters below 0.73*p80_h
                letter_glyphs = [g for g in seg if g["h"] >= 0.45 * p90_h and g["w"] >= 0.22 * p90_h]
                letter_hs = np.array([g["h"] for g in letter_glyphs], dtype=np.float32)
                is_mixed_case = False
                if not is_hero_amount and len(letter_hs) >= 4:
                    max_lh = float(np.max(letter_hs))
                    # In mixed-case words with or without descenders (y, p, g), lowercase x-height sits at 0.48-0.88*max
                    lc_frac = float(np.mean((letter_hs >= 0.48 * max_lh) & (letter_hs <= 0.88 * max_lh)))
                    is_mixed_case = lc_frac >= 0.25

                # Filter out punctuation (commas, colons, hyphens, dots) and tiny noise
                core = [g for g in seg if g["h"] >= 0.73 * p80_h and g["w"] >= 0.25 * p80_h]
                if len(core) < 4:
                    continue

                # Exclude trailing smaller-font currency/unit suffix glyphs (e.g. 'Ks', '(Ks)')
                while len(core) >= 5:
                    prev_med_h = float(np.median([g["h"] for g in core[:-1]]))
                    if core[-1]["h"] < 0.82 * prev_med_h:
                        core = core[:-1]
                    else:
                        break
                core_hs = np.array([g["h"] for g in core], dtype=np.float32)

                core_y2 = np.array([g["y2"] for g in core], dtype=np.float32)
                med_h = float(np.median(core_hs)) + 1e-5
                med_y2 = float(np.median(core_y2))

                drift_px = float(np.max(np.abs(core_y2 - med_y2)))
                drift_ratio = drift_px / med_h
                # Upward baseline shift never occurs from Latin descenders (g, p, q, y)
                upward_drift_px = float(med_y2 - np.min(core_y2))
                upward_drift_ratio = upward_drift_px / med_h
                height_ratio = float(np.max(np.abs(core_hs - med_h))) / med_h

                # Inter-character spacing irregularity inside dense digit runs (ignore word spaces)
                gaps = np.array(
                    [core[i + 1]["x1"] - core[i]["x2"] for i in range(len(core) - 1)],
                    dtype=np.float32,
                )
                tight_gaps = gaps[(gaps >= -2) & (gaps <= 0.45 * med_h)]
                spacing_anom = 0.0
                if len(tight_gaps) >= 5:
                    gap_std = float(np.std(tight_gaps))
                    spacing_anom = gap_std / med_h

                reasons = []
                sev = 0.0
                min_drift_px = 2.5 * scale
                min_up_px = 3.0 * scale
                drift_count = int(np.sum(np.abs(core_y2 - med_y2) >= min_drift_px))
                lifted_count = int(np.sum((med_y2 - core_y2) >= min_up_px))
                height_outliers = int(np.sum((np.abs(core_hs - med_h) / med_h) >= 0.20))
                if (drift_px >= min_drift_px and drift_ratio >= 0.13 and drift_count >= 2 and not is_mixed_case) or (
                    upward_drift_px >= min_up_px and upward_drift_ratio >= 0.16 and lifted_count >= 2 and not is_mixed_case
                ):
                    eff_px = drift_px if not is_mixed_case else upward_drift_px
                    eff_ratio = drift_ratio if not is_mixed_case else upward_drift_ratio
                    reasons.append(f"baseline drift {eff_px:.1f}px ({eff_ratio:.0%})")
                    sev = max(sev, float(np.clip((eff_ratio - 0.08) * 3.8, 0.0, 1.0)))
                elif letter_glyphs:
                    # Catch 50/50 height-split forged digit IDs using full-letter median baseline
                    # so normal descenders ("y", "p") in mixed-case words cannot skew med_y2 downward
                    ref_y2 = float(np.median([g["y2"] for g in letter_glyphs]))
                    mix_up_px = float(ref_y2 - np.min(core_y2))
                    mix_up_ratio = mix_up_px / med_h
                    mix_lifted = int(np.sum((ref_y2 - core_y2) >= min_up_px))
                    if mix_up_px >= min_up_px and mix_up_ratio >= 0.18 and mix_lifted >= 2:
                        reasons.append(f"baseline drift {mix_up_px:.1f}px ({mix_up_ratio:.0%})")
                        sev = max(sev, float(np.clip((mix_up_ratio - 0.08) * 3.8, 0.0, 1.0)))
                if height_ratio >= 0.20 and height_outliers >= 2 and not is_mixed_case:
                    reasons.append(f"font-height mismatch ({height_ratio:.0%})")
                    sev = max(sev, float(np.clip((height_ratio - 0.10) * 3.2, 0.0, 1.0)))
                if spacing_anom >= 0.24 and not is_mixed_case:
                    reasons.append(f"irregular digit spacing ({spacing_anom:.2f})")
                    sev = max(sev, float(np.clip((spacing_anom - 0.18) * 2.5, 0.0, 0.85)))

                if is_hero_amount and len(core) >= 2:
                    hy1 = min(g["y1"] for g in core)
                    hy2 = max(g["y2"] for g in core)
                    # Check A: abnormal blank gap after leading minus sign (erased leading digit)
                    lead_signs = [
                        s
                        for s in sign_candidates
                        if 0 < (core[0]["x1"] - s["x2"]) <= 2.5 * med_h
                        and s["w"] >= 0.22 * med_h
                        and s["h"] <= 0.35 * med_h
                        and (hy1 + 0.15 * med_h) <= s["cy"] <= (hy2 - 0.15 * med_h)
                    ]
                    if lead_signs:
                        sign = max(lead_signs, key=lambda s: s["x2"])
                        sign_gap = core[0]["x1"] - sign["x2"]
                        sign_ratio = sign_gap / med_h
                        if sign_ratio >= 0.36:
                            seg_x1 = min(seg_x1, sign["x1"])
                            reasons.append(f"abnormal sign-to-digit gap ({sign_gap:.0f}px, {sign_ratio:.0%})")
                            sev = max(sev, float(np.clip((sign_ratio - 0.20) * 2.5, 0.75, 1.0)))

                    # Check B: blank zero-ink hole between adjacent hero digits (erased middle/decimal digit)
                    cy0, cy1 = max(0, hy1 - y_min), max(0, hy2 - y_min)
                    for i in range(len(core) - 1):
                        xa, xb = core[i]["x2"], core[i + 1]["x1"]
                        gap_w = xb - xa
                        if gap_w >= 0.58 * med_h:
                            cx0, cx1 = max(0, xa + 1 - x_min), max(0, xb - 1 - x_min)
                            between_ink = int(ink[cy0:cy1, cx0:cx1].sum()) if cx1 > cx0 and cy1 > cy0 else 0
                            if between_ink == 0:
                                reasons.append(f"blank erased-digit gap ({gap_w:.0f}px, {gap_w / med_h:.0%})")
                                sev = max(sev, 0.90)

                if reasons:
                    field_hint = "Amount" if is_hero_amount else "Numerical/ID Field"
                    suspicious.append(
                        {
                            "bbox": [int(seg_x1 - 4), int(seg_y1 - 4), int(seg_x2 + 4), int(seg_y2 + 4)],
                            "field": field_hint,
                            "reason": "; ".join(reasons),
                            "severity": round(sev, 3),
                        }
                    )

        ocr_score = max((s["severity"] for s in suspicious), default=0.0)
        return {
            "ocr_score": round(float(np.clip(ocr_score, 0.0, 1.0)), 4),
            "suspicious_fields": suspicious,
            "backend": self.backend,
        }
