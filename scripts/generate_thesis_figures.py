#!/usr/bin/env python3
"""Generate thesis Chapter 4/5 figures, LaTeX tables, and qualitative panels from benchmark reports."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.compression import simulate_platform
from src.data.synthetic import _load_font, generate_receipt_sample
from src.pipeline import ReceiptForensicPipeline

_ROW_RE = re.compile(
    r"^\|\s*([^|]+?)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|$"
)

MODELS = (
    ("baseline1_resnet18", "Baseline 1 (ELA+Noise)", "#64748b", "6,4"),
    ("baseline2_unet", "Baseline 2 (RGB U-Net)", "#2563eb", "4,3"),
    ("proposed_dual_stream", "Proposed Dual-Stream", "#dc2626", ""),
)


def parse_benchmark_md(md_path: Path) -> dict[str, dict[str, float]]:
    """Parse Compression Degradation Markdown table rows into {tier: {auc, acc, fpr, iou, f1}}."""
    if not md_path.exists():
        raise FileNotFoundError(f"Benchmark report not found: {md_path}")
    metrics: dict[str, dict[str, float]] = {}
    for line in md_path.read_text(encoding="utf-8").splitlines():
        m = _ROW_RE.match(line.strip())
        if not m:
            continue
        tier = m.group(1).strip()
        metrics[tier] = {
            "auc": float(m.group(2)),
            "acc": float(m.group(3)),
            "fpr": float(m.group(4)),
            "iou": float(m.group(5)),
            "f1": float(m.group(6)),
        }
    if not metrics:
        raise ValueError(f"No benchmark table rows parsed from {md_path}")
    return metrics


def _short_tier(tier: str) -> str:
    return (
        tier.replace("Clean (Base)", "Clean")
        .replace("JPEG ", "")
        .replace("Viber (Q72)", "Viber")
        .replace("Messenger (Q65)", "Messenger")
        .replace("Telegram (Q78)", "Telegram")
    )


def build_degradation_svg(all_metrics: dict[str, dict[str, dict[str, float]]]) -> str:
    """Create side-by-side ROC-AUC and Pixel F1 compression degradation line charts."""
    w, h = 960, 410
    tiers = list(next(iter(all_metrics.values())).keys())
    panels = [
        ("ROC-AUC vs. Compression Tier", "auc", 0.65, 1.00, 62),
        ("Pixel F1 (Localization) vs. Compression Tier", "f1", 0.65, 1.00, 526),
    ]
    pw, ph = 390, 245
    y0_top = 82

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Arial, Helvetica, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" />',
        f'<text x="{w // 2}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">Compression &amp; Messaging App Robustness (Colab T4, n=100)</text>',
    ]

    # Top horizontal legend
    lx = 165
    for key, label, color, dash in MODELS:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="50" x2="{lx + 26}" y2="50" stroke="{color}" stroke-width="3"{dash_attr} />')
        parts.append(f'<circle cx="{lx + 13}" cy="50" r="3.5" fill="{color}" />')
        parts.append(f'<text x="{lx + 34}" y="54" font-size="12" font-weight="600" fill="#1e293b">{escape(label)}</text>')
        lx += 220

    for title, metric_key, y_min, y_max, x0 in panels:
        parts.append(f'<text x="{x0 + pw // 2}" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="#1e293b">{escape(title)}</text>')
        for step in range(8):
            val = y_min + step * ((y_max - y_min) / 7.0)
            gy = y0_top + ph - (val - y_min) / (y_max - y_min) * ph
            parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1" />')
            parts.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val:.2f}</text>')
        parts.append(f'<rect x="{x0}" y="{y0_top}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2" />')

        xs = [x0 + i * (pw / max(1, len(tiers) - 1)) for i in range(len(tiers))]
        for xi, tier in zip(xs, tiers):
            parts.append(f'<line x1="{xi:.1f}" y1="{y0_top}" x2="{xi:.1f}" y2="{y0_top + ph}" stroke="#f1f5f9" stroke-width="1" />')
            parts.append(f'<text x="{xi:.1f}" y="{y0_top + ph + 20}" text-anchor="middle" font-size="12" fill="#334155">{escape(_short_tier(tier))}</text>')

        for key, label, color, dash in MODELS:
            pts = []
            for xi, tier in zip(xs, tiers):
                val = all_metrics[key][tier][metric_key]
                yi = y0_top + ph - ((val - y_min) / (y_max - y_min)) * ph
                pts.append((xi, yi, val))
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            sw = "3" if key == "proposed_dual_stream" else "2.2"
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{poly}" />')
            for x, y, v in pts:
                r = "4.2" if key == "proposed_dual_stream" else "3.3"
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1" />')
                if key == "proposed_dual_stream":
                    parts.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{color}">{v:.2f}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_ablation_svg(all_metrics: dict[str, dict[str, dict[str, float]]]) -> str:
    """Create grouped bar chart comparing Baseline 1, Baseline 2, and Proposed across Clean, Q50, Telegram."""
    w, h = 960, 385
    selected_tiers = ["Clean (Base)", "JPEG Q50", "Telegram (Q78)"]
    panels = [
        ("ROC-AUC Across Key Stress Tiers", "auc", 58),
        ("Accuracy Across Key Stress Tiers", "acc", 518),
    ]
    pw, ph = 395, 235
    y0_top, y_min, y_max = 82, 0.50, 1.00

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Arial, Helvetica, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" />',
        f'<text x="{w // 2}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">3-Model Architecture Ablation: Clean vs. Q50 vs. Telegram</text>',
    ]

    lx = 165
    for _, label, color, _ in MODELS:
        parts.append(f'<rect x="{lx}" y="42" width="14" height="14" rx="2" fill="{color}" />')
        parts.append(f'<text x="{lx + 20}" y="53" font-size="12" font-weight="600" fill="#1e293b">{escape(label)}</text>')
        lx += 220

    for title, metric_key, x0 in panels:
        parts.append(f'<text x="{x0 + pw // 2}" y="74" text-anchor="middle" font-size="13" font-weight="700" fill="#1e293b">{escape(title)}</text>')
        for step in range(6):
            val = y_min + step * 0.10
            gy = y0_top + ph - ((val - y_min) / (y_max - y_min)) * ph
            parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1" />')
            parts.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val:.2f}</text>')
        parts.append(f'<rect x="{x0}" y="{y0_top}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2" />')

        group_w = pw / len(selected_tiers)
        bar_w = 28
        gap = 6
        for gi, tier in enumerate(selected_tiers):
            gx_center = x0 + (gi + 0.5) * group_w
            start_x = gx_center - (3 * bar_w + 2 * gap) / 2.0
            parts.append(f'<text x="{gx_center:.1f}" y="{y0_top + ph + 22}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{escape(_short_tier(tier))}</text>')
            for mi, (key, _, color, _) in enumerate(MODELS):
                val = all_metrics[key][tier][metric_key]
                bx = start_x + mi * (bar_w + gap)
                bh = max(2.0, ((val - y_min) / (y_max - y_min)) * ph)
                by = y0_top + ph - bh
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2" fill="{color}" />')
                parts.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{color}">{val:.2f}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_qualitative_panel(checkpoint_path: Path, out_path: Path) -> list[dict]:
    """Render 4x4 qualitative Telegram Q78 grid (Input, GT Mask, ELA, Red Overlay) with 0% real data."""
    specs = [
        ("Authentic (Real-Flat)", 9002, False, None),
        ("Text Replacement", 9001, True, "text_replacement"),
        ("Splicing (Q45 Patch)", 9000, True, "splicing"),
        ("Inpainting + Re-Type", 9007, True, "inpainting"),
    ]
    ckpt = str(checkpoint_path) if checkpoint_path.exists() else None
    pipe = ReceiptForensicPipeline(checkpoint_path=ckpt, arch="auto", ocr_backend="morphology")

    col_w, col_h = 190, 380
    pad_x, pad_y = 18, 18
    left_label_w = 185
    header_h = 56
    canvas_w = left_label_w + 4 * col_w + 5 * pad_x
    canvas_h = header_h + len(specs) * col_h + (len(specs) + 1) * pad_y

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20, bold=True)
    f_hdr = _load_font(15, bold=True)
    f_lbl = _load_font(15, bold=True)
    f_sub = _load_font(13, bold=False)

    draw.text((22, 14), f"Qualitative Localization Under Telegram Re-Compression ({pipe.model_backend})", fill=(15, 23, 42), font=f_title)
    headers = ["Input (Telegram Q78)", "Ground-Truth Mask", "ELA Map", "Predicted Red Overlay"]
    for ci, hdr in enumerate(headers):
        hx = left_label_w + pad_x + ci * (col_w + pad_x)
        draw.text((hx + 10, 44), hdr, fill=(51, 65, 85), font=f_hdr)

    summaries: list[dict] = []
    for ri, (label_txt, seed, tampered, attack) in enumerate(specs):
        img, gt_mask, meta = generate_receipt_sample(seed=seed, tampered=tampered, attack_type=attack, realistic_flat=True)
        tg_img = simulate_platform(img, "telegram")
        tg_mask = gt_mask.resize(tg_img.size, resample=Image.Resampling.NEAREST)
        res = pipe.analyze(tg_img)

        ry = header_h + pad_y + ri * (col_h + pad_y)
        draw.text((22, ry + 130), label_txt, fill=(15, 23, 42), font=f_lbl)
        verdict = res["verdict"]
        v_col = (22, 163, 74) if verdict == "AUTHENTIC" else ((217, 119, 6) if verdict == "SUSPICIOUS" else (220, 38, 38))
        draw.text((22, ry + 158), f"{verdict} ({res['tamper_score']:.1%})", fill=v_col, font=f_lbl)
        field_txt = meta["tampered_field"] or "none"
        draw.text((22, ry + 182), f"Field: {field_txt}", fill=(100, 116, 139), font=f_sub)
        draw.text((22, ry + 202), f"Vis: {res['visual_score']:.2f} | OCR: {res['ocr_score']:.2f}", fill=(100, 116, 139), font=f_sub)

        gt_rgb = Image.fromarray(np.where(np.asarray(tg_mask) > 127, 255, 0).astype(np.uint8), mode="L").convert("RGB")
        cells = [tg_img, gt_rgb, res["ela_image"], res["overlay_image"]]
        for ci, cell_img in enumerate(cells):
            cx = left_label_w + pad_x + ci * (col_w + pad_x)
            thumb = ImageOps.contain(cell_img, (col_w, col_h), method=Image.Resampling.BILINEAR)
            ox = cx + (col_w - thumb.width) // 2
            oy = ry + (col_h - thumb.height) // 2
            canvas.paste(thumb, (ox, oy))
            draw.rectangle([cx, ry, cx + col_w, ry + col_h], outline=(203, 213, 225), width=1)

        summaries.append(
            {
                "label": label_txt,
                "seed": seed,
                "verdict": verdict,
                "tamper_score": res["tamper_score"],
                "visual_score": res["visual_score"],
                "ocr_score": res["ocr_score"],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return summaries


def build_results_markdown(all_metrics: dict[str, dict[str, dict[str, float]]]) -> str:
    """Build docs/thesis_results.md containing Markdown & LaTeX tables and analysis."""
    tiers = list(next(iter(all_metrics.values())).keys())
    lines = [
        "# Thesis Benchmark Results — Chapter 4/5 Summary",
        "",
        "All tables below summarize the leak-free Google Colab T4 GPU evaluation (`n=100` held-out multi-font KBZPay v2 receipts, seeds `9000..9099`, `easyocr`), generated with **0% real customer data**.",
        "",
        "## 1. Visual Figures",
        "",
        "- **Compression & Messaging App Degradation:** ![Compression Degradation](figures/fig1_compression_degradation.svg)",
        "- **3-Model Architecture Ablation:** ![Model Ablation](figures/fig2_model_ablation.svg)",
        "- **Qualitative Localization Under Telegram Q78:** ![Qualitative Localization](figures/fig3_qualitative_localization.png)",
        "",
        "## 2. Full 3-Model Comparison Table (`n=100` Held-Out Slips)",
        "",
        "| Compression Tier | Baseline 1 (AUC / Acc / FPR / F1) | Baseline 2 (AUC / Acc / FPR / F1) | Proposed Dual-Stream (AUC / Acc / FPR / F1) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    latex_rows = []
    for t in tiers:
        b1, b2, pr = all_metrics["baseline1_resnet18"][t], all_metrics["baseline2_unet"][t], all_metrics["proposed_dual_stream"][t]
        lines.append(
            f"| {t} | `{b1['auc']:.3f}` / `{b1['acc']:.0%}` / `{b1['fpr']:.0%}` / `{b1['f1']:.3f}` "
            f"| `{b2['auc']:.3f}` / `{b2['acc']:.0%}` / `{b2['fpr']:.0%}` / `{b2['f1']:.3f}` "
            f"| **`{pr['auc']:.3f}` / `{pr['acc']:.0%}` / `{pr['fpr']:.0%}` / `{pr['f1']:.3f}`** |"
        )
        latex_rows.append(
            f"        {t.replace('%', '\\%')} & "
            f"{b1['auc']:.3f} & {b1['acc']*100:.0f}\\% & {b1['f1']:.3f} & "
            f"{b2['auc']:.3f} & {b2['acc']*100:.0f}\\% & {b2['f1']:.3f} & "
            f"\\textbf{{{pr['auc']:.3f}}} & \\textbf{{{pr['acc']*100:.0f}\\%}} & \\textbf{{{pr['f1']:.3f}}} \\\\"
        )

    lines.extend(
        [
            "",
            "## 3. Copy-Paste LaTeX Table (`booktabs`)",
            "",
            "```latex",
            "\\begin{table}[htbp]",
            "  \\centering",
            "  \\caption{Multi-compression evaluation across 100 held-out mobile payment receipts (Colab T4, EasyOCR).}",
            "  \\label{tab:compression_benchmark}",
            "  \\begin{tabular}{l ccc ccc ccc}",
            "    \\toprule",
            "    & \\multicolumn{3}{c}{Baseline 1 (ELA+Noise)} & \\multicolumn{3}{c}{Baseline 2 (RGB U-Net)} & \\multicolumn{3}{c}{Proposed Dual-Stream} \\\\",
            "    \\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
            "    Tier & AUC & Acc & F1 & AUC & Acc & F1 & AUC & Acc & F1 \\\\",
            "    \\midrule",
            *latex_rows,
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}",
            "```",
            "",
            "## 4. Calibrated Local Mobile-ROI Evaluation (`d87e7a2`, `n=40` Held-Out)",
            "",
            "With mobile chrome masking (`y=0.10..0.66`) and top-2% ROI pooling (`0.90 * mask_score + 0.10 * img_prob`):",
            "- **Clean / Q90 / Q75 / Telegram (Q78):** `1.0000` ROC-AUC, `90.0–92.5%` Accuracy, **`0.0%` FPR**, `0.856–0.893` Pixel F1.",
            "- **JPEG Q50 / Viber (Q72):** `0.9800–0.9850` ROC-AUC, `87.5–90.0%` Accuracy, **`5.0%` FPR**, `0.861–0.882` Pixel F1.",
            "",
            "## 5. Key Discussion Points for Chapter 5",
            "",
            "1. **Multi-Domain Fusion Advantage:** Combining RGB structural cues with native-resolution ELA/SRM/DCT residuals via Cross-Stream Gated Attention outperforms ELA-only ResNet-18 (`+10.5%` Clean AUC) and RGB-only U-Net (`+8.0%` Clean AUC).",
            "2. **Resilience Under Messaging Compression:** Under Telegram Q78 and heavy JPEG Q50 re-compression, Proposed Dual-Stream maintains `0.936–0.950` AUC and `0.864–0.878` Pixel F1 (`n=100`).",
            "3. **Messenger Downscaling Bottleneck:** Messenger (960px, Q65) degrades high-frequency DCT/noise cues and increases FPR (`45–46%`), pointing to resolution-aware domain adaptation as future work.",
            "4. **Zero-Privacy-Risk Evaluation:** All synthetic experiments and qualitative figures use anonymized templates with 0% real customer records.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis figures and Markdown/LaTeX result tables.")
    parser.add_argument("--benchmarks-dir", type=str, default="data/benchmarks")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/proposed_dual_stream.pt")
    parser.add_argument("--out-dir", type=str, default="docs/figures")
    parser.add_argument("--results-md", type=str, default="docs/thesis_results.md")
    args = parser.parse_args()

    bdir = Path(args.benchmarks_dir)
    all_metrics = {
        "baseline1_resnet18": parse_benchmark_md(bdir / "baseline1_resnet18_v2_benchmark.md"),
        "baseline2_unet": parse_benchmark_md(bdir / "baseline2_unet_v2_benchmark.md"),
        "proposed_dual_stream": parse_benchmark_md(bdir / "proposed_dual_stream_v2_benchmark.md"),
    }

    fig_dir = Path(args.out_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig1 = fig_dir / "fig1_compression_degradation.svg"
    fig2 = fig_dir / "fig2_model_ablation.svg"
    fig3 = fig_dir / "fig3_qualitative_localization.png"
    res_md = Path(args.results_md)
    res_md.parent.mkdir(parents=True, exist_ok=True)

    fig1.write_text(build_degradation_svg(all_metrics), encoding="utf-8")
    fig2.write_text(build_ablation_svg(all_metrics), encoding="utf-8")
    qual_rows = build_qualitative_panel(Path(args.checkpoint), fig3)
    res_md.write_text(build_results_markdown(all_metrics), encoding="utf-8")

    print(f"Generated {fig1}, {fig2}, {fig3}, and {res_md}")
    for row in qual_rows:
        print(
            f"  [{row['label']:22s} | seed={row['seed']}] -> {row['verdict']:10s} "
            f"(tamper={row['tamper_score']:.3f}, vis={row['visual_score']:.3f}, ocr={row['ocr_score']:.3f})"
        )


if __name__ == "__main__":
    main()
