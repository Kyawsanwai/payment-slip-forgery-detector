# Digital Payment Slip Forgery Detector

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kyawsanwai/payment-slip-forgery-detector/blob/main/notebooks/colab_training.ipynb)
[![CI](https://github.com/Kyawsanwai/payment-slip-forgery-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Kyawsanwai/payment-slip-forgery-detector/actions/workflows/ci.yml)

**Thesis Title:** *Multi-Domain Forensic Detection and Localization of Tampered Mobile Payment Receipts Under Social Media Re-Compression*

An end-to-end forensic detection and pixel-level localization pipeline for identifying forged mobile payment receipts (altered amounts, timestamps, and transaction IDs) even after aggressive JPEG re-compression from messaging apps such as **Viber**, **Messenger**, and **Telegram**.

---

## System Architecture

```mermaid
flowchart LR
    A["Mobile Receipt Image (Native Resolution)"] --> B["Native 8x8 DCT + ELA + SRM Residuals"]
    A --> C["Native OCR / Glyph Layout Consistency"]
    B --> D["Aspect-Preserving 512x512 Letterbox"]
    D --> E["Visual Forensic Branch (Baseline 1 / Baseline 2 / Proposed Dual-Stream U-Net)"]
    E --> F["Unletterbox Pixel Heatmap"]
    F --> G["Decision Fusion + Red-Overlay Heatmap"]
    C --> G
    G --> H["FastAPI REST API (/api/v1/analyze)"]
    H --> I["Mobile Web PWA / Streamlit / Android & iOS Clients"]
```

### Key Design Highlights
1. **Native-Resolution First:** Error Level Analysis (ELA), 3-kernel Spatial Rich Model (SRM) high-pass noise residuals, 8×8 blockwise JPEG DCT frequency inconsistency, and OCR glyph metrics are computed **before** resizing so the original 8×8 JPEG grid and text aspect ratios are preserved.
2. **Three Benchmark Model Tiers (`src/models/forensic_nets.py`):**
   - **Baseline 1 (`baseline1_resnet18` / `baseline1_mobilenet`):** 4-channel ELA + Local Noise Variance with ResNet-18 or MobileNetV3 + FPN decoder.
   - **Baseline 2 (`baseline2_unet`):** Standard RGB-only U-Net.
   - **Proposed (`proposed_dual_stream`):** Dual-Stream U-Net fusing RGB (3ch) and Forensic SRM+DCT+ELA (5ch) via multi-scale Cross-Stream Gated Attention Fusion.
3. **OCR Layout Consistency Branch (`src/ocr/consistency.py`):** Uses EasyOCR/PaddleOCR when installed (with a zero-dependency native connected-component glyph analyzer fallback) to flag baseline drift, font-height anomalies, and irregular digit spacing in numerical fields.
4. **Zero-Training Fallback:** When no trained `.pt` checkpoint is loaded, `HeuristicForensicScorer` fuses ELA excess, SRM noise inconsistency/wipeout, and 8×8 DCT anomalies so the live web demo and CLI benchmarks work immediately.

---

## Benchmark Results (Colab T4, n=100 Held-Out)

Evaluated on `100` disjoint multi-font KBZPay v2 receipts (`--seed 9000`, `easyocr`, **0% real customer data** — see full 7-tier tables & LaTeX in [docs/thesis_results.md](docs/thesis_results.md)):

| Model | Clean AUC / Acc / F1 | JPEG Q50 AUC / Acc / F1 | Telegram AUC / Acc / F1 | Messenger AUC / Acc / F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 1** (`baseline1_resnet18`, ELA+Noise) | `0.862` / `79%` / `0.849` | `0.857` / `74%` / `0.846` | `0.860` / `76%` / `0.842` | `0.890` / `79%` / `0.846` |
| **Baseline 2** (`baseline2_unet`, RGB U-Net) | `0.888` / `85%` / `0.852` | `0.895` / `82%` / `0.846` | `0.917` / `83%` / `0.856` | `0.906` / `66%` / `0.812` |
| **Proposed** (`proposed_dual_stream`, RGB+SRM/DCT/ELA) | **`0.968` / `94%` / `0.857`** | **`0.936` / `89%` / `0.878`** | **`0.950` / `90%` / `0.864`** | **`0.954` / `77%` / `0.802`** |

![Compression Degradation Across Messaging Apps](docs/figures/fig1_compression_degradation.svg)
![3-Model Architecture Ablation](docs/figures/fig2_model_ablation.svg)
![Qualitative Forgery Localization Under Telegram](docs/figures/fig3_qualitative_localization.png)

Regenerate all thesis figures and LaTeX tables from `data/benchmarks/`:
```bash
python scripts/generate_thesis_figures.py
```

---

## How Does It Work on Android, iOS, and Web?

This project uses an **API-First Client-Server architecture** rather than packing heavy forensic neural networks into an offline phone binary:

- **Why Server-Side (`FastAPI`):** Dual-Stream segmentation + SRM/DCT + OCR runs reliably on a backend GPU/CPU without draining low-end phone batteries, and keeps model weights off user devices so fraudsters cannot inspect or reverse-engineer the detector.
- **For Your Thesis Defense & Instant Mobile Use (Included Now):** FastAPI serves a **Mobile-Responsive Web App / PWA** (`app/static/index.html`) alongside an optional Streamlit dashboard (`app/streamlit_app.py`). Anyone on **Android (Chrome)** or **iOS (Safari)** opens the link (or scans a QR code on your Wi-Fi / deployed server), selects a receipt screenshot from their photo gallery, and receives the `AUTHENTIC / SUSPICIOUS / FORGED` verdict, suspicious field flags, and red tamper heatmap overlay—no Play Store or App Store review needed.
- **For Production Android / iOS Apps & Chat Bots:** Any native **Android (Kotlin / Flutter)** app, **iOS (Swift / Flutter)** app, merchant POS terminal, or **Telegram / Viber bot** simply sends a multipart `POST /api/v1/analyze` request with the receipt image and renders the returned JSON + `heatmap_overlay_b64`.

```bash
# Example mobile / cURL REST call (when running FastAPI via uvicorn)
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "file=@slip.jpg" \
  -F "stress=viber"
```

---

## Quickstart

### 1. Run Immediately (Core Python: `numpy`, `Pillow`, `scipy`, `scikit-learn`)
```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Run Clean / Q90 / Q75 / Q50 / Viber / Messenger / Telegram benchmark
python3 scripts/run_benchmark.py --samples 24 --seed 42

# Launch live mobile-responsive web demo (uses FastAPI if installed, else stdlib HTTP fallback)
python3 -m app.api --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000` on your computer (or `http://<YOUR_LAN_IP>:8000` from your phone on the same Wi-Fi).

### 2. Full Deep Learning + FastAPI + EasyOCR Setup (Python 3.11–3.13 or Google Colab)
```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Generate 400 anonymized synthetic e-wallet receipts (0% real customer data)
python scripts/generate_dataset.py --out data/synthetic --count 400 --seed 42

# Train Proposed Dual-Stream U-Net with Clean/Q90/Q75/Q50 augmentation
python scripts/train.py --data data/synthetic --arch proposed_dual_stream --epochs 15 --out checkpoints/proposed_dual_stream.pt

# Serve with FastAPI + Uvicorn (auto-detects architecture; defaults to checkpoints/proposed_dual_stream.pt)
FORENSIC_CHECKPOINT=checkpoints/proposed_dual_stream.pt uvicorn app.api:app --host 0.0.0.0 --port 8000

# Or launch the Streamlit dashboard
streamlit run app/streamlit_app.py
```

For free T4 GPU training, launch directly in Google Colab: [Open `notebooks/colab_training.ipynb` in Colab](https://colab.research.google.com/github/Kyawsanwai/payment-slip-forgery-detector/blob/main/notebooks/colab_training.ipynb).

### 3. Deploy Anywhere (Docker & Hugging Face Spaces)
Run the web demo in a reproducible CPU container (mounts your trained `checkpoints/` or automatically falls back to heuristic forensic scoring if no `.pt` file is supplied):
```bash
docker build -t payment-slip-detector .
docker run --rm -p 7860:7860 -v "$(pwd)/checkpoints:/app/checkpoints:ro" payment-slip-detector
```
Then open `http://127.0.0.1:7860`.

**To host a live URL on Hugging Face Spaces (free CPU tier):**
1. Create a new Space on `huggingface.co/new-space` and pick **Docker** as the Space SDK (the Space listens on port `7860`, matching `Dockerfile`).
2. Push this repository (`app/`, `src/`, `Dockerfile`, `.dockerignore`) to your Space remote.
3. *(Optional)* Upload `checkpoints/proposed_dual_stream.pt` into `checkpoints/` in your Space repo (and remove `checkpoints/` from `.dockerignore`) to run with trained Dual-Stream weights, or leave it empty to use the built-in heuristic fallback.
4. Add a `README.md` YAML header in your Space (`sdk: docker`, `app_port: 7860`) and open the public `https://huggingface.co/spaces/<user>/<space>` URL on any phone or laptop.

---

## Datasets & Directory Layout

`ReceiptTamperDataset` (`src/data/datasets.py`) supports:
- **Synthetic Local Set (`data/synthetic/`):** Generated via `scripts/generate_dataset.py` (`images/`, `masks/`, `metadata.json`) with 0% real customer data across `text_replacement`, `copy_move`, `splicing`, and `inpainting` attacks.
- **Public Benchmarks (`FindItAgain` / `DocTamper`):** Place images in `<dir>/images/` and matching binary ground-truth masks in `<dir>/masks/` (same filename stem; authentic receipts without a mask file automatically receive all-zero masks).

---

## 16-Week Thesis Milestone Mapping

| Weeks | Milestone | Repository Path |
| :--- | :--- | :--- |
| 1–2 | Proposal, public loaders, JPEG compression simulator | `src/data/compression.py`, `src/data/datasets.py` |
| 3–4 | Anonymized e-wallet templates & 300–500 tampered masks | `src/data/synthetic.py`, `scripts/generate_dataset.py` |
| 5–6 | ELA + SRM + DCT preprocessing & ResNet/MobileNet baseline | `src/features/extractors.py`, `src/models/forensic_nets.py` |
| 7–9 | RGB U-Net vs. Proposed Dual-Stream U-Net training | `scripts/train.py`, `notebooks/colab_training.ipynb` |
| 10–11 | OCR alignment/font-height detector & decision fusion | `src/ocr/consistency.py`, `src/fusion/scorer.py` |
| 12–13 | Q90/Q75/Q50 & messaging-app degradation benchmarks | `src/eval/metrics.py`, `scripts/run_benchmark.py` |
| 14 | FastAPI + Mobile Web PWA & Streamlit live demo | `app/api.py`, `app/static/index.html`, `app/streamlit_app.py` |
| 15–16 | CI verification, thesis write-up & defense backup demo | `.github/workflows/ci.yml`, `tests/test_pipeline.py` |
