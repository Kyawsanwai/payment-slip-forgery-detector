"""Streamlit interactive dashboard for thesis demonstration.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.data.compression import PLATFORM_PRESETS, recompress_jpeg, simulate_platform
from src.data.synthetic import ATTACK_TYPES, generate_receipt_sample
from src.pipeline import ReceiptForensicPipeline


@st.cache_resource
def load_pipeline() -> ReceiptForensicPipeline:
    ckpt = ROOT / "checkpoints" / "proposed_dual_stream.pt"
    return ReceiptForensicPipeline(checkpoint_path=ckpt if ckpt.exists() else None)


def main() -> None:
    st.set_page_config(page_title="Payment Slip Forgery Detector", layout="wide")
    st.title("Digital Payment Slip Forgery Detector")
    st.caption("Multi-Domain Visual Forensics (ELA + SRM + 8x8 DCT) + OCR Layout Consistency")

    pipe = load_pipeline()
    col_in, col_opt = st.columns([2, 1])
    with col_in:
        uploaded = st.file_uploader("Upload Mobile Payment Receipt (PNG/JPG)", type=["png", "jpg", "jpeg", "webp"])
    with col_opt:
        stress = st.selectbox("Compression Stress-Test", ["none", "viber", "messenger", "telegram", "q90", "q75", "q50"])
        demo_mode = st.radio("Or generate synthetic slip", ["Upload", "Forged Demo", "Authentic Demo"], horizontal=True)

    img = None
    if demo_mode == "Forged Demo":
        attack = st.selectbox("Synthetic Attack Type", list(ATTACK_TYPES))
        img, _, meta = generate_receipt_sample(seed=42, tampered=True, attack_type=attack)
        st.info(f"Synthetic {meta['wallet']} slip | Attack: `{attack}` on `{meta['tampered_field']}`")
    elif demo_mode == "Authentic Demo":
        img, _, meta = generate_receipt_sample(seed=42, tampered=False)
        st.info(f"Synthetic {meta['wallet']} slip | Ground truth: Authentic")
    elif uploaded is not None:
        img = Image.open(uploaded).convert("RGB")

    if img is None:
        return

    if stress in PLATFORM_PRESETS:
        img = simulate_platform(img, stress)
    elif stress.startswith("q"):
        img = recompress_jpeg(img, quality=int(stress[1:]))

    res = pipe.analyze(img)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Verdict", res["verdict"])
    m2.metric("Tamper Confidence", f"{res['tamper_score'] * 100:.1f}%")
    m3.metric("Visual Forensic", f"{res['visual_score'] * 100:.1f}%")
    m4.metric("OCR Layout", f"{res['ocr_score'] * 100:.1f}%")

    if res["suspicious_fields"]:
        st.warning("Suspicious regions detected:")
        for item in res["suspicious_fields"]:
            st.write(f"- **{item.get('field', 'Field')}**: {item['reason']} (severity `{item['severity']}`)")
    else:
        st.success("No suspicious layout drift or localized forensic anomalies flagged.")

    c1, c2, c3 = st.columns(3)
    c1.image(img, caption="Input Receipt", use_container_width=True)
    c2.image(res["overlay_image"], caption="Red Tamper Localization Overlay", use_container_width=True)
    c3.image(res["ela_image"], caption="Error Level Analysis (ELA)", use_container_width=True)


if __name__ == "__main__":
    main()
