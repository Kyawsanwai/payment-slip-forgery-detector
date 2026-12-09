"""FastAPI REST backend with zero-install stdlib HTTP fallback for local live demos.

Run with FastAPI + Uvicorn (when installed):
    uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

Or run immediately on base Python (numpy + Pillow + scipy + scikit-learn):
    python3 -m app.api --port 8000
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import random
import sys
from urllib.parse import unquote
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.compression import PLATFORM_PRESETS, recompress_jpeg, simulate_platform
from src.data.synthetic import ATTACK_TYPES, generate_receipt_sample
from src.fusion.scorer import image_to_base64_png
from src.pipeline import ReceiptForensicPipeline

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
STATIC_ASSETS = Path(__file__).resolve().parent / "static" / "assets"
_PIPELINE: ReceiptForensicPipeline | None = None


def _resolve_static_asset(rel_path: str) -> Path | None:
    """Resolve a path under app/static/assets, blocking directory traversal."""
    base = STATIC_ASSETS.resolve()
    cleaned = unquote(rel_path.split("?", 1)[0]).replace("\\", "/").lstrip("/")
    if not cleaned:
        return None
    candidate = (base / cleaned).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "proposed_dual_stream.pt"


def get_pipeline() -> ReceiptForensicPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        ckpt = os.environ.get("FORENSIC_CHECKPOINT")
        if not ckpt and DEFAULT_CHECKPOINT.exists():
            ckpt = str(DEFAULT_CHECKPOINT)
        arch = os.environ.get("FORENSIC_ARCH", "auto")
        _PIPELINE = ReceiptForensicPipeline(checkpoint_path=ckpt, arch=arch)
    return _PIPELINE


def _apply_optional_stress(img: Image.Image, stress: str | None) -> Image.Image:
    if not stress or stress == "none":
        return img
    key = stress.strip().lower()
    if key in PLATFORM_PRESETS:
        return simulate_platform(img, key)
    if key.startswith("q") and key[1:].isdigit():
        return recompress_jpeg(img, quality=int(key[1:]))
    if key.isdigit():
        return recompress_jpeg(img, quality=int(key))
    raise ValueError(f"Unsupported stress preset '{stress}'.")


def analyze_pil_image(img: Image.Image, stress: str | None = None) -> dict:
    rgb = _apply_optional_stress(img.convert("RGB"), stress)
    res = get_pipeline().analyze(rgb)
    return {
        "verdict": res["verdict"],
        "tamper_score": res["tamper_score"],
        "visual_score": res["visual_score"],
        "ocr_score": res["ocr_score"],
        "model_backend": res["model_backend"],
        "ocr_backend": res["ocr_backend"],
        "stress_applied": stress or "none",
        "image_size": res["image_size"],
        "suspicious_fields": res["suspicious_fields"],
        "original_b64": image_to_base64_png(rgb),
        "heatmap_overlay_b64": image_to_base64_png(res["overlay_image"]),
        "ela_b64": image_to_base64_png(res["ela_image"]),
    }


def handle_analyze_bytes(image_bytes: bytes, stress: str | None = None) -> dict:
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")
    with Image.open(io.BytesIO(image_bytes)) as im:
        img = im.convert("RGB")
    return analyze_pil_image(img, stress=stress)


def handle_analyze_json(payload: dict) -> dict:
    raw_b64 = payload.get("image_b64", "")
    if not raw_b64:
        raise ValueError("Missing 'image_b64' field.")
    if "," in raw_b64 and raw_b64.startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    image_bytes = base64.b64decode(raw_b64)
    return handle_analyze_bytes(image_bytes, stress=payload.get("stress"))


def handle_demo_sample(payload: dict) -> dict:
    tampered = bool(payload.get("tampered", True))
    attack = payload.get("attack")
    if tampered and attack not in ATTACK_TYPES:
        attack = random.choice(ATTACK_TYPES)
    seed = int(payload.get("seed", random.randint(1, 99999)))
    use_flat = bool(payload.get("realistic_flat", get_pipeline().torch_model is not None))
    img, _, meta = generate_receipt_sample(
        seed=seed,
        tampered=tampered,
        attack_type=attack if tampered else None,
        realistic_flat=use_flat,
    )
    out = analyze_pil_image(img, stress=payload.get("stress"))
    out["demo_meta"] = {
        "ground_truth_tampered": meta["tampered"],
        "attack_type": meta["attack_type"],
        "tampered_field": meta["tampered_field"],
        "wallet": meta["wallet"],
    }
    return out


# Optional FastAPI ASGI app (used when fastapi + uvicorn are installed)
try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse

    FASTAPI_AVAILABLE = True
    app = FastAPI(title="Digital Payment Slip Forgery Detector API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def index():
        return STATIC_INDEX.read_text(encoding="utf-8")

    @app.get("/assets/{asset_path:path}")
    def serve_asset(asset_path: str):
        target = _resolve_static_asset(asset_path)
        if target is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(target)

    @app.get("/health")
    def health():
        p = get_pipeline()
        return {"status": "ok", "model_backend": p.model_backend, "ocr_backend": p.ocr.backend}

    @app.post("/api/v1/analyze")
    async def api_analyze_multipart(file: UploadFile = File(...), stress: str = Form("none")):
        try:
            data = await file.read()
            return handle_analyze_bytes(data, stress=stress)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/analyze-json")
    def api_analyze_json(payload: dict):
        try:
            return handle_analyze_json(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/demo-sample")
    def api_demo_sample(payload: dict):
        try:
            return handle_demo_sample(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

except ImportError:  # pragma: no cover
    FASTAPI_AVAILABLE = False
    app = None


def _run_stdlib_server(host: str, port: int) -> None:
    """Zero-dependency HTTP fallback so the web demo runs before installing FastAPI."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = STATIC_INDEX.read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
            elif self.path.startswith("/assets/"):
                target = _resolve_static_asset(self.path[len("/assets/") :])
                if target is None:
                    self._send(404, b'{"detail":"Asset not found"}', "application/json")
                    return
                mime, _ = mimetypes.guess_type(str(target))
                self._send(200, target.read_bytes(), mime or "application/octet-stream")
            elif self.path == "/health":
                p = get_pipeline()
                data = json.dumps({"status": "ok", "model_backend": p.model_backend, "ocr_backend": p.ocr.backend}).encode()
                self._send(200, data, "application/json")
            else:
                self._send(404, b'{"detail":"Not found"}', "application/json")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                if self.path == "/api/v1/analyze-json":
                    out = handle_analyze_json(payload)
                elif self.path == "/api/v1/demo-sample":
                    out = handle_demo_sample(payload)
                else:
                    self._send(404, b'{"detail":"Not found"}', "application/json")
                    return
                self._send(200, json.dumps(out).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(400, json.dumps({"detail": str(exc)}).encode("utf-8"), "application/json")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving Payment Slip Forgery Detector (stdlib mode) at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Payment Slip Forgery Detector Web API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if FASTAPI_AVAILABLE:
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port)
    else:
        _run_stdlib_server(args.host, args.port)


if __name__ == "__main__":
    main()
