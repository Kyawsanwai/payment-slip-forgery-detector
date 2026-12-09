FROM python:3.12-slim

WORKDIR /app

# Core forensic stack + web server + compact CPU-only PyTorch wheels
RUN pip install --no-cache-dir \
    "numpy>=1.26,<3.0" \
    "Pillow>=10.0" \
    "scipy>=1.11" \
    "scikit-learn>=1.3" \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.29" \
    "python-multipart>=0.0.9" \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.2" "torchvision>=0.17"

COPY app/ ./app/
COPY src/ ./src/
RUN mkdir -p /app/checkpoints

ENV PORT=7860 PYTHONUNBUFFERED=1
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
