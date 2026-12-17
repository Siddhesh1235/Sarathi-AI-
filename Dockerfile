# ---- PCMC Sarathi AI - production image ---------------------------------
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SARATHI_DATA_DIR=/var/lib/sarathi

# Tesseract (Marathi/Hindi/English) = offline OCR fallback (RFP 5.4.10)
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-mar tesseract-ocr-hin \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[mcp,ocr,postgres]"

COPY config ./config
COPY data ./data
COPY scripts ./scripts
COPY evaluation ./evaluation

# Run as an unprivileged user (CERT-In / secure configuration baseline)
RUN useradd --system --uid 10001 sarathi \
 && mkdir -p /var/lib/sarathi && chown -R sarathi /var/lib/sarathi
USER sarathi

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "sarathi.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--proxy-headers", "--no-server-header"]
