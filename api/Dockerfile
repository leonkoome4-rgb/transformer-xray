# ---- Transformer X-ray API ----
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models

WORKDIR /app

# Dependencies first: this layer only rebuilds when requirements change,
# not every time you edit the code.
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app

# Don't run as root. /models is where the downloaded model is cached (a volume).
RUN useradd --create-home xray && mkdir -p /models && chown xray /models
USER xray

EXPOSE 8000

# Healthy only once the model has loaded (see /api/health).
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=30 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health').status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
