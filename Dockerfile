# Small image (~200 MB) with the offline detectors. Build with --build-arg WITH_NLI=true to add the NLI model
# runtime (CPU-only PyTorch, about 1 GB more); the model itself is downloaded on first use.
FROM python:3.12-slim

ARG WITH_NLI=false
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install . \
 && if [ "$WITH_NLI" = "true" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install ".[nli]"; \
    fi \
 && useradd --create-home --uid 10001 app

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "halludetect.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
