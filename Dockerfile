# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    MODEL_NAME=california-housing MODEL_VERSION=1 \
    MODEL_PATH=/app/models/california-housing MAX_INFLIGHT=16
COPY requirements-container.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-container.txt \
    && python -m pip check \
    && groupadd --gid 10001 inference \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin inference
COPY app/ ./app/
COPY models/california-housing/model.safetensors models/california-housing/scaler.json models/california-housing/manifest.json models/california-housing/config.json models/california-housing/LICENSE models/california-housing/parity.json ./models/california-housing/
# Fail the build on corrupted model or failed numerical parity report.
RUN python -c 'import json; from app.model import HousingModel; m=HousingModel.load("models/california-housing"); assert json.load(open("models/california-housing/parity.json"))["passed"] is True; m.predict_usd([[8.33,41,6.98,1.02,322,2.56,37.88,-122.23]])'
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v2/health/ready', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "app.backend:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--http", "h11", "--no-access-log", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "15"]
