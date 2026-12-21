FROM python:3.12.10-slim-bookworm

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv "$VIRTUAL_ENV"

COPY requirements.txt ./

# The worker imports Torch through the existing predictor. Use the CPU wheel.
RUN set -eu; \
    awk '/^(torch|numpy|pandas|scipy|lightgbm|requests|filelock|streamlit|altair)==/' \
        requirements.txt > /tmp/runtime-requirements.txt; \
    torch_requirement="$(grep '^torch==' /tmp/runtime-requirements.txt)"; \
    python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "$torch_requirement"; \
    python -m pip install --no-cache-dir -r /tmp/runtime-requirements.txt; \
    python -m pip check; \
    rm /tmp/runtime-requirements.txt

COPY src/ ./src/
COPY configs/marketscreener-trained.json ./configs/marketscreener-trained.json
COPY deployment/lightgbm/config.json deployment/lightgbm/FEATURE_COLS_FINAL.json \
     deployment/lightgbm/features_final.py deployment/lightgbm/lgb_12_final.txt ./deployment/lightgbm/

EXPOSE 8502
STOPSIGNAL SIGINT
CMD ["python", "-m", "src.service.worker"]
