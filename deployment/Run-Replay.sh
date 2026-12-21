#!/bin/sh
# Trained-model inference on saved fixtures only; no network or training.
set -eu
PROJECT_ROOT=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
cd "$PROJECT_ROOT"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "Create .venv and install the inference dependencies from README.md." >&2
    exit 1
fi
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -X utf8 -m src.service.worker --replay     --fixture fixtures/marketscreener/response_001.json     --fixture fixtures/marketscreener/response_002.json "$@"
