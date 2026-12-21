#!/bin/sh
# Trained models on CPU, polling once per minute; asks for credentials locally.
set -eu
PROJECT_ROOT=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
cd "$PROJECT_ROOT"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "Create .venv and install requirements.txt. See README.md." >&2
    exit 1
fi
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -X utf8 -m src.service.worker --prompt-credentials "$@"
