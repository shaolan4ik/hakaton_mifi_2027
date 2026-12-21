#!/bin/sh
# Run from any directory; activation and chmod are not required with "sh".
set -eu
PROJECT_ROOT=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
cd "$PROJECT_ROOT"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
PORT=8502
REPLAY=false
CONFIG=configs/marketscreener-trained.json
while [ "$#" -gt 0 ]; do
    case "$1" in
        --replay) REPLAY=true; shift ;;
        --config)
            if [ "$#" -lt 2 ]; then echo "Missing value for --config" >&2; exit 2; fi
            CONFIG=$2; shift 2 ;;
        --port)
            if [ "$#" -lt 2 ]; then echo "Missing value for --port" >&2; exit 2; fi
            PORT=$2; shift 2 ;;
        -h|--help)
            echo "Usage: sh deployment/Show-Charts.sh [--replay] [--port 8502] [--config configs/marketscreener-trained.json]"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$PORT" in ''|*[!0-9]*) echo "Port must be a number from 1024 to 65535" >&2; exit 2 ;; esac
if [ "${#PORT}" -gt 5 ] || [ "$PORT" -lt 1024 ] || [ "$PORT" -gt 65535 ]; then
    echo "Port must be from 1024 to 65535" >&2; exit 2
fi
if [ ! -x "$PYTHON" ]; then
    echo "Create .venv with python3.12 -m venv .venv and install requirements.txt. See README.md." >&2
    exit 1
fi
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Open http://127.0.0.1:$PORT in your browser. Stop with Ctrl+C."
if [ "$REPLAY" = true ]; then
    exec "$PYTHON" -X utf8 -m streamlit run src/service/charts.py         --server.address 127.0.0.1 --server.port "$PORT" --server.headless true         --browser.gatherUsageStats false -- --config "$CONFIG" --replay
fi
exec "$PYTHON" -X utf8 -m streamlit run src/service/charts.py     --server.address 127.0.0.1 --server.port "$PORT" --server.headless true     --browser.gatherUsageStats false -- --config "$CONFIG"
