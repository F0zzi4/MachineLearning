#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "[1/3] Creazione ambiente virtuale .venv..."
  python3 -m venv .venv
fi

if ! .venv/bin/python -c "import numpy, pandas, sklearn, matplotlib, seaborn, requests, joblib" 2>/dev/null; then
  echo "[2/3] Installazione dipendenze da requirements.txt..."
  .venv/bin/python -m pip install -r requirements.txt
else
  echo "[2/3] Dipendenze già installate."
fi

echo "[3/3] Avvio interfaccia web AG News..."
exec .venv/bin/python -m src.app "$@"
