#!/bin/bash
# Dobbeltklik for at starte Kropssprog. Første gang installeres alt automatisk (tager et par minutter).
cd "$(dirname "$0")" || exit 1

PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  osascript -e 'display dialog "Kropssprog kræver Python 3.10 eller nyere. Hent det fra python.org og prøv igen." buttons {"OK"} with icon caution' >/dev/null
  open "https://www.python.org/downloads/macos/"
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "Opretter Python-miljø…"
  "$PY" -m venv .venv || exit 1
fi
STAMP=".venv/.krav-$(shasum requirements.txt | cut -c1-12)"
if [ ! -f "$STAMP" ]; then
  echo "Installerer komponenter (kun første gang)…"
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt || { echo "Installationen fejlede."; read -r -p "Tryk Enter for at lukke"; exit 1; }
  touch "$STAMP"
fi
exec .venv/bin/python -m kropssprog "$@"
