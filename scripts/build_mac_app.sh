#!/bin/bash
# Bygger dist/Kropssprog.app med PyInstaller. Kør på en Mac fra repoets rod.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -r requirements.txt pyinstaller
python3 -m PyInstaller --noconfirm --clean --windowed --name Kropssprog \
  --osx-bundle-identifier dk.kropssprog.app \
  --collect-all mediapipe \
  --collect-submodules keyring \
  --hidden-import keyring.backends.macOS \
  scripts/launcher.py
echo "Færdig: dist/Kropssprog.app"
