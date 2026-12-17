#!/bin/bash
# Bygger dist/Kropssprog.app med PyInstaller. Kør på en Mac fra repoets rod.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -r requirements.txt pyinstaller
# Analysemodellerne pakkes med, så appen virker uden at hente noget.
mkdir -p .modeller
for u in pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task \
         face_landmarker/face_landmarker/float16/latest/face_landmarker.task; do
  f=".modeller/$(basename "$u")"
  [ -s "$f" ] || curl -sSfL -o "$f" "https://storage.googleapis.com/mediapipe-models/$u"
done
python3 -m PyInstaller --noconfirm --clean --windowed --name Kropssprog \
  --osx-bundle-identifier dk.kropssprog.app \
  --collect-all mediapipe \
  --collect-data certifi \
  --add-data ".modeller:models" \
  --collect-submodules keyring \
  --hidden-import keyring.backends.macOS \
  scripts/launcher.py
echo "Færdig: dist/Kropssprog.app"
