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
# deno bruges af yt-dlp til YouTube.
DENO=$(python3 -c "import deno; print(deno.find_deno_bin())")
python3 -m PyInstaller --noconfirm --clean --windowed --name Kropssprog \
  --osx-bundle-identifier dk.kropssprog.app \
  --collect-all mediapipe \
  --collect-data certifi \
  --add-data ".modeller:models" \
  --collect-submodules keyring \
  --hidden-import keyring.backends.macOS \
  --collect-all faster_whisper \
  --collect-all ctranslate2 \
  --collect-all onnxruntime \
  --collect-all av \
  --collect-all tokenizers \
  --collect-submodules yt_dlp \
  --collect-all yt_dlp_ejs \
  --collect-all imageio_ffmpeg \
  --add-binary "$DENO:bin" \
  scripts/launcher.py
echo "Færdig: dist/Kropssprog.app"
