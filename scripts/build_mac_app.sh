#!/bin/bash
# Bygger dist/Kropssprog.app med PyInstaller. Kør på en Mac fra repoets rod.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -r requirements.txt pyinstaller
# Analysemodellerne pakkes med, så appen virker uden at hente noget.
mkdir -p .modeller
for u in pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task \
         face_landmarker/face_landmarker/float16/latest/face_landmarker.task \
         image_embedder/mobilenet_v3_large/float32/latest/mobilenet_v3_large.tflite \
         face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite; do
  f=".modeller/$(basename "$u")"
  [ -s "$f" ] || curl -sSfL -o "$f" "https://storage.googleapis.com/mediapipe-models/$u"
done
# Ansigtsgenkendelse (SFace, OpenCV Zoo, Apache 2.0), kontrolleret med checksum.
SF=.modeller/face_recognition_sface_2021dec.onnx
[ -s "$SF" ] || curl -sSfL -o "$SF" https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
echo "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  $SF" | shasum -a 256 -c
# Ansigtsudtryksmodel (HSEmotion, Apache 2.0)
EX=.modeller/enet_b0_8_best_vgaf.onnx
[ -s "$EX" ] || curl -sSfL -o "$EX" https://raw.githubusercontent.com/av-savchenko/face-emotion-recognition/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx
echo "fa07e841fd06c7a67ee651ea4e6e4a3a2bb5695f47b37a7da50492526f59c898  $EX" | shasum -a 256 -c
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
