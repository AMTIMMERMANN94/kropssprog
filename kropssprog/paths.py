"""Mapper og hentning af modelfiler."""
from __future__ import annotations

import os
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Optional

APP_NAME = "Kropssprog"

MODEL_URLS = {
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "enet_b0_8_best_vgaf.onnx": "https://raw.githubusercontent.com/av-savchenko/face-emotion-recognition/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx",
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
    "mobilenet_v3_large.tflite": "https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_large/float32/latest/mobilenet_v3_large.tflite",
}

# Ansigtsgenkendelse (OpenCV Zoo, Apache 2.0). Følger med Mac-appen; mangler den,
# bruges et svagere fingeraftryk i stedet, så den er ikke påkrævet.
FACE_ID_MODEL = "face_recognition_sface_2021dec.onnx"
FACE_ID_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
               "face_recognition_sface_2021dec.onnx")
FACE_ID_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"


def app_support_dir() -> Path:
    """~/Library/Application Support/Kropssprog på Mac, ellers ~/.kropssprog."""
    override = os.environ.get("KROPSSPROG_HOME")
    if override:
        base = Path(override)
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path.home() / ".kropssprog"
    base.mkdir(parents=True, exist_ok=True)
    return base


def models_dir() -> Path:
    d = app_support_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def analyses_dir() -> Path:
    d = app_support_dir() / "analyser"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bundled_models_dir() -> Path | None:
    """Modeller, der er pakket med i Mac-appen (PyInstaller lægger dem i sys._MEIPASS)."""
    base = getattr(sys, "_MEIPASS", None)
    if base and (Path(base) / "models").is_dir():
        return Path(base) / "models"
    return None


def _ssl_context() -> ssl.SSLContext:
    # Den pakkede app har ikke adgang til macOS' certifikater, så certifi's liste bruges.
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


def ensure_models(progress: Optional[Callable[[str, float], None]] = None) -> dict[str, Path]:
    """Finder MediaPipe-modellerne: medfølgende i appen, ellers hentes de første gang (ca. 13 MB)."""
    paths: dict[str, Path] = {}
    bundled = bundled_models_dir()
    for name, url in MODEL_URLS.items():
        if bundled and (bundled / name).is_file():
            paths[name] = bundled / name
            continue
        target = models_dir() / name
        if not target.exists() or target.stat().st_size == 0:
            tmp = target.with_suffix(".download")
            with urllib.request.urlopen(url, timeout=60, context=_ssl_context()) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if progress and total:
                        progress(name, done / total)
            tmp.replace(target)
        paths[name] = target
    fid = face_id_model()
    if fid is not None:
        paths[FACE_ID_MODEL] = fid
    return paths


def face_id_model() -> Optional[Path]:
    """SFace-modellen: medfølgende, allerede hentet, eller hentes nu. None hvis den ikke kan skaffes."""
    import hashlib

    bundled = bundled_models_dir()
    if bundled and (bundled / FACE_ID_MODEL).is_file():
        return bundled / FACE_ID_MODEL
    target = models_dir() / FACE_ID_MODEL
    if target.is_file():
        return target
    try:
        with urllib.request.urlopen(FACE_ID_URL, timeout=60, context=_ssl_context()) as resp:
            data = resp.read()
        if hashlib.sha256(data).hexdigest() != FACE_ID_SHA256:
            return None
        tmp = target.with_suffix(".download")
        tmp.write_bytes(data)
        tmp.replace(target)
        return target
    except Exception:  # noqa: BLE001 - genkendelse er valgfri
        return None
