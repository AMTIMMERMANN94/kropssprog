"""Mapper og hentning af modelfiler."""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Optional

APP_NAME = "Kropssprog"

MODEL_URLS = {
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}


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


def ensure_models(progress: Optional[Callable[[str, float], None]] = None) -> dict[str, Path]:
    """Henter MediaPipe-modellerne første gang (ca. 13 MB i alt)."""
    paths: dict[str, Path] = {}
    for name, url in MODEL_URLS.items():
        target = models_dir() / name
        if not target.exists() or target.stat().st_size == 0:
            tmp = target.with_suffix(".download")
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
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
    return paths
