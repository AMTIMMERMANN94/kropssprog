"""Videokilder: lokale filer og links (YouTube m.fl. via yt-dlp)."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Callable, Optional

URL_RE = re.compile(r"^https?://", re.I)


def is_url(text: str) -> bool:
    return bool(URL_RE.match(text.strip()))


def url_key(url: str) -> str:
    return hashlib.sha1(url.strip().encode()).hexdigest()[:16]


def ffmpeg_exe() -> str:
    """ffmpeg følger med via imageio-ffmpeg, så brugeren ikke skal installere noget."""
    found = shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        if found:
            return found
        raise RuntimeError("ffmpeg mangler")


def deno_exe() -> Optional[str]:
    """JavaScript-motor, som yt-dlp skal bruge til YouTube."""
    base = getattr(sys, "_MEIPASS", None)
    if base:
        p = Path(base) / "bin" / "deno"
        if p.exists():
            return str(p)
    try:
        import deno
        return deno.find_deno_bin()
    except Exception:  # noqa: BLE001
        return shutil.which("deno")


class DownloadError(Exception):
    pass


def _friendly(msg: str) -> str:
    m = msg.lower()
    if "sign in to confirm" in m or "not a bot" in m:
        return ("YouTube vil have bekræftet, at du ikke er en robot, og afviste hentningen. "
                "Prøv igen om lidt, eller hent videoen som fil og åbn den i stedet.")
    if "private video" in m or "members-only" in m or "login" in m:
        return "Videoen er privat eller kræver login, så den kan ikke hentes. Vælg en offentlig video."
    if "unsupported url" in m:
        return "Linket understøttes ikke. Indsæt et link direkte til en video, fx https://www.youtube.com/watch?v=…"
    if "unable to download" in m or "urlopen" in m or "timed out" in m:
        return "Videoen kunne ikke hentes. Tjek internetforbindelsen og prøv igen."
    return f"Videoen kunne ikke hentes. Tjek at linket virker i din browser, og prøv igen. ({msg.strip()[:160]})"


def download_video(url: str, folder: Path, progress: Optional[Callable[[float], None]] = None,
                   max_height: int = 720) -> tuple[Path, str]:
    """Henter videoen fra et link til `folder/video.mp4`. Returnerer (sti, titel)."""
    import certifi
    import yt_dlp

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "video.mp4"
    title_file = folder / "titel.txt"
    if target.exists() and target.stat().st_size > 0:
        return target, title_file.read_text(encoding="utf-8") if title_file.exists() else url
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

    def hook(d):
        if progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                progress(min(d.get("downloaded_bytes", 0) / total, 1.0))

    opts = {
        "format": f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/b[height<={max_height}][ext=mp4]/bv*[height<={max_height}]+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(folder / "video.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "ffmpeg_location": ffmpeg_exe(),
    }
    d = deno_exe()
    if d:
        opts["js_runtimes"] = {"deno": {"path": d}}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url.strip(), download=True)
    except yt_dlp.utils.DownloadError as e:
        raise DownloadError(_friendly(str(e))) from e
    except Exception as e:  # noqa: BLE001
        raise DownloadError(_friendly(str(e))) from e
    if not target.exists():
        cands = sorted(folder.glob("video.*"), key=lambda p: p.stat().st_size, reverse=True)
        if not cands:
            raise DownloadError("Videoen blev ikke gemt. Prøv igen.")
        cands[0].rename(target)
    title = (info or {}).get("title") or url
    title_file.write_text(title, encoding="utf-8")
    return target, title
