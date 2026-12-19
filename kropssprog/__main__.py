"""Start appen:  python -m kropssprog  [videofil]

`--selftest VIDEO` kører en analyse uden vindue og afslutter (bruges til automatisk test af Mac-bygget).
"""
import os
import sys
from pathlib import Path


def _certs() -> None:
    # Den pakkede app kender ikke macOS' certifikater; brug certifi til alle HTTPS-forbindelser.
    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    except Exception:  # noqa: BLE001
        pass


def selftest(video: str, whisper: str | None = None) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from . import paths
    import numpy as np

    from .analysis.features import compute_signals, detect_events
    from .analysis.pipeline import analyze_video
    from .analysis.summary import describe_rules, summarize
    from .ui.main_window import MainWindow

    app = QApplication([sys.argv[0]])
    win = MainWindow()
    win.close()
    models = paths.ensure_models()
    print("Modeller:", {k: str(v) for k, v in models.items()})
    if getattr(sys, "frozen", False) and paths.bundled_models_dir() is None:
        print("FEJL: modellerne er ikke pakket med i appen")
        return 1
    if getattr(sys, "frozen", False) and not models.get(paths.FACE_ID_MODEL):
        print("FEJL: ansigtsgenkendelsen (SFace) er ikke pakket med i appen")
        return 1
    if getattr(sys, "frozen", False) and not models.get("enet_b0_8_best_vgaf.onnx"):
        print("FEJL: ansigtsudtryksmodellen er ikke pakket med i appen")
        return 1
    if getattr(sys, "frozen", False) and not (paths.bundled_models_dir() / "blaze_face_short_range.tflite").is_file():
        print("FEJL: ansigtsdetektoren (kontrol af ansigter uden krop) er ikke pakket med i appen")
        return 1
    a = analyze_video(Path(video), models["pose_landmarker_full.task"], models["face_landmarker.task"],
                      embed_model=models["mobilenet_v3_large.tflite"],
                      face_id_model=models.get(paths.FACE_ID_MODEL),
                      expr_model=models.get("enet_b0_8_best_vgaf.onnx"),
                      face_check_model=models.get("blaze_face_short_range.tflite"))
    print("Ansigtsgenkendelse:", "SFace" if models.get(paths.FACE_ID_MODEL) else "generel", flush=True)
    print(f"Personer fundet: {len(a.persons)}", flush=True)
    has_expr = any(np.isfinite(p.expr).any() for p in a.persons.values())
    print("Ansigtsudtryksmodel:", "aktiv" if has_expr else "ingen data", flush=True)
    if a.persons and models.get("enet_b0_8_best_vgaf.onnx") and not has_expr:
        print("FEJL: ansigtsudtryksmodellen gav ingen resultater")
        return 1
    if whisper:
        from .analysis.audio import analyze_audio
        from .sources import ffmpeg_exe
        print("Starter lydanalyse …", flush=True)
        last = [""]

        def prog(msg: str, f: float) -> None:
            if msg != last[0]:
                last[0] = msg
                print(f"  {msg}", flush=True)

        au = analyze_audio(Path(video), a, ffmpeg_exe(), whisper, paths.app_support_dir() / "whisper", prog)
        print(f"Tale: sprog={au.language} segmenter={len(au.segments)} note={au.note!r}")
        for seg in au.segments[:5]:
            print(f"  {seg.start:.1f}-{seg.end:.1f} taler={seg.speaker} {seg.text} ({seg.pitch_hz} Hz, {seg.words_per_min} ord/min)")
        if not au.segments:
            return 2
    for pid, p in a.persons.items():
        sig = compute_signals(p, a.times, a.width / a.height)
        s = summarize(sig, detect_events(sig), 0, a.duration)
        print(f"--- Person {pid} ---")
        print(describe_rules(s)[:600])
    del app
    return 0 if a.persons else 1


def main() -> int:
    _certs()
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        return selftest(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)

    from PySide6.QtWidgets import QApplication

    from .ui import theme
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Kropssprog")
    app.setOrganizationName("Kropssprog")
    theme.apply(app)
    win = MainWindow()
    win.show()
    args = [a for a in sys.argv[1:] if not a.startswith("-psn")]
    if args and (Path(args[0]).is_file() or args[0].startswith("http")):
        win.load_clip(args[0])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
