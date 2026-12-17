"""Indgang for den pakkede Mac-app (PyInstaller)."""
import multiprocessing
import sys

if __name__ == "__main__":
    # Nogle biblioteker (fx tqdm via talemodellen) starter hjælpeprocesser.
    # I en pakket app ville de ellers åbne et nyt Kropssprog-vindue og hænge.
    multiprocessing.freeze_support()
    from kropssprog.__main__ import main

    sys.exit(main())
