"""Indgang for den pakkede Mac-app (PyInstaller)."""
import sys

from kropssprog.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
