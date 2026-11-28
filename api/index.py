"""Vercel Python Serverless ASGI Entrypoint (`api/index.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from anamnesis.main import app  # noqa: E402

__all__ = ["app"]
