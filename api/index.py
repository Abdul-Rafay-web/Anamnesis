"""Vercel Python Serverless ASGI Entrypoint (`api/index.py`)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Sanitize accidental whitespace/quotes on pasted Vercel environment variables
for _k, _v in list(os.environ.items()):
    if _k.startswith("ANAMNESIS_"):
        os.environ[_k] = _v.strip().strip('"').strip("'")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

app: Any
try:
    from anamnesis.main import app as _real_app

    app = _real_app
except Exception as _boot_exc:
    from fastapi import FastAPI

    _err_type = type(_boot_exc).__name__
    _err_msg = str(_boot_exc)[:240]
    _diag_app = FastAPI(title="Anamnesis Boot Diagnostic")

    @_diag_app.api_route("/{path_name:path}", methods=["GET", "POST"])
    async def _boot_diagnostic(path_name: str) -> dict[str, str]:
        return {
            "status": "boot_error",
            "path": path_name,
            "error_type": _err_type,
            "detail": _err_msg,
        }

    app = _diag_app

__all__ = ["app"]
