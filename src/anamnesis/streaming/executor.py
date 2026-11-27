"""CPU & asyncio event-loop isolation + native C++/OpenMP thread pinning (Safeguard #1).

Why this module is mandatory:
  1. Event-loop starvation: Python's `asyncio` runs all coroutines (including our 5-second
     Redis lease heartbeat) cooperatively on ONE OS thread. Running a 150 ms C++/spaCy/ONNX
     inference call directly inside an `async def` freezes the entire event loop so heartbeats
     miss their deadline and trigger false failovers!
  2. OpenMP thread storms: Libraries like PyTorch, ONNX Runtime, OpenBLAS, and NumPy default
     to spawning N threads equal to CPU cores. Four worker processes on an 8-core VM would
     spawn 32 competing threads, thrashing CPU caches via context-switching. Pinning
     `OMP_NUM_THREADS=1` and `ORT_INTRA_OP_NUM_THREADS=2` keeps tail latency predictable.
"""

from __future__ import annotations

import asyncio
import functools
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

PINNED_THREAD_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "ORT_INTRA_OP_NUM_THREADS": "2",
    "ORT_INTER_OP_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def pin_native_thread_limits(*, overwrite: bool = True) -> dict[str, str]:
    """Pin native C/C++/Rust math & ONNX thread environment variables."""
    applied: dict[str, str] = {}
    for key, value in PINNED_THREAD_ENV.items():
        if overwrite or key not in os.environ:
            os.environ[key] = value
        applied[key] = os.environ[key]
    return applied


class InferenceExecutor:
    """Bounded worker thread pool keeping CPU-bound NLP/ONNX off the asyncio event loop."""

    def __init__(
        self,
        *,
        max_workers: int = 2,
        thread_name_prefix: str = "anamnesis-nlp-cpu",
    ) -> None:
        if max_workers < 1:
            msg = f"max_workers must be >= 1, got {max_workers}"
            raise ValueError(msg)
        pin_native_thread_limits(overwrite=False)
        self._max_workers = max_workers
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix=thread_name_prefix,
        )
        self._closed = False

    @property
    def max_workers(self) -> int:
        return self._max_workers

    async def run_cpu(self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Execute a synchronous CPU-bound callable on the dedicated worker pool."""
        if self._closed:
            msg = "InferenceExecutor is already shut down"
            raise RuntimeError(msg)
        loop = asyncio.get_running_loop()
        bound = functools.partial(fn, *args, **kwargs)
        return await loop.run_in_executor(self._pool, bound)

    def shutdown(self, *, wait: bool = True) -> None:
        """Cleanly drain and close worker threads."""
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=wait)
