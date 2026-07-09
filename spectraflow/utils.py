from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass

import psutil


@dataclass
class TimerResult:
    name: str
    seconds: float


def get_memory_mb() -> float:
    """
    Returns current Python process memory usage in MB.
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)


@contextmanager
def timer(name: str):
    """
    Simple timing helper.

    Usage:
        with timer("load cube"):
            ...
    """
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    print(f"[TIMER] {name}: {end - start:.3f} sec")