from __future__ import annotations

import time
from dataclasses import dataclass

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


@dataclass
class RunStats:
    wall_seconds: float
    cpu_seconds: float
    peak_memory_mb: float | None


class Timer:
    """Context manager that records wall-clock, CPU time, and (if psutil is
    available) approximate peak RSS memory for the enclosed block."""

    def __enter__(self) -> "Timer":
        self._wall_start = time.perf_counter()
        self._cpu_start = time.process_time()
        self._process = psutil.Process() if _HAS_PSUTIL else None
        self.stats: RunStats | None = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        wall_seconds = time.perf_counter() - self._wall_start
        cpu_seconds = time.process_time() - self._cpu_start
        peak_memory_mb = None
        if self._process is not None:
            peak_memory_mb = self._process.memory_info().rss / (1024 * 1024)
        self.stats = RunStats(
            wall_seconds=wall_seconds,
            cpu_seconds=cpu_seconds,
            peak_memory_mb=peak_memory_mb,
        )
