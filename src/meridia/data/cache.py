from __future__ import annotations

import contextlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

_LOCK_POLL_SECONDS = 0.05
_LOCK_TIMEOUT_SECONDS = 30.0


class CacheManifestEntry(BaseModel):
    tic_id: str
    sector: int
    cadence: str
    pipeline: str
    file_id: str
    downloaded_at: datetime
    preprocessing_version: str | None = None
    local_path: str
    source_hash: str


class CacheManifest:
    """A JSON-backed manifest of cached light-curve downloads. Field names
    mirror what a future SQLite `light_curves` table will use."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.cache_dir / "manifest.json"
        self._lock_path = self.cache_dir / "manifest.json.lock"
        self._entries: list[CacheManifestEntry] = self._load()

    def _load(self) -> list[CacheManifestEntry]:
        if not self.manifest_path.exists():
            return []
        raw = json.loads(self.manifest_path.read_text())
        return [CacheManifestEntry.model_validate(item) for item in raw]

    def save(self) -> None:
        payload = [json.loads(entry.model_dump_json()) for entry in self._entries]
        self.manifest_path.write_text(json.dumps(payload, indent=2))

    def find(self, tic_id: str, sector: int) -> CacheManifestEntry | None:
        for entry in self._entries:
            if entry.tic_id == tic_id and entry.sector == sector:
                return entry
        return None

    @contextlib.contextmanager
    def _locked(self):
        """Cross-process advisory lock via exclusive file creation, so concurrent
        `add()` calls from separate `ProcessPoolExecutor` workers can't clobber each
        other's read-modify-write of manifest.json."""
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        fd = None
        while fd is None:
            try:
                fd = os.open(self._lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"timed out waiting for cache manifest lock at {self._lock_path}"
                    ) from exc
                time.sleep(_LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            os.close(fd)
            self._lock_path.unlink(missing_ok=True)

    def add(self, entry: CacheManifestEntry) -> None:
        with self._locked():
            self._entries = self._load()
            self._entries.append(entry)
            self.save()
