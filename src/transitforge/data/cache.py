from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel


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

    def add(self, entry: CacheManifestEntry) -> None:
        self._entries.append(entry)
        self.save()
