from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from transitforge.data.splits import SplitName, SplitRatios


class DatasetStarEntry(BaseModel):
    tic_id: str
    sector: int | None  # as configured
    resolved_sector: int | None = None  # what MAST actually returned, if status == "ok"
    split: SplitName | None  # None only when status == "failed"
    status: Literal["ok", "failed"]
    error: str | None = None
    cache_local_path: str | None = None


class DatasetManifest(BaseModel):
    """A dataset-level manifest: star list + split assignment + per-star download status.
    Distinct from `CacheManifest` (data/cache.py), which is the per-file MAST download cache
    keyed by (tic_id, sector). Stored at <cache_dir>/datasets/<dataset_name>.json."""

    dataset_name: str
    config_path: str
    seed: int
    split_ratios: SplitRatios
    created_at: datetime
    entries: list[DatasetStarEntry]

    def stars_in_split(self, *splits: SplitName) -> list[DatasetStarEntry]:
        wanted = set(splits)
        return [e for e in self.entries if e.status == "ok" and e.split in wanted]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> "DatasetManifest":
        return cls.model_validate(json.loads(Path(path).read_text()))
