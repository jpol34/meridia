from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel


class StarConfig(BaseModel):
    tic_id: str
    sector: int | None = None


class DatasetConfig(BaseModel):
    """A curated, reproducible star list for a named dataset (e.g. "smoke"). Schema is
    dataset-size-agnostic -- the same shape serves the future ~200-500 star "default" dataset."""

    name: str
    description: str | None = None
    stars: list[StarConfig]


def load_dataset_config(path: Path) -> DatasetConfig:
    raw = yaml.safe_load(Path(path).read_text())
    return DatasetConfig.model_validate(raw)
