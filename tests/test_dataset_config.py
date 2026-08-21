from __future__ import annotations

import pytest
from pydantic import ValidationError

from transitforge.data.dataset_config import load_dataset_config

YAML_OK = """
name: smoke
description: test dataset
stars:
  - tic_id: "1"
    sector: 5
  - tic_id: "2"
    sector: null
"""

YAML_MISSING_STARS = """
name: smoke
"""


def test_load_dataset_config_round_trip(tmp_path):
    path = tmp_path / "dataset.yaml"
    path.write_text(YAML_OK)

    config = load_dataset_config(path)

    assert config.name == "smoke"
    assert len(config.stars) == 2
    assert config.stars[0].tic_id == "1"
    assert config.stars[0].sector == 5
    assert config.stars[1].sector is None


def test_load_dataset_config_missing_required_field_raises(tmp_path):
    path = tmp_path / "dataset.yaml"
    path.write_text(YAML_MISSING_STARS)

    with pytest.raises(ValidationError):
        load_dataset_config(path)
