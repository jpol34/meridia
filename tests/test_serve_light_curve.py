from __future__ import annotations

import numpy as np
import pytest

from transitforge.data.download import DownloadError
from transitforge.serve import light_curve as light_curve_module
from transitforge.serve.light_curve import get_light_curve


class _FakeCacheEntry:
    sector = 7


def test_get_light_curve_returns_json_serializable_arrays(tmp_path, monkeypatch):
    def _fake_download(tic_id, cache_dir, sector=None):
        assert tic_id == "123"
        return "SENTINEL_LC", _FakeCacheEntry()

    def _fake_clean(lc, sigma=5.0):
        assert lc == "SENTINEL_LC"
        time_arr = np.array([0.0, 1.0, 2.0])
        flux_arr = np.array([1.0, 0.99, 1.0])
        return time_arr, flux_arr, np.array([0.001, 0.001, 0.001]), None

    monkeypatch.setattr(light_curve_module, "download_light_curve", _fake_download)
    monkeypatch.setattr(light_curve_module, "clean_light_curve", _fake_clean)

    result = get_light_curve(tmp_path, "123")

    assert result["tic_id"] == "123"
    assert result["sector"] == 7
    assert result["time"] == [0.0, 1.0, 2.0]
    assert result["flux"] == pytest.approx([1.0, 0.99, 1.0])
    # Must be plain lists (JSON-serializable), not numpy arrays.
    assert isinstance(result["time"], list)
    assert isinstance(result["flux"], list)


def test_get_light_curve_propagates_download_error(tmp_path, monkeypatch):
    def _fake_download(tic_id, cache_dir, sector=None):
        raise DownloadError("MAST search failed")

    monkeypatch.setattr(light_curve_module, "download_light_curve", _fake_download)

    with pytest.raises(DownloadError):
        get_light_curve(tmp_path, "123")
