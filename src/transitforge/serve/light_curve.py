"""On-demand light-curve fetch for `transitforge serve`'s live particle-viewer PoC. Deliberately
a separate module from `queries.py` (which is pure read-only SQLite) -- this wraps
`data.download.download_light_curve`/`preprocessing.clean.clean_light_curve`, a completely
different dependency shape (lightkurve/MAST, not sqlite3), and is called only when a viewer
clicks a specific star, not streamed per event."""

from __future__ import annotations

from pathlib import Path

from transitforge.data.download import download_light_curve
from transitforge.preprocessing.clean import clean_light_curve


def get_light_curve(cache_dir: Path, tic_id: str, sector: int | None = None) -> dict:
    """Fetch (from local cache, or MAST on a cold miss) and clean the light curve for `tic_id`,
    returning a JSON-serializable `{tic_id, sector, time, flux}`. Raises `DownloadError`/
    `NoDataFoundError` on failure -- the caller (serve/app.py's route) maps those to an HTTP
    error response."""
    lc, cache_entry = download_light_curve(tic_id, cache_dir, sector=sector)
    time_arr, flux_arr, _flux_err, _report = clean_light_curve(lc)
    return {
        "tic_id": tic_id,
        "sector": cache_entry.sector,
        "time": time_arr.tolist(),
        "flux": flux_arr.tolist(),
    }
