from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from transitforge.dashboard.snapshot import start_background_refresh


def main() -> None:
    """Container entrypoint: optionally start the live-DB snapshot refresher (see
    `snapshot.py` / Phase 3a's spike), then run the Streamlit app in the foreground.

    `TRANSITFORGE_DASHBOARD_LIVE_DB` / `TRANSITFORGE_DASHBOARD_SNAPSHOT_DB` are only set
    in the containerized (docker-compose) setup -- running natively on the host, neither
    is set and `queries.py` reads the live `evolve.db` directly (same-host WAL concurrent
    reads are safe; it's specifically the Docker bind-mount boundary that isn't).
    """
    live_db = os.environ.get("TRANSITFORGE_DASHBOARD_LIVE_DB")
    snapshot_db = os.environ.get("TRANSITFORGE_DASHBOARD_SNAPSHOT_DB")
    if live_db and snapshot_db:
        start_background_refresh(Path(live_db), Path(snapshot_db), interval_seconds=15.0)

    app_path = Path(__file__).parent / "app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.address=0.0.0.0"],
        check=True,
    )


if __name__ == "__main__":
    main()
