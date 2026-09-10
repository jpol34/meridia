"""Phase 5.5-A offline replay: measures the false-positive rate of `evolution/property_checks.py`'s
three checks (constant-score, time-shift, determinism) against every candidate already sitting in
the live archive DB, BEFORE `configs/property_checks.yaml` is flipped on for real. A stage1 property
violation is a hard rejection before a candidate ever reaches stage3 -- flipping the flag blind
would silently discard legitimate candidates if any of the three checks turns out to have a real
false-positive rate against actual LLM-generated candidate code.

Fully offline: reads `candidates.source_code` from `--db` (default `.cache/meridia/experiments/
evolve.db`, opened `mode=ro` -- see `dashboard/queries.py::_connect` for the same read-only-URI
pattern) and runs each candidate's real detector code through the REAL out-of-process sandbox
(`sandbox/runner.py::run_candidate_in_sandbox`, via `evolution/funnel.py`'s `_run_stage` +
`_run_property_probes` -- the exact same code path `meridia evolve` uses once the flag is on) against
purely SYNTHETIC, locally-generated light curves. Only the three data-layer calls that would
otherwise hit MAST/disk-cache (`download_light_curve`, `clean_light_curve`, `sample_base_params`)
are monkeypatched to synthetic equivalents, mirroring `tests/test_funnel.py::_patch_data_layer` /
`tests/conftest.py::make_synthetic_light_curve` byte-for-byte. No MAST download, no LLM API call,
no network access of any kind -- the sandboxed candidate process itself only ever receives the
in-memory numpy arrays this script constructs.

Calls `_run_stage`/`_run_property_probes` directly (not the full `run_funnel`) so a candidate that
passes all three checks doesn't also pay for stage2/stage3 evaluation this script has no use for --
only stage1 + the two property-probe sandbox calls are needed to reach a verdict for every check.

Usage:
    .venv/Scripts/python.exe scripts/replay_property_checks.py
    .venv/Scripts/python.exe scripts/replay_property_checks.py --db path/to/evolve.db --limit 20
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.evaluation.benchmark import DEFAULT_CASES
from meridia.evolution import funnel as fn_module
from meridia.evolution.funnel import FunnelConfig, _PreparedStarCache, _run_stage
from meridia.evolution.property_checks import PropertyCheckConfig
from meridia.injection.inject import InjectionParams
from meridia.preprocessing.clean import CleaningReport
from meridia.sandbox.pool import _InlineSandboxPool
from meridia.sandbox.runner import run_candidate_in_sandbox

DEFAULT_DB = Path(".cache/meridia/experiments/evolve.db")
_SEED = 42
_N_DEV_STARS = 3
_PER_STAR_TIMEOUT_SECONDS = 20.0
# Stage1 (3 dev stars x 3 injected cases = 9 items) + up to 2 property probes = up to 11
# out-of-process sandbox subprocess calls per candidate; each item is independent (its own
# subprocess), so within-candidate concurrency is safe and is the main lever on total replay
# wall time (each subprocess pays ~5s of interpreter/numpy/scipy/astropy import overhead).
# Left as-is by the dynamic CPU-scaling change: an offline replay script, not part of an
# `evolve` run's fan-out.
_CONCURRENCY = min(8, os.cpu_count() or 4)

# Import-compat shim: this repo was renamed `transitforge` -> `meridia` mid-archive (see
# `.cache/meridia/evolve.db.pre-meridia-rename-backup-*`), so a real fraction of archived
# candidates (195/328 as of this script's authorship) import `transitforge.detectors.base` etc,
# which no longer exists in this checkout's installed package. Without this shim those candidates
# would spuriously "crash" at stage1 on an import error that has nothing to do with the property
# checks this script measures, undercounting how many real candidates the checks are exercised
# against. Aliases every `transitforge.X` import to the real `meridia.X` module via a meta-path
# finder, written to a throwaway temp package directory and added to the sandbox subprocess's
# PYTHONPATH for the lifetime of this script's run -- never touches the repo or the installed venv.
_LEGACY_IMPORT_SHIM_SOURCE = """\
import importlib
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec


class _AliasLoader(Loader):
    def __init__(self, real_name):
        self.real_name = real_name

    def create_module(self, spec):
        return importlib.import_module(self.real_name)

    def exec_module(self, module):
        pass


class _AliasFinder(MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "transitforge" or name.startswith("transitforge."):
            real_name = "meridia" + name[len("transitforge"):]
            return ModuleSpec(name, _AliasLoader(real_name))
        return None


sys.meta_path.insert(0, _AliasFinder())
"""


def _install_legacy_import_shim() -> None:
    shim_root = Path(tempfile.mkdtemp(prefix="meridia_replay_shim_"))
    pkg_dir = shim_root / "transitforge"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text(_LEGACY_IMPORT_SHIM_SOURCE, encoding="utf-8")
    existing = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = f"{shim_root}{os.pathsep}{existing}" if existing else str(shim_root)


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _make_synthetic_light_curve(offset_days: float = 0.0, noise_seed: int = 1234):
    """Byte-for-byte the same generator as `tests/conftest.py::make_synthetic_light_curve` --
    purely local, no network, deterministic given `noise_seed`."""
    rng = np.random.default_rng(noise_seed)
    t = offset_days + np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)
    flux = np.ones_like(t) + rng.normal(0.0, 0.0005, size=t.size)
    flux_err = np.full_like(t, 0.0005)
    return t, flux, flux_err


def _install_synthetic_data_layer() -> None:
    """Monkeypatches `evolution/funnel.py`'s three data-layer entry points to synthetic,
    no-network equivalents -- same three names `tests/test_funnel.py::_patch_data_layer`
    monkeypatches per-test via pytest's `monkeypatch` fixture; this script isn't running under
    pytest, so the module attributes are reassigned directly (process is short-lived and
    single-purpose, so there's nothing to restore)."""

    def fake_download(tic_id, cache_dir, sector=None):
        return tic_id, None

    def fake_clean(lc_tic_id, sigma=5.0):
        t, flux, flux_err = _make_synthetic_light_curve(
            offset_days=0.0, noise_seed=hash(lc_tic_id) % 1000
        )
        return (
            t,
            flux,
            flux_err,
            CleaningReport(
                version="1.0.0",
                n_points_in=len(t),
                n_points_out=len(t),
                n_nan_removed=0,
                n_sigma_clipped=0,
                normalization="median",
            ),
        )

    def fake_sample_base_params(tic_id, t, seed):
        return InjectionParams(
            period_days=3.5,
            rp_rs=0.1,
            t0_btjd=float(t[0]) + 0.5,
            inclination_deg=89.0,
            a_rs=10.0,
            seed=seed,
        )

    fn_module.download_light_curve = fake_download
    fn_module.clean_light_curve = fake_clean
    fn_module.sample_base_params = fake_sample_base_params


def _synthetic_manifest() -> DatasetManifest:
    dev_ids = [f"replay_dev_{i}" for i in range(_N_DEV_STARS)]
    entries = [
        DatasetStarEntry(tic_id=tic, sector=1, resolved_sector=1, split=SplitName.DEV, status="ok")
        for tic in dev_ids
    ]
    return DatasetManifest(
        dataset_name="property_check_replay",
        config_path="configs/property_checks.yaml",
        seed=_SEED,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )


@dataclass
class ReplayVerdict:
    candidate_id: int
    generation: int
    stage0_rejected: bool
    stage1_crashed: bool
    crash_error: str | None
    violation_kinds: list[str]


def _replay_one(candidate_id: int, generation: int, source_code: str) -> ReplayVerdict:
    funnel_config = FunnelConfig(stage1_n_dev_stars=_N_DEV_STARS)
    property_config = PropertyCheckConfig(
        enabled=True,
        constant_score_enabled=True,
        time_shift_enabled=True,
        determinism_enabled=True,
    )
    manifest = _synthetic_manifest()
    dev_stars = manifest.stars_in_split(SplitName.DEV)
    stage1_stars = dev_stars[: funnel_config.stage1_n_dev_stars]
    pre_stage3_cases = tuple(c for c in DEFAULT_CASES if c.rp_rs is not None)
    star_cache = _PreparedStarCache()

    with _InlineSandboxPool(
        source_code, _CONCURRENCY, sandbox_fn=run_candidate_in_sandbox, tmp_dir_root=None
    ) as pool:
        stage1_outcome = _run_stage(
            source_code,
            stage1_stars,
            None,
            _SEED,
            funnel_config,
            600.0,
            star_cache,
            cases=pre_stage3_cases,
            pool=pool,
            stage_name="stage1",
        )
        if stage1_outcome.crashed:
            return ReplayVerdict(
                candidate_id, generation, False, True, stage1_outcome.crash_error, []
            )

        violations, _elapsed = fn_module._run_property_probes(
            pool,
            star_cache,
            None,
            _SEED,
            stage1_stars,
            pre_stage3_cases,
            funnel_config,
            property_config,
            stage1_outcome.rows,
            600.0,
        )
    return ReplayVerdict(candidate_id, generation, False, False, None, [v.kind for v in violations])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument(
        "--limit", type=int, default=None, help="Replay only the first N candidates"
    )
    args = parser.parse_args()

    if not args.db.exists():
        print(f"error: {args.db} does not exist", file=sys.stderr)
        return 1

    conn = _connect_ro(args.db)
    try:
        rows = conn.execute(
            "SELECT id, generation, source_code FROM candidates "
            "WHERE source_code IS NOT NULL ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    if args.limit is not None:
        rows = rows[: args.limit]

    _install_synthetic_data_layer()
    _install_legacy_import_shim()

    by_check: dict[str, list[int]] = {
        "constant_score": [],
        "time_shift_variance": [],
        "nondeterministic": [],
    }
    stage1_crashed: list[int] = []
    errors: list[tuple[int, str]] = []

    t_start = time.time()
    for i, row in enumerate(rows):
        cid, gen, source = row["id"], row["generation"], row["source_code"]
        try:
            verdict = _replay_one(cid, gen, source)
        except Exception as exc:  # noqa: BLE001 -- replay must never abort on one bad candidate
            errors.append((cid, repr(exc)))
            continue
        if verdict.stage1_crashed:
            stage1_crashed.append(cid)
        for kind in verdict.violation_kinds:
            by_check.setdefault(kind, []).append(cid)
        if (i + 1) % 20 == 0 or (i + 1) == len(rows):
            elapsed = time.time() - t_start
            print(
                f"...{i + 1}/{len(rows)} replayed ({elapsed:.0f}s elapsed)",
                file=sys.stderr,
            )

    n = len(rows)
    print()
    print(f"Replayed {n} candidates from {args.db}")
    print(f"stage1 crashed (excluded from property-check verdicts): {len(stage1_crashed)}")
    if stage1_crashed:
        print(f"  ids: {stage1_crashed}")
    if errors:
        print(f"replay harness errors (excluded): {len(errors)}")
        for cid, exc in errors[:10]:
            print(f"  candidate {cid}: {exc}")
    print()
    for kind, ids in by_check.items():
        pct = (100.0 * len(ids) / n) if n else 0.0
        print(f"{kind}: {len(ids)}/{n} ({pct:.1f}%) would be rejected")
        if ids:
            print(f"  ids: {ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
