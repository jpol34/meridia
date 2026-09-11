"""One-off backfill for `evaluation_events.injected_rp_rs`/`true_period_days`, added by the
per-evaluation idempotent resume migration (see `evolution/store.py`). Pre-migration rows have
these NULL -- `EvolutionStore.get_completed_evaluation_rows` treats a NULL `true_period_days` on
an injected (non-control) case as "not resumable" and falls back to a live re-run for just that
item, which is safe but means historical orphans (candidates crashed before this feature shipped)
can't be resumed at the per-evaluation level until backfilled.

Both fields are pure functions of inputs the row already has, EXCEPT the star's resolved sector,
which `evaluation_events` never stored -- this script needs the ORIGINAL dataset manifest to
recover that. `injected_rp_rs` is a trivial lookup (`case.rp_rs` from `DEFAULT_CASES`, keyed by
the row's `case_label`) -- no light-curve access needed. `true_period_days` requires re-deriving
`sample_base_params(tic_id, time_arr, seed)` exactly as `_PreparedStarCache.get_or_prepare_case_flux`
does live (the row's own `seed` column IS the injection seed used for that work item -- see
funnel.py's `_run_stage`), so this re-downloads/re-cleans each affected star's light curve (cached
locally per tic_id/sector within one run of this script to avoid redundant I/O across rows).

CAUTION -- injection/sampling.py::INJECTION_SCHEME_VERSION: `sample_base_params`'s period draw is
still the first RNG call for a given (tic_id, seed) and this script only reads `period_days` off
the result, so this backfill remains correct across a scheme-version bump IF AND ONLY IF the
sampler's accept/reject (resample) behavior for a given period draw hasn't changed in a way that
shifts which attempt's period ultimately gets accepted -- e.g. the v1 -> v2 (2026-09) change added
new rejection conditions (duration bounds now also checked against the eccentricity-dependent
duration, using both extreme benchmark rp_rs cases rather than one), so re-running this script
against orphaned rows created under the OLD sampler with the NEW module installed can silently
compute a DIFFERENT period than what was actually injected for that historical row. Do not run
this script against pre-scheme-v2 orphaned rows with post-scheme-v2 code installed; if that's ever
needed, pin/vendor the sampler logic that was live when those rows were created rather than trusting
whatever `injection/sampling.py` currently contains.

The v2 -> v3 (2026-09) bump is a STRICTLY WORSE case for this same hazard: unlike v1 -> v2, it
changes the period draw ITSELF -- the bounds widened from the buggy `[2,10]` to the corrected
`[0.5,15]` days and the draw switched from pure-uniform to deterministic stratified sampling. Every
period this script would recompute for a pre-v3 row using the v3 sampler is drawn from a completely
different distribution than what was actually injected, so this is not a "mismatched metadata"
risk like v1 -> v2 -- it would silently substitute a WRONG period value, not just a period computed
under slightly different rejection conditions. Never run this script against pre-v3 orphaned rows
with post-v3 code installed.

`recovered_period_days` is deliberately left NULL by this backfill -- it's the actual detector
output from the ORIGINAL sandboxed run, which is genuinely unrecoverable after the fact (nothing
else about it is deterministic/reconstructible), and it has no downstream consumer beyond display
(classify_recovery's `status`, already stored, is what scoring/promotion actually reads).

Usage:
    .venv/Scripts/python.exe scripts/backfill_evaluation_event_periods.py \\
        --db-path .cache/meridia/experiments/evolve.db \\
        --dataset-manifest .cache/meridia/datasets/smoke.json \\
        --cache-dir .cache/meridia

Safe to re-run: only touches rows still NULL for a non-control case, so an interrupted or repeated
run just resumes/no-ops on what's already been filled in. Read-only with respect to every table
except `evaluation_events`'s new columns.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.download import download_light_curve
from meridia.evaluation.benchmark import DEFAULT_CASES
from meridia.injection.sampling import sample_base_params
from meridia.preprocessing.clean import clean_light_curve


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = DatasetManifest.load(args.dataset_manifest)
    entries_by_tic = {e.tic_id: e for e in manifest.entries}
    rp_rs_by_case = {c.label: c.rp_rs for c in DEFAULT_CASES if c.rp_rs is not None}

    conn = sqlite3.connect(args.db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, tic_id, case_label, seed FROM evaluation_events "
        "WHERE case_label != 'control' AND true_period_days IS NULL"
    ).fetchall()
    print(f"{len(rows)} row(s) need backfilling")

    time_arr_cache: dict[tuple[str, int | None], object] = {}
    n_filled = 0
    n_skipped_unknown_star = 0
    n_skipped_unknown_case = 0
    n_skipped_download_error = 0

    for row in rows:
        rp_rs = rp_rs_by_case.get(row["case_label"])
        if rp_rs is None:
            n_skipped_unknown_case += 1
            continue

        entry = entries_by_tic.get(row["tic_id"])
        if entry is None:
            n_skipped_unknown_star += 1
            continue

        cache_key = (entry.tic_id, entry.resolved_sector)
        time_arr = time_arr_cache.get(cache_key)
        if time_arr is None:
            try:
                lc, _cache_entry = download_light_curve(
                    entry.tic_id, args.cache_dir, sector=entry.resolved_sector or entry.sector
                )
                time_arr, _flux, _flux_err, _report = clean_light_curve(lc)
            except Exception as exc:  # noqa: BLE001 -- best-effort backfill, never fatal
                print(f"  skipping {entry.tic_id}: {exc}")
                n_skipped_download_error += 1
                time_arr_cache[cache_key] = False  # remember the failure, don't retry every row
                continue
            time_arr_cache[cache_key] = time_arr
        elif time_arr is False:
            n_skipped_download_error += 1
            continue

        base_params = sample_base_params(row["tic_id"], time_arr, row["seed"])
        conn.execute(
            "UPDATE evaluation_events SET injected_rp_rs = ?, true_period_days = ? WHERE id = ?",
            (rp_rs, base_params.period_days, row["id"]),
        )
        n_filled += 1

    conn.commit()
    conn.close()
    print(
        f"Filled {n_filled}; skipped {n_skipped_unknown_star} (star not in manifest), "
        f"{n_skipped_unknown_case} (unknown case_label), "
        f"{n_skipped_download_error} (download/clean error)"
    )


if __name__ == "__main__":
    main()
