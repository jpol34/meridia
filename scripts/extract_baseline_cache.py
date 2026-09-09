"""Extract a `baseline_cache`-ONLY seed DB from a completed run's `evolve.db` (P2-2).

The generation-0 BLS baseline pass costs ~7 minutes per arm and recomputes a value that is
deterministic for a given scope. The baseline's scope key is
`manifest_hash:seed:funnel_config_hash` -- note what is NOT in it: the prompting config, i.e. the
usual A/B lever. So one baseline is reusable across every gate sharing the same dataset, `--seed`
and `configs/funnel.yaml`, not merely across the two arms of one gate.

**The seed is a `baseline_cache` row and a schema, and nothing else.** A full DB copy is
explicitly inadmissible as a seed: it would carry `runs`, `generations` and `candidates` rows,
which make `get_resumable_champion` fire, make auto-carry-over fire, and leak
`seen_source_hashes` across the A/B boundary -- contaminating an arm in ways only discoverable
post-hoc, after it has been paid for. This script therefore builds a FRESH database from
`init_schema()` and copies exactly one row into it, rather than copying a DB and deleting things
(delete-based construction fails open: a table added later is silently carried).

Why the validity checks still hold with a seeded baseline, each verified against the code rather
than assumed:
  * `Archive: 1 cluster(s)` -- the archive is seeded FROM baseline rows every run, so empty
    `candidates`/`archive_entries` still yields exactly one cluster.
  * No resumed champion -- `get_resumable_champion` queries `generations`/`runs`, both empty here.
  * No auto-carry-over -- gated on `most_recent_different_scope_run`, which reads `runs`, empty
    here (and gate runs pass `--no-carry-over` anyway).
  * The protocol doc's own determinism statement: both arms would compute this identical baseline.

Run inside a Railway container against a completed arm's DB, so the frozen float values come from
the same image the consuming arms run. `scripts/run_evolve_job.sh` never uploads to the seed slot;
publishing is `scripts/build_baseline_seed_asset.sh`'s job and consumption is read-only.

Usage:
    python scripts/extract_baseline_cache.py <source-db> <scope-key> <out-db>
    python scripts/extract_baseline_cache.py <source-db> --list
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from meridia.evolution.store import EvolutionStore


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_db", type=Path)
    parser.add_argument("scope_key", nargs="?", default=None, help="manifest_hash:seed:funnel_hash")
    parser.add_argument("out_db", nargs="?", type=Path, default=None)
    parser.add_argument(
        "--list",
        action="store_true",
        help="list the baseline_cache scope keys present in source_db and exit",
    )
    return parser.parse_args()


def _connect_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def main() -> None:
    args = _parse_args()
    if not args.source_db.exists():
        raise SystemExit(f"ABORT: {args.source_db} does not exist")

    src = _connect_readonly(args.source_db)
    try:
        rows = src.execute(
            "SELECT cache_key, manifest_hash, seed, funnel_config_hash, dev_score, val_score, "
            "val_raw_rows, created_at FROM baseline_cache"
        ).fetchall()
    finally:
        src.close()

    if args.list or args.scope_key is None:
        for row in rows:
            n_rows = row["val_raw_rows"].count('"tic_id"')
            print(
                f"{row['cache_key']}  dev_score={row['dev_score']} val_score={row['val_score']} "
                f"val_rows~{n_rows} created_at={row['created_at']}"
            )
        if args.scope_key is None and not args.list:
            raise SystemExit("ABORT: a scope_key and out_db are required unless --list is given")
        return

    if args.out_db is None:
        raise SystemExit("ABORT: out_db is required")

    matching = [r for r in rows if r["cache_key"] == args.scope_key]
    if not matching:
        available = ", ".join(r["cache_key"] for r in rows) or "(none)"
        raise SystemExit(
            f"ABORT: no baseline_cache row for scope key {args.scope_key!r}. Available: {available}"
        )
    row = matching[0]

    # A partial baseline row is a known hazard: a cached row with dev_score=None, hit later by
    # `evolve`, silently zeroes the stage-2 dev gate. ensure_baseline_rows refuses to write one;
    # refuse to ship one too.
    if row["dev_score"] is None:
        raise SystemExit(
            "ABORT: the matching baseline_cache row has dev_score=NULL. Seeding with it would "
            "silently zero the stage-2 dev gate in every consuming arm."
        )
    if not row["val_raw_rows"] or row["val_raw_rows"] == "[]":
        raise SystemExit("ABORT: the matching baseline_cache row has no validation rows")

    if args.out_db.exists():
        raise SystemExit(f"ABORT: {args.out_db} already exists -- refusing to overwrite")
    args.out_db.parent.mkdir(parents=True, exist_ok=True)

    # Fresh schema, then exactly one INSERT. Never a copy-then-delete.
    store = EvolutionStore(args.out_db)
    store.init_schema()
    store.close()

    dst = sqlite3.connect(args.out_db)
    try:
        dst.execute(
            "INSERT INTO baseline_cache (cache_key, manifest_hash, seed, funnel_config_hash, "
            "dev_score, val_score, val_raw_rows, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row["cache_key"],
                row["manifest_hash"],
                row["seed"],
                row["funnel_config_hash"],
                row["dev_score"],
                row["val_score"],
                row["val_raw_rows"],
                row["created_at"],
            ),
        )
        dst.commit()
        # WAL checkpoint before this file is tarred: a downloaded DB carrying a stale WAL that is
        # then replayed is real corruption, and run_evolve_job.sh's matching rm -f only defends
        # against a WAL that ships alongside, not one that should have been folded in.
        dst.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        dst.close()

    print(f"WROTE {args.out_db}")
    print(f"SCOPE_KEY {row['cache_key']}")
    print(f"DEV_SCORE {row['dev_score']}")
    print(f"VAL_SCORE {row['val_score']}")
    print("Now verify it with scripts/verify_baseline_seed.py before publishing.", file=sys.stderr)


if __name__ == "__main__":
    main()
