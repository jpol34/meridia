"""Assert a `baseline_cache` seed DB (P2-2) contains exactly what a seed is allowed to contain.

Run in three places, deliberately:
  1. by `scripts/build_baseline_seed_asset.sh` before publishing,
  2. by `scripts/lib_read_only_assets.sh::download_seed_asset` before the downloaded DB is allowed
     anywhere near the run's cache dir,
  3. by hand, on a re-download after a seeded arm finishes, to confirm the slot was not written.

Three places because the failure this guards against is silent. A seed carrying `runs` /
`generations` / `candidates` rows makes `get_resumable_champion` fire, makes auto-carry-over fire,
and leaks `seen_source_hashes` across the A/B boundary -- and nothing downstream raises. The arm
completes, produces plausible numbers, and the contamination is only discoverable in the post-hoc
validity checks, after the compute and API spend are gone.

Exit 0 = admissible seed. Non-zero + a specific reason on stderr = do not use it.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

# The ONLY table allowed to be non-empty. Deliberately an allowlist rather than a denylist of
# `runs`/`generations`/`candidates`/...: a denylist fails OPEN, so a table added to the schema
# next month would sail through this check carrying whatever it carries. Under an allowlist a new
# table has to be explicitly admitted, which is the right default for a guard whose whole job is
# to keep run identity out of a cross-gate-reusable artifact.
ALLOWED_NONEMPTY_TABLES = frozenset({"baseline_cache"})


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }


def verify(db_path: Path, expected_scope_key: str | None = None) -> list[str]:
    """Returns a list of problems; empty means the seed is admissible."""
    problems: list[str] = []
    if not db_path.exists():
        return [f"{db_path} does not exist"]

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        present = _table_names(conn)

        for table in sorted(present - ALLOWED_NONEMPTY_TABLES):
            if table.startswith("sqlite_"):
                continue
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if count:
                problems.append(
                    f"{table} has {count} row(s); a seed must carry schema + one baseline_cache "
                    "row only (this is the full-DB-copy failure mode)"
                )

        if "baseline_cache" not in present:
            problems.append("baseline_cache table is missing entirely")
            return problems

        rows = conn.execute(
            "SELECT cache_key, dev_score, val_score, val_raw_rows FROM baseline_cache"
        ).fetchall()
        if len(rows) != 1:
            problems.append(
                f"baseline_cache has {len(rows)} rows; exactly 1 is expected. More than one is "
                "not obviously harmful, but it means this asset was not built by "
                "extract_baseline_cache.py and its provenance is unknown."
            )
        for row in rows:
            if row["dev_score"] is None:
                problems.append(
                    f"baseline_cache row {row['cache_key']} has dev_score=NULL -- would silently "
                    "zero the stage-2 dev gate in every consuming arm"
                )
            try:
                val_rows = json.loads(row["val_raw_rows"])
            except (TypeError, json.JSONDecodeError) as exc:
                problems.append(
                    f"baseline_cache row {row['cache_key']}: val_raw_rows unreadable ({exc})"
                )
                continue
            if not val_rows:
                problems.append(f"baseline_cache row {row['cache_key']} has no validation rows")
            if not any(r.get("case") == "control" for r in val_rows):
                problems.append(
                    f"baseline_cache row {row['cache_key']} has no control rows -- the F(q) "
                    "threshold rests on the control sample, so its absence is disqualifying"
                )
            if expected_scope_key is not None and row["cache_key"] != expected_scope_key:
                problems.append(
                    f"scope key mismatch: seed carries {row['cache_key']!r}, expected "
                    f"{expected_scope_key!r}. A seed for a different scope is simply never read "
                    "(harmless but useless) -- unless the mismatch means the wrong asset was "
                    "named, which is worth failing loudly over."
                )
    finally:
        conn.close()
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db_path", type=Path)
    parser.add_argument(
        "--expect-scope-key",
        default=None,
        help="fail if the seed's single baseline_cache row is not for this scope key",
    )
    args = parser.parse_args()

    problems = verify(args.db_path, args.expect_scope_key)
    if problems:
        print(f"[verify_baseline_seed] {args.db_path}: NOT ADMISSIBLE", file=sys.stderr)
        for problem in problems:
            print(f"[verify_baseline_seed]   - {problem}", file=sys.stderr)
        raise SystemExit(1)
    print(
        f"[verify_baseline_seed] {args.db_path}: OK (schema + one baseline_cache row, no run state)"
    )


if __name__ == "__main__":
    main()
