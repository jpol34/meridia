"""Phase 5.5-F's offline calibration replay: measure `far_real` across the archived population.

WHY THIS EXISTS (read before changing anything here). Phase 5.5-F folds a held-out real-noise
false-alarm term into `fitness()`, the function that drives selection every generation. That term
can only be as good as its `far_cap`, and picking a cap by feel risks either of two failures:
too high and it creates no real pressure (a relabelled version of the bug it is meant to fix),
too low and it zeroes most of the archive at once, destroying the search's gradient. So the cap
was calibrated against the ACTUAL distribution of `far_real` over every candidate the project has
ever evaluated, measured before a single line of the live wiring was written.

The decision statistic is `z`: the fraction of currently-F>0 archived candidates that would land
at F'=0 under a given cap. Phase 5.5-F's preregistered rule:

    z <= 0.25          -> proceed as designed
    0.25 < z <= 0.50   -> proceed, AND add a far_real tie-break to sampleable()'s sort key,
                          because the penalty now creates a zero region large enough that
                          breaking those ties by signature hash would randomize selection
                          among the penalized entries
    z > 0.50           -> do NOT ship far_cap=0.50; recalibrate to the 75th percentile of the
                          observed far_real distribution and re-check
    z == 1.0           -> STOP. The population structurally cannot pass a real-noise bar at all,
                          which is itself a finding for Phase 5.5-D rather than something to
                          paper over with a looser cap.

READ-ONLY against the archive DB. This script never writes to, deletes from, or migrates
`.cache/meridia/experiments/evolve.db` -- it opens it `mode=ro&immutable=1`.

Cost: ~278 candidates x 40 evaluations. Budget hours, not minutes.

Usage (from the repo root, with the venv active):
    python scripts/replay_real_far_calibration.py prepare   # build the 40 flux realizations
    python scripts/replay_real_far_calibration.py replay    # run every candidate (resumable)
    python scripts/replay_real_far_calibration.py analyze   # far_real distribution + z
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
import threading
import time as time_module
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.download import download_light_curve
from meridia.data.splits import SplitName
from meridia.evaluation.controls import real_far_realization_seeds
from meridia.evaluation.reliability_transforms import real_far_realizations
from meridia.preprocessing.clean import clean_light_curve
from meridia.sandbox.runner import run_candidate_in_sandbox

CACHE = Path.home() / "projects" / "meridia" / ".cache" / "meridia"
OUT_DIR = Path("build") / "real_far_calibration"
RUN_SEED = 42
K_STARS = 20
Q = 0.10
TIMEOUT_S = 20.0  # configs/funnel.yaml::per_star_timeout_seconds
N_WORKERS = 8

_write_lock = threading.Lock()
_progress = {"done": 0, "t0": 0.0}


def _hash64(*parts) -> int:
    """Matches evolution/funnel.py::_hash64 (and archive.py's) exactly."""
    return int.from_bytes(hashlib.sha256(repr(parts).encode("utf-8")).digest()[:8], "big")


def _real_far_stars(manifest, run_seed: int, k: int):
    """Mirrors evolution/funnel.py::real_far_stars. Duplicated here rather than imported so this
    script measures the SELECTION RULE as specified, independently of the implementation it is
    calibrating -- if the two ever disagree, tests/test_funnel.py's determinism test catches it."""
    dev = sorted(manifest.stars_in_split(SplitName.DEV), key=lambda e: e.tic_id)
    if k >= len(dev):
        return dev
    rng = np.random.default_rng(_hash64(run_seed, "real_far"))
    return [dev[int(i)] for i in sorted(rng.choice(len(dev), size=k, replace=False))]


def _db():
    return sqlite3.connect(
        f"file:{(CACHE / 'experiments' / 'evolve.db').as_posix()}?mode=ro&immutable=1", uri=True
    )


# ------------------------------------------------------------------ prepare


def prepare() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = DatasetManifest.load(CACHE / "datasets" / "smoke.json")
    seeds = real_far_realization_seeds(RUN_SEED)
    stars = _real_far_stars(manifest, RUN_SEED, K_STARS)
    print(f"dev stars in manifest: {len(manifest.stars_in_split(SplitName.DEV))}")
    print(f"selected {len(stars)}: {[e.tic_id for e in stars]}")

    arrays: dict[str, np.ndarray] = {}
    meta = []
    for entry in stars:
        lc, _ = download_light_curve(
            entry.tic_id, CACHE, sector=entry.resolved_sector or entry.sector
        )
        time_arr, flux_arr, flux_err, _report = clean_light_curve(lc)
        for i, label in enumerate(("inverted", "inverted_scrambled")):
            flux = real_far_realizations(
                time_arr, flux_arr, entry.tic_id, seeds[i], warn_identity=False
            )[label]
            key = f"{entry.tic_id}|{label}"
            arrays[f"{key}|time"] = time_arr
            arrays[f"{key}|flux"] = flux
            arrays[f"{key}|ferr"] = flux_err if flux_err is not None else np.array([], dtype=float)
            meta.append({"tic_id": entry.tic_id, "label": label, "seed": seeds[i]})
        print(f"  {entry.tic_id}: n={time_arr.size}")

    np.savez(OUT_DIR / "flux.npz", **arrays)
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(meta)} realizations to {OUT_DIR}")


# ------------------------------------------------------------------- replay


def _load_battery():
    npz = np.load(OUT_DIR / "flux.npz")
    meta = json.loads((OUT_DIR / "meta.json").read_text(encoding="utf-8"))
    battery = []
    for m in meta:
        key = f"{m['tic_id']}|{m['label']}"
        ferr = npz[f"{key}|ferr"]
        battery.append(
            {
                "tic_id": m["tic_id"],
                "label": m["label"],
                "time": npz[f"{key}|time"],
                "flux": npz[f"{key}|flux"],
                "flux_err": ferr if ferr.size else None,
            }
        )
    return battery


def _load_candidates():
    con = _db()
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT cm.candidate_id, cm.fitness, cm.stage3_raw_rows, c.source_code "
        "FROM candidate_metrics cm JOIN candidates c ON c.id = cm.candidate_id "
        "WHERE cm.stage = 'stage3' AND cm.stage3_raw_rows IS NOT NULL "
        "AND c.source_code IS NOT NULL ORDER BY cm.candidate_id"
    ).fetchall()
    con.close()

    out = []
    for r in rows:
        d = dict(r)
        # REPLAY FIDELITY: 164 of the 278 archived candidates predate the transitforge -> meridia
        # package rename and import `transitforge.detectors.base`, which is unresolvable in the
        # current tree. Replaying them verbatim scores every one as a 100% crash -- an artifact
        # of the rename, NOT of the detector's behavior on real noise, which would wildly inflate
        # the measured far_real distribution and corrupt the calibration. The rename was a pure
        # package move (verified: `transitforge.detectors.base` is the ONLY archived reference),
        # so rewriting the prefix reproduces what the candidate actually did when it was scored.
        d["renamed"] = "transitforge" in (d["source_code"] or "")
        if d["renamed"]:
            d["source_code"] = d["source_code"].replace("transitforge.", "meridia.")
        out.append(d)
    return out


def _run_one(task):
    cand_id, source, item, out_path = task
    started = time_module.perf_counter()
    try:
        res = run_candidate_in_sandbox(
            source,
            item["time"],
            item["flux"],
            item["flux_err"],
            timeout_seconds=TIMEOUT_S,
            tmp_dir_root=CACHE / "sandbox_tmp",
        )
        dr = res.detection_result
        top = dr.candidates[0].score if (dr and dr.candidates) else None
        crashed = res.error is not None or res.timed_out or res.memory_killed
        error = res.error
    except Exception as exc:  # noqa: BLE001 -- a harness failure is still a failed evaluation
        top, crashed, error = None, True, f"{type(exc).__name__}: {exc}"

    record = {
        "candidate_id": cand_id,
        "tic_id": item["tic_id"],
        "label": item["label"],
        "top_score": None if top is None else float(top),
        "crashed": bool(crashed),
        "error": (error or "")[:200] or None,
        "elapsed": round(time_module.perf_counter() - started, 3),
    }
    with _write_lock:
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        _progress["done"] += 1
        if _progress["done"] % 100 == 0:
            mins = (time_module.perf_counter() - _progress["t0"]) / 60.0
            print(f"  {_progress['done']} evals, {mins:.1f} min elapsed", flush=True)


def replay() -> None:
    out_path = OUT_DIR / "scores.jsonl"
    battery = _load_battery()
    candidates = _load_candidates()

    # Resumable: an interrupted run is re-startable without redoing completed work.
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add((r["candidate_id"], r["tic_id"], r["label"]))

    tasks = [
        (c["candidate_id"], c["source_code"], item, out_path)
        for c in candidates
        for item in battery
        if (c["candidate_id"], item["tic_id"], item["label"]) not in done
    ]
    print(
        f"candidates={len(candidates)} battery={len(battery)} "
        f"already_done={len(done)} to_run={len(tasks)}",
        flush=True,
    )

    _progress["t0"] = time_module.perf_counter()
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        list(ex.map(_run_one, tasks))
    print(f"DONE in {(time_module.perf_counter() - _progress['t0']) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ analyze


def _control_scores(rows):
    return [
        float(r["top_score"]) if r["top_score"] is not None else -math.inf
        for r in rows
        if r.get("case") == "control"
    ]


def _tau_quantile(rows, q):
    """main's matched_fpr_threshold: (1-q) quantile, method='higher', paired with `>=`."""
    s = _control_scores(rows)
    if not s:
        return None
    return float(np.quantile(np.asarray(s, dtype=float), 1.0 - q, method="higher"))


def _tau_exact(rows, q):
    """Phase 5.5-A2's exact bound: sorted_desc[floor(q*n)], paired with a strict `>`."""
    s = _control_scores(rows)
    if not s:
        return None
    arr = np.where(np.isnan(np.asarray(s, dtype=float)), np.inf, np.asarray(s, dtype=float))
    k = min(int(math.floor(q * arr.size)), arr.size - 1)
    return float(np.sort(arr)[::-1][max(k, 0)])


def _recall_fitness(rows, tau, strict):
    out = []
    for case in ("weak", "moderate"):
        case_rows = [r for r in rows if r.get("case") == case]
        if not case_rows:
            continue
        n = 0
        for r in case_rows:
            if r.get("status") not in ("exact", "harmonic") or r.get("top_score") is None:
                continue
            score = float(r["top_score"])
            if (score > tau) if strict else (score >= tau):
                n += 1
        out.append(n / len(case_rows))
    return sum(out) / len(out) if out else None


def _far_penalty(far, q, cap):
    if cap <= q:
        return 1.0 if far <= q else 0.0
    return float(min(1.0, max(0.0, (cap - far) / (cap - q))))


def analyze() -> None:
    scores = defaultdict(list)
    for line in (OUT_DIR / "scores.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            scores[r["candidate_id"]].append(r)

    con = _db()
    con.row_factory = sqlite3.Row
    meta = {
        r["candidate_id"]: r
        for r in con.execute(
            "SELECT cm.candidate_id, cm.fitness, cm.stage3_raw_rows FROM candidate_metrics cm "
            "JOIN candidates c ON c.id = cm.candidate_id WHERE cm.stage = 'stage3' "
            "AND cm.stage3_raw_rows IS NOT NULL AND c.source_code IS NOT NULL"
        )
    }
    con.close()

    # Reported under BOTH threshold conventions: far_real's comparator is required to match
    # `fitness._row_recovered`'s, and Phase 5.5-A2 (PR #99) changes exactly that. If the two
    # columns disagree, the calibration is A2-dependent and the rebase needs re-checking.
    for name, tau_fn, strict in (
        ("main (quantile tau, >=)", _tau_quantile, False),
        ("5.5-A2 (exact bound, >)", _tau_exact, True),
    ):
        results = []
        incomplete = 0
        for cid, m in meta.items():
            battery_rows = scores.get(cid, [])
            if len(battery_rows) < 2 * K_STARS:
                incomplete += 1
                continue
            rows = json.loads(m["stage3_raw_rows"])
            tau = tau_fn(rows, Q)
            if tau is None:
                continue
            f_recall = _recall_fitness(rows, tau, strict)
            if f_recall is None:
                continue
            alarms = sum(
                1
                for r in battery_rows
                if r["crashed"]
                or (
                    r["top_score"] is not None
                    and ((r["top_score"] > tau) if strict else (r["top_score"] >= tau))
                )
            )
            results.append(
                {
                    "candidate_id": cid,
                    "f_recall": f_recall,
                    "far_real": alarms / len(battery_rows),
                    "n_crashed": sum(1 for r in battery_rows if r["crashed"]),
                }
            )

        print(f"\n{'=' * 78}\nCONVENTION: {name}\n{'=' * 78}")
        print(f"scored: {len(results)}   (incomplete replay, skipped: {incomplete})")
        if not results:
            continue
        fars = np.array([r["far_real"] for r in results])
        print(
            f"far_real  min={fars.min():.3f}  p25={np.percentile(fars, 25):.3f}  "
            f"median={np.median(fars):.3f}  p75={np.percentile(fars, 75):.3f}  "
            f"max={fars.max():.3f}  mean={fars.mean():.3f}"
        )
        print(f"  far_real == 1.0 : {int((fars == 1.0).sum())}")
        print(f"  far_real <= q   : {int((fars <= Q).sum())}")
        print(f"  crashed on all  : {sum(1 for r in results if r['n_crashed'] == 2 * K_STARS)}")

        positive = [r for r in results if r["f_recall"] > 0]
        print(f"\ncurrently-F>0 candidates (the z denominator): {len(positive)}")
        for cap in (0.50, float(np.percentile(fars, 75))):
            zeroed = sum(1 for r in positive if _far_penalty(r["far_real"], Q, cap) == 0.0)
            z = zeroed / len(positive) if positive else float("nan")
            verdict = (
                "proceed as designed"
                if z <= 0.25
                else "proceed WITH the sampleable() far_real tie-break"
                if z <= 0.50
                else "DO NOT SHIP this cap -- recalibrate"
                if z < 1.0
                else "STOP -- abandon 5.5-F, write up the finding"
            )
            print(f"  far_cap={cap:.4f} -> z = {zeroed}/{len(positive)} = {z:.4f}  [{verdict}]")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    {"prepare": prepare, "replay": replay, "analyze": analyze}[command]()
