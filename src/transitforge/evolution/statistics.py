from __future__ import annotations

import numpy as np
import pandas as pd

from transitforge.evaluation.baseline_benchmark import recall_by_case
from transitforge.evolution.funnel import recall_score_from_recall_by_case


def bootstrap_recall_ci(
    rows: list[dict],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float] | None:
    """(1-alpha) percentile bootstrap CI for recall_score, resampling over unique `tic_id`s --
    NOT over individual (tic_id, seed, case) rows. Stars are the independent sampling unit: a
    star contributes multiple correlated rows (several seeds x several cases), and resampling
    those rows directly would be pseudo-replication, understating the true CI width. Each
    resample draws `n_stars` tic_ids with replacement, keeps every row belonging to each drawn
    star (so a star drawn twice contributes all its rows twice), and recomputes
    `recall_score_from_recall_by_case` on the resampled set -- reusing the exact same scoring
    definition used everywhere else, not a duplicated one.

    Returns None if there are fewer than 2 unique stars (no meaningful resampling possible)."""
    if not rows:
        return None

    df = pd.DataFrame(rows)
    tic_ids = df["tic_id"].unique()
    if len(tic_ids) < 2:
        return None

    rng = np.random.default_rng(seed)
    by_star = {tic_id: group for tic_id, group in df.groupby("tic_id", sort=False)}

    scores = []
    for _ in range(n_resamples):
        drawn = rng.choice(tic_ids, size=len(tic_ids), replace=True)
        resampled = pd.concat([by_star[tic_id] for tic_id in drawn], ignore_index=True)
        scores.append(recall_score_from_recall_by_case(recall_by_case(resampled)))

    lower = float(np.percentile(scores, 100 * (alpha / 2)))
    upper = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return lower, upper
