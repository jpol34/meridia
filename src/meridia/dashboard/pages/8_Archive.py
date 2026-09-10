from __future__ import annotations

import itertools

import pandas as pd
import streamlit as st

from meridia.dashboard import queries
from meridia.dashboard.data_sources import resolve_db_path
from meridia.dashboard.theme import configure_page
from meridia.evaluation.completeness_regimes import BENCHMARK_REGIME_CAVEAT_SHORT
from meridia.evolution.fitness import hamming_distance

configure_page("Archive")
st.title("Behavioral Archive")
st.caption(
    "Signature-clustered archive driving parent selection: one row per behavioral cluster, "
    "fitness F(q) = recall at matched false-positive rate. Cluster count vs. candidate count "
    "and the Hamming histogram are the duplicate-rate / fragmentation monitors from the plan."
)
st.caption(BENCHMARK_REGIME_CAVEAT_SHORT)

db_path = resolve_db_path()
if not db_path.exists():
    st.warning("No evolve.db found.")
    st.stop()


@st.cache_data(ttl=5)
def _load(db_path_str: str) -> pd.DataFrame:
    return queries.load_archive(db_path_str)


archive = _load(str(db_path))
if archive.empty:
    st.info(
        "No archive yet -- populated by the first `evolve` run under the archive-selection redesign."
    )
    st.stop()

for scope_key, scoped in archive.groupby("scope_key", sort=False):
    st.subheader(
        f"Scope `{scope_key[:16]}...`" if len(str(scope_key)) > 16 else f"Scope `{scope_key}`"
    )

    active = scoped[scoped["status"] != "evicted"]
    display = active.copy()
    display["representative"] = display.apply(
        lambda row: (
            "BLS baseline"
            if pd.isna(row["candidate_id"])
            else f"reference (candidate {int(row['candidate_id'])})"
            if row["status"] == "reference"
            else f"candidate {int(row['candidate_id'])}"
        ),
        axis=1,
    )
    display["idea"] = display["hypothesis"].map(
        lambda h: (h or "").strip().splitlines()[0][:120] if isinstance(h, str) and h else ""
    )
    st.dataframe(
        display[
            [
                "representative",
                "status",
                "fitness",
                "recall_weak",
                "recall_moderate",
                "threshold",
                "q",
                "source_len",
                "inserted_generation",
                "idea",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    signatures = [s for s in active["signature"].tolist() if isinstance(s, str)]
    if len(signatures) >= 2:
        distances = [
            hamming_distance(a, b)
            for a, b in itertools.combinations(signatures, 2)
            if len(a) == len(b)
        ]
        if distances:
            st.caption(
                "Pairwise Hamming distances between active cluster signatures "
                "(many 1-2 bit pairs = fragmentation; see the plan's pre-agreed fallback)."
            )
            st.bar_chart(pd.Series(distances).value_counts().sort_index())

    selected = st.selectbox(
        "Cluster membership",
        options=signatures,
        format_func=lambda s: f"{s[:24]}...",
        key=f"members-{scope_key}",
    )
    if selected:
        members = queries.load_archive_members(str(db_path), selected)
        if members.empty:
            st.caption("No candidate rows carry this signature (baseline-only cluster).")
        else:
            st.dataframe(members, use_container_width=True, hide_index=True)
