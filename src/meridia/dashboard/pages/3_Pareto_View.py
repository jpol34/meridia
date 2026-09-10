from __future__ import annotations

import streamlit as st

from meridia.dashboard import queries
from meridia.dashboard.charts import pareto_chart
from meridia.dashboard.data_sources import resolve_db_path
from meridia.dashboard.theme import configure_page
from meridia.evaluation.completeness_regimes import BENCHMARK_REGIME_CAVEAT_SHORT

configure_page("Pareto View")
st.title("Pareto View")
st.caption(
    "Detection performance (UNTHRESHOLDED legacy recall_score) vs. total runtime/compute, per "
    "candidate. Selection now runs on the threshold-matched F(q) -- see the Archive page; this "
    "view is kept for continuity with pre-redesign history. " + BENCHMARK_REGIME_CAVEAT_SHORT
)

db_path = resolve_db_path()
if not db_path.exists():
    st.warning("No evolve.db found.")
    st.stop()


@st.cache_data(ttl=5)
def _load(db_path_str: str):
    return queries.load_candidates(db_path_str)


candidates = _load(str(db_path))
if candidates.empty or candidates["last_recall_score"].isna().all():
    st.info("No scored candidates yet.")
    st.stop()

st.altair_chart(pareto_chart(candidates), use_container_width=True)
st.dataframe(
    candidates[
        ["id", "generation", "status", "last_stage", "last_recall_score", "total_runtime_seconds"]
    ],
    use_container_width=True,
    hide_index=True,
)
