from __future__ import annotations

import streamlit as st

from meridia.dashboard import queries
from meridia.dashboard.charts import performance_by_difficulty_chart
from meridia.dashboard.data_sources import resolve_db_path
from meridia.dashboard.theme import configure_page
from meridia.evaluation.completeness_regimes import BENCHMARK_REGIME_CAVEAT_SHORT

configure_page("Performance by Difficulty")
st.title("Performance by Difficulty")
st.caption(
    "Each generation's champion recall vs. injected transit depth (Rp/Rs) -- easy/moderate/weak."
)
st.caption(BENCHMARK_REGIME_CAVEAT_SHORT)

db_path = resolve_db_path()
if not db_path.exists():
    st.warning("No evolve.db found.")
    st.stop()


@st.cache_data(ttl=5)
def _load(db_path_str: str):
    return queries.load_champion_recall_by_case(db_path_str)


df = _load(str(db_path))
if df.empty:
    st.info("No champion recall-by-case data recorded yet.")
    st.stop()

st.altair_chart(performance_by_difficulty_chart(df), use_container_width=True)
st.dataframe(df, use_container_width=True, hide_index=True)
