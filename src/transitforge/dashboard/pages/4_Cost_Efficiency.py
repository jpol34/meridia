from __future__ import annotations

import streamlit as st

from transitforge.dashboard import queries
from transitforge.dashboard.charts import cost_efficiency_chart
from transitforge.dashboard.data_sources import resolve_db_path
from transitforge.dashboard.theme import configure_page

configure_page("Cost Efficiency")
st.title("Cost Efficiency")
st.caption(
    "Champion improvement vs. cumulative detector evaluations, elapsed compute, and estimated external (LLM) spend."
)

db_path = resolve_db_path()
if not db_path.exists():
    st.warning("No evolve.db found.")
    st.stop()


@st.cache_data(ttl=20)
def _load(db_path_str: str):
    return queries.load_cost_efficiency(db_path_str)


df = _load(str(db_path))
if df.empty:
    st.info("No generations recorded yet.")
    st.stop()

col1, col2, col3 = st.columns(3)
with col1:
    st.altair_chart(
        cost_efficiency_chart(df, "cumulative_evaluations", "Cumulative evaluations"),
        use_container_width=True,
    )
with col2:
    st.altair_chart(
        cost_efficiency_chart(df, "cumulative_runtime_seconds", "Cumulative detector runtime (s)"),
        use_container_width=True,
    )
with col3:
    st.altair_chart(
        cost_efficiency_chart(df, "cumulative_cost_usd", "Cumulative LLM spend ($)"),
        use_container_width=True,
    )

st.dataframe(
    df[
        [
            "generation",
            "champion_recall_score",
            "cumulative_evaluations",
            "cumulative_runtime_seconds",
            "cumulative_cost_usd",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)
