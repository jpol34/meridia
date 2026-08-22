from __future__ import annotations

import streamlit as st

from transitforge.dashboard import queries
from transitforge.dashboard.charts import evolution_chart
from transitforge.dashboard.data_sources import resolve_db_path
from transitforge.dashboard.theme import configure_page

configure_page("Evolution")
st.title("Evolution")
st.caption(
    "Best validation performance vs. generation. Dashed line = baseline (generation 0). Shaded band = 95% bootstrap CI over validation stars."
)

db_path = resolve_db_path()
if not db_path.exists():
    st.warning("No evolve.db found.")
    st.stop()


@st.cache_data(ttl=20)
def _load(db_path_str: str):
    return queries.load_generation_history(db_path_str)


gen_history = _load(str(db_path))
if gen_history.empty:
    st.info("No generations recorded yet.")
    st.stop()

st.altair_chart(evolution_chart(gen_history), use_container_width=True)
st.dataframe(gen_history, use_container_width=True, hide_index=True)
