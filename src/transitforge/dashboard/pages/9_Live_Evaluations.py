from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from transitforge.dashboard import queries
from transitforge.dashboard.data_sources import resolve_db_path
from transitforge.dashboard.theme import configure_page

configure_page("Live Evaluations")
st.title("Live Evaluations")
st.caption(
    "Per-(star, case, seed) evaluation events as a candidate's funnel run produces them -- "
    "near-real-time visibility into what stage1/2/3 is doing mid-run. Retained permanently in "
    "the database (not just this session's view)."
)

db_path = resolve_db_path()
if not db_path.exists():
    st.warning("No evolve.db found.")
    st.stop()

st_autorefresh(interval=4000, key="live_evaluations_autorefresh")

_MAX_DISPLAY_ROWS = 500

if "live_evaluations_last_id" not in st.session_state:
    st.session_state["live_evaluations_last_id"] = 0
if "live_evaluations_rows" not in st.session_state:
    st.session_state["live_evaluations_rows"] = pd.DataFrame()


@st.cache_data(ttl=3)
def _load_new(db_path_str: str, since_id: int) -> pd.DataFrame:
    return queries.load_recent_evaluation_events(db_path_str, since_id=since_id)


new_rows = _load_new(str(db_path), st.session_state["live_evaluations_last_id"])
if not new_rows.empty:
    st.session_state["live_evaluations_rows"] = pd.concat(
        [st.session_state["live_evaluations_rows"], new_rows], ignore_index=True
    ).tail(_MAX_DISPLAY_ROWS)
    st.session_state["live_evaluations_last_id"] = int(new_rows["id"].max())

display = st.session_state["live_evaluations_rows"]
if display.empty:
    st.info(
        "No evaluation events yet for the current run -- start an `evolve` invocation to see them here."
    )
    st.stop()

st.caption(
    f"Showing the last {len(display)} events (full history is retained in evolve.db regardless)."
)
st.dataframe(
    display[
        [
            "id",
            "generation",
            "candidate_id",
            "stage",
            "tic_id",
            "case_label",
            "seed",
            "status",
            "score",
            "elapsed_seconds",
            "created_at",
        ]
    ].sort_values("id", ascending=False),
    use_container_width=True,
    hide_index=True,
)
