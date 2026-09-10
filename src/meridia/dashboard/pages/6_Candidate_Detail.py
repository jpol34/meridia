from __future__ import annotations

import difflib

import streamlit as st

from meridia.dashboard import queries
from meridia.dashboard.data_sources import resolve_db_path
from meridia.dashboard.theme import configure_page, format_pct, format_seconds, format_usd
from meridia.evaluation.completeness_regimes import BENCHMARK_REGIME_CAVEAT_SHORT

configure_page("Candidate Detail")
st.title("Candidate Detail")

db_path = resolve_db_path()
if not db_path.exists():
    st.warning("No evolve.db found.")
    st.stop()


@st.cache_data(ttl=5)
def _load_candidates(db_path_str: str):
    return queries.load_candidates(db_path_str)


candidates = _load_candidates(str(db_path))
if candidates.empty:
    st.info("No candidates recorded yet.")
    st.stop()

candidate_id = st.selectbox(
    "Candidate", options=list(candidates["id"]), format_func=lambda i: f"#{i}"
)


@st.cache_data(ttl=5)
def _load_detail(db_path_str: str, candidate_id: int):
    return queries.load_candidate_detail(db_path_str, candidate_id)


@st.cache_data(ttl=5)
def _load_detail_or_none(db_path_str: str, candidate_id):
    return (
        queries.load_candidate_detail(db_path_str, candidate_id)
        if candidate_id is not None
        else None
    )


detail = _load_detail(str(db_path), candidate_id)
if detail is None:
    st.error("Candidate not found.")
    st.stop()

st.subheader(f"Candidate #{detail['id']} — generation {detail['generation']} — {detail['status']}")

col1, col2, col3 = st.columns(3)
col1.metric("Total LLM cost", format_usd(detail["total_cost_usd"]))
col2.metric("LLM calls", len(detail["llm_calls"]))
col3.metric(
    "Parent (champion at proposal time)",
    detail["parent_id"] if detail["parent_id"] is not None else "baseline",
)

st.markdown("**Hypothesis**")
st.write(detail["hypothesis"] or "_(none -- llm_invalid_output)_")

if detail["raw_response_text"]:
    with st.expander("Raw LLM response (unparseable)"):
        st.code(detail["raw_response_text"])

tab_source, tab_diff, tab_metrics = st.tabs(["Source", "Diff vs. parent", "Metrics"])

with tab_source:
    st.code(detail["source_code"] or "", language="python")

with tab_diff:
    if detail["parent_id"] is None or detail["source_code"] is None:
        st.info("No parent candidate to diff against.")
    else:
        parent_detail = _load_detail_or_none(str(db_path), detail["parent_id"])
        if parent_detail is None or parent_detail["source_code"] is None:
            st.info("Parent candidate has no source recorded (e.g. it was the BLS baseline).")
        else:
            diff = difflib.unified_diff(
                parent_detail["source_code"].splitlines(),
                detail["source_code"].splitlines(),
                fromfile=f"candidate_{detail['parent_id']}",
                tofile=f"candidate_{detail['id']}",
                lineterm="",
            )
            st.code("\n".join(diff) or "(no textual difference)", language="diff")

with tab_metrics:
    st.caption(
        "pAUC(q) is the normalized partial AUC over false-positive rate [0, q] at this stage -- "
        '"n/a" means no control rows or no injected cases exist for this stage, not that data is '
        "missing."
    )
    st.caption(BENCHMARK_REGIME_CAVEAT_SHORT)
    for m in detail["metrics"]:
        st.markdown(
            f"**{m['stage']}** — recall_score={m['recall_score']:.3f}"
            if m["recall_score"] is not None
            else f"**{m['stage']}**"
        )
        cols = st.columns(4)
        cols[0].metric("Runtime", format_seconds(m["runtime_seconds"]))
        cols[1].metric("Evaluations", m["n_evaluations"])
        cols[2].metric("pAUC", format_pct(m["pauc"]))
        cols[3].metric("Error", "yes" if m["error"] else "no")
        if m["error"]:
            st.caption(m["error"])
            if m["stdout"] or m["stderr"]:
                with st.expander("Captured stdout/stderr (bounded, from the failing invocation)"):
                    if m["stdout"]:
                        st.markdown("_stdout_")
                        st.code(m["stdout"])
                    if m["stderr"]:
                        st.markdown("_stderr_")
                        st.code(m["stderr"])
        if m["recall_by_case"]:
            st.dataframe(m["recall_by_case"], use_container_width=True, hide_index=True)
