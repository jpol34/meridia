from __future__ import annotations

import streamlit as st

from transitforge.dashboard import queries
from transitforge.dashboard.data_sources import resolve_db_path
from transitforge.dashboard.theme import (
    COLOR_CHAMPION,
    COLOR_NEUTRAL,
    COLOR_WARNING,
    configure_page,
)

configure_page("Candidate Lineage")
st.title("Candidate Lineage")
st.caption(
    'Ancestry of proposed candidates -- each edge is "proposed against this champion", not necessarily direct code descent.'
)

db_path = resolve_db_path()
if not db_path.exists():
    st.warning("No evolve.db found.")
    st.stop()


@st.cache_data(ttl=5)
def _load(db_path_str: str):
    return queries.load_lineage_edges(db_path_str)


edges = _load(str(db_path))
if edges.empty:
    st.info("No candidates recorded yet.")
    st.stop()

show_all = st.checkbox("Show all candidates (default: promoted/champion chain only)", value=False)


def _node_color(status: str) -> str:
    if status == "stage3":
        return COLOR_CHAMPION
    if status in ("llm_invalid_output",):
        return COLOR_WARNING
    return COLOR_NEUTRAL


if not show_all:
    champion_ids = set(edges[edges["status"] == "stage3"]["id"]) | {None}
    ancestors = set()
    frontier = set(edges[edges["status"] == "stage3"]["id"])
    id_to_parent = dict(zip(edges["id"], edges["parent_id"], strict=False))
    while frontier:
        ancestors |= frontier
        frontier = {id_to_parent.get(i) for i in frontier if id_to_parent.get(i) is not None}
    edges = edges[edges["id"].isin(ancestors)]

lines = ["digraph {", "rankdir=LR;", "node [shape=box, style=filled, fontcolor=white];"]
for _, row in edges.iterrows():
    lines.append(
        f'  n{row["id"]} [label="#{row["id"]} gen{row["generation"]}\\n{row["status"]}", fillcolor="{_node_color(row["status"])}"];'
    )
    if row["parent_id"] is not None:
        lines.append(f"  n{row['parent_id']} -> n{row['id']};")
lines.append("}")

st.graphviz_chart("\n".join(lines))
st.dataframe(edges, use_container_width=True, hide_index=True)
