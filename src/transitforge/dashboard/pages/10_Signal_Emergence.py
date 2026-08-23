from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from transitforge.dashboard.theme import configure_page
from transitforge.render.client import ShimrynClient
from transitforge.render.errors import MissingShimrynURLError, ShimrynRenderError
from transitforge.render.signal_emergence import build_signal_emergence_scene

configure_page("Signal Emergence")

st.title("Signal Emergence: Chaos -> Order (Prototype)")
st.caption(
    "Prototype visual language for 'signal emerging from noise' / detection confidence. "
    "The slider below is a synthetic stand-in -- it is not yet wired to any real "
    "detector score, BLS candidate, or matched-FPR threshold (tau_q). It exists to test "
    "whether the animation itself reads as 'noise becoming structured signal' before any "
    "real data is connected."
)

coherence = st.slider("Coherence (synthetic)", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

with st.expander("Preview render settings (kept small for interactive speed)"):
    num_points = st.number_input("Points", min_value=500, max_value=20000, value=5000, step=500)
    fps = st.number_input("FPS", min_value=5, max_value=30, value=15, step=5)
    duration_seconds = st.number_input(
        "Duration (s)", min_value=1.0, max_value=10.0, value=2.0, step=0.5
    )
    size = st.number_input(
        "Resolution (px, square)", min_value=150, max_value=720, value=300, step=50
    )

if st.button("Render"):
    try:
        client = ShimrynClient()
    except MissingShimrynURLError as exc:
        st.warning(f"Shimryn is not configured: {exc}")
        st.stop()

    scene = build_signal_emergence_scene(
        coherence,
        num_points=int(num_points),
        fps=int(fps),
        duration_seconds=float(duration_seconds),
        size=int(size),
    )
    out_path = Path(tempfile.gettempdir()) / f"signal_emergence_{coherence:.2f}.mp4"
    try:
        with st.spinner(f"Rendering coherence={coherence:.2f} ..."):
            client.render_scene(scene, out_path=out_path)
    except ShimrynRenderError as exc:
        st.error(f"Render failed: {exc}")
        st.stop()
    finally:
        client.close()

    st.video(str(out_path))
