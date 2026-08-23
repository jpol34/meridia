from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import streamlit as st

from transitforge.dashboard import queries
from transitforge.dashboard.data_sources import (
    resolve_cache_dir,
    resolve_db_path,
    resolve_manifest_path,
)
from transitforge.dashboard.theme import configure_page
from transitforge.data.dataset_manifest import DatasetManifest
from transitforge.data.download import download_light_curve
from transitforge.data.splits import SplitName
from transitforge.detectors.baseline.bls import BLSDetector
from transitforge.injection.inject import inject_transit
from transitforge.injection.sampling import sample_base_params
from transitforge.preprocessing.clean import clean_light_curve
from transitforge.sandbox.runner import run_candidate_in_sandbox

configure_page("Light-Curve Inspector")
st.title("Light-Curve Inspector")
st.caption(
    "For a selected development-split star: raw/processed light curve, detector candidates, and "
    "(only when explicitly enabled) the injected ground-truth transit -- a UI/debug overlay that "
    "never reaches the detector itself."
)

cache_dir = resolve_cache_dir()
manifest_path = resolve_manifest_path(cache_dir=cache_dir)
if not manifest_path.exists():
    st.warning(f"No dataset manifest found at `{manifest_path}`.")
    st.stop()

manifest = DatasetManifest.load(manifest_path)
dev_stars = manifest.stars_in_split(SplitName.DEV)
if not dev_stars:
    st.info("No dev-split stars in this manifest.")
    st.stop()

star_entry = st.selectbox(
    "Star (dev split)",
    options=dev_stars,
    format_func=lambda e: f"TIC {e.tic_id} (sector {e.resolved_sector})",
)
seed = st.number_input("Injection seed", value=manifest.seed, step=1)
case_rp_rs = st.selectbox(
    "Case",
    options=[("easy", 0.12), ("moderate", 0.06), ("weak", 0.025), ("control (no injection)", None)],
    format_func=lambda c: c[0],
)
show_ground_truth = st.checkbox(
    "Show ground truth (debug) -- never affects what the detector sees", value=False
)

db_path = resolve_db_path(cache_dir)
candidate_options = {"BLS baseline": None}
if db_path.exists():
    candidates_df = queries.load_candidates(db_path)
    for _, row in candidates_df[candidates_df["last_stage"].notna()].iterrows():
        candidate_options[f"Candidate #{row['id']} (gen {row['generation']}, {row['status']})"] = (
            int(row["id"])
        )
detector_choice = st.selectbox("Detector", options=list(candidate_options.keys()))


@st.cache_data(ttl=300)
def _load_curve(tic_id: str, sector: int | None, cache_dir_str: str):
    lc, _cache_entry = download_light_curve(tic_id, cache_dir_str, sector)
    time_arr, flux_arr, flux_err, report = clean_light_curve(lc)
    return time_arr, flux_arr, flux_err, report


time_arr, flux_arr, flux_err, cleaning_report = _load_curve(
    star_entry.tic_id, star_entry.resolved_sector, str(cache_dir)
)

# Ground-truth params are computed here PURELY for display -- this is the same pure function
# _PreparedStarCache already calls (evolution/funnel.py), called again here only to draw an
# overlay marker on the plot. `case_flux`/`true_period` below are used for (a) what the detector
# actually evaluates (identical to the real funnel path) and (b) the ground-truth marker's
# position -- never for anything that reaches the sandboxed candidate's *input*.
case_label, rp_rs = case_rp_rs
base_params = sample_base_params(star_entry.tic_id, time_arr, int(seed))
if rp_rs is None:
    case_flux = flux_arr
    true_period = None
    true_t0 = None
else:
    params = replace(base_params, rp_rs=rp_rs)
    case_flux = inject_transit(time_arr, flux_arr, params)
    true_period = params.period_days
    true_t0 = params.t0_btjd

candidate_id = candidate_options[detector_choice]
if candidate_id is None:
    detector = BLSDetector()
    detection_result = detector.detect(time_arr, case_flux, flux_err)
else:
    detail = queries.load_candidate_detail(db_path, candidate_id)
    sandbox_result = run_candidate_in_sandbox(
        detail["source_code"], time_arr, case_flux, flux_err, timeout_seconds=20.0
    )
    detection_result = sandbox_result.detection_result
    if sandbox_result.error:
        st.error(f"Sandbox error: {sandbox_result.error}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(time_arr, case_flux, ".", markersize=2, color="#1565C0", alpha=0.6)
ax.set_xlabel("Time (BTJD)")
ax.set_ylabel("Normalized flux")
ax.set_title(f"TIC {star_entry.tic_id} — {case_label}")

if show_ground_truth and true_period is not None:
    ax.axvline(
        true_t0,
        color="#C62828",
        linestyle="--",
        linewidth=1,
        label=f"ground truth t0 (P={true_period:.3f}d)",
    )
    ax.legend(loc="upper right", fontsize=8)

st.pyplot(fig)

if true_period is not None and st.button("Render 3D visualization"):
    from transitforge.render.client import ShimrynClient
    from transitforge.render.errors import MissingShimrynURLError, ShimrynRenderError
    from transitforge.render.ir_translate import build_transit_scene

    try:
        scene = build_transit_scene(time_arr, case_flux, params)
        with st.spinner("Rendering via Shimryn..."):
            render_path = cache_dir / "shimryn_renders" / f"{star_entry.tic_id}_{case_label}.mp4"
            client = ShimrynClient()
            client.render_scene(scene, out_path=render_path)
            client.close()
        st.video(str(render_path))
    except MissingShimrynURLError as exc:
        st.error(str(exc))
    except ShimrynRenderError as exc:
        st.error(f"3D render failed: {exc}")

if detection_result and detection_result.candidates:
    st.subheader("Detector candidates")
    st.dataframe(
        [c.model_dump() for c in detection_result.candidates],
        use_container_width=True,
        hide_index=True,
    )
    if show_ground_truth and true_period is not None:
        st.caption(f"Ground truth: period={true_period:.4f}d, t0={true_t0:.4f} BTJD")
else:
    st.info("No candidates reported by this detector for this case.")

with st.expander("Cleaning report"):
    st.write(cleaning_report)
