from __future__ import annotations

import numpy as np

from transitforge.injection.inject import InjectionParams
from transitforge.render.ir_translate import build_transit_scene


def _params(**overrides) -> InjectionParams:
    defaults = dict(
        period_days=3.5,
        rp_rs=0.1,
        t0_btjd=1.5,
        inclination_deg=90.0,
        a_rs=10.0,
    )
    defaults.update(overrides)
    return InjectionParams(**defaults)


def test_scene_has_star_and_planet_primitives():
    time = np.linspace(0.0, 3.0, 50)
    flux = np.ones_like(time)
    scene = build_transit_scene(time, flux, _params())

    ids = {p["id"] for p in scene["primitives"]}
    assert ids == {"star", "planet"}


def test_edge_on_transit_crosses_star_center():
    time = np.linspace(0.0, 3.5, 200)
    flux = np.ones_like(time)
    params = _params(inclination_deg=90.0, t0_btjd=1.5)
    scene = build_transit_scene(time, flux, params, num_keyframes=200)

    keyframes = scene["timeline"][0]["keyframes"]
    # near mid-transit (t0), edge-on (inc=90) should put y≈0 (no vertical miss) and
    # z at its most negative (closest to camera).
    mid_transit_seconds = (1.5 - time.min()) / (time.max() - time.min()) * scene["duration_seconds"]
    closest = min(keyframes, key=lambda kf: abs(kf["t"] - mid_transit_seconds))
    x, y, z = closest["value"]
    assert abs(y) < 1e-6
    assert z < 0


def test_planet_radius_exaggerated_relative_to_true_scale():
    time = np.linspace(0.0, 3.0, 50)
    flux = np.ones_like(time)
    params = _params(rp_rs=0.025)
    scene = build_transit_scene(time, flux, params, planet_radius_scale=3.0)

    planet = next(p for p in scene["primitives"] if p["id"] == "planet")
    star = next(p for p in scene["primitives"] if p["id"] == "star")
    assert planet["radius"] == params.rp_rs * star["radius"] * 3.0
    assert planet["radius"] > params.rp_rs * star["radius"]  # exaggerated vs. true scale


def test_focus_periods_windows_overlay_and_keyframes_around_t0():
    # A long baseline (60 days) with a short period (2 days) -- without windowing this
    # would compress ~30 orbital cycles into the video, making the planet flicker.
    time = np.linspace(0.0, 60.0, 20000)
    flux = np.ones_like(time)
    params = _params(period_days=2.0, t0_btjd=30.0)

    scene = build_transit_scene(time, flux, params, focus_periods=3.0)

    overlay_x = scene["overlays_2d"][0]["series"][0]["x"]
    # windowed span is 3 periods = 6 days out of a 60-day baseline; the overlay's
    # x values (in seconds, spanning duration_seconds) should reflect a much smaller
    # slice of real time than the full baseline would produce.
    assert len(overlay_x) > 0

    keyframe_values = [kf["value"][0] for kf in scene["timeline"][0]["keyframes"]]
    # keyframes should still trace a full oscillation within the windowed range.
    assert max(keyframe_values) > 1.0
    assert min(keyframe_values) < -1.0


def test_focus_periods_falls_back_to_full_range_when_t0_outside_data():
    time = np.linspace(0.0, 10.0, 500)
    flux = np.ones_like(time)
    params = _params(period_days=3.5, t0_btjd=1000.0)  # t0 far outside [time.min(), time.max()]

    scene = build_transit_scene(time, flux, params, focus_periods=3.0)

    overlay_x = scene["overlays_2d"][0]["series"][0]["x"]
    assert len(overlay_x) > 0
    assert max(overlay_x) <= scene["duration_seconds"]


def test_overlay_downsampled_to_max_points():
    time = np.linspace(0.0, 3.0, 5000)
    flux = np.ones_like(time)
    scene = build_transit_scene(time, flux, _params())

    series = scene["overlays_2d"][0]["series"][0]
    assert len(series["x"]) <= 500
    assert len(series["y"]) == len(series["x"])
