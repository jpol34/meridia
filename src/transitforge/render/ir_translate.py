from __future__ import annotations

import math

import numpy as np

from transitforge.injection.inject import InjectionParams

_MAX_OVERLAY_POINTS = 500


def build_transit_scene(
    time: np.ndarray,
    flux: np.ndarray,
    params: InjectionParams,
    *,
    fps: int = 30,
    duration_seconds: float = 6.0,
    num_keyframes: int = 60,
    planet_radius_scale: float = 3.0,
    orbit_scale: float = 0.3,
    focus_periods: float = 3.0,
) -> dict:
    """Translate a light curve + injected transit geometry into a Shimryn scene dict.

    `planet_radius_scale`/`orbit_scale` deliberately trade physical accuracy for
    legibility: true rp_rs/a_rs ratios (e.g. rp_rs=0.025) render as a sub-pixel dot at
    real scale, so the planet is exaggerated and the orbit compressed relative to the
    star's radius. This is a visualization choice, not a physics claim.

    `focus_periods` windows both the animation and the flux overlay to
    `focus_periods` orbital periods centered on t0, clamped to the observed time
    range. Without this, mapping a full multi-week TESS baseline (which can span
    many orbital periods) onto a few seconds of video makes the planet appear to
    flicker between many transits per second instead of showing one legible pass.
    The flux overlay uses the same windowed range so the playhead stays in sync
    with the 3D animation -- both are driven by a single time-to-seconds mapping.

    Orbit geometry (circular approximation -- ecc/w_deg not modeled): the star sits at
    the origin with the camera looking down the z axis. Planet position at time `t` is
        theta = 2*pi*(t - t0_btjd) / period_days
        x = a * sin(theta)                              # along-orbit, sky-plane
        y = -a * cos(theta) * cos(inclination_rad)       # vertical miss offset
        z = -a * cos(theta) * sin(inclination_rad)       # depth toward/away from camera
    At inclination_deg=90 (edge-on/transiting), cos(inclination_rad)=0 so y=0 and the
    planet passes directly in front of the star's center at theta=0 (t=t0), with
    z=-a (closest to the camera) -- i.e. mid-transit.
    """
    data_min = float(time.min())
    data_max = float(time.max())
    window_half = abs(focus_periods) * params.period_days / 2.0
    t_min = max(data_min, params.t0_btjd - window_half)
    t_max = min(data_max, params.t0_btjd + window_half)
    if t_max <= t_min:  # t0 outside the data range, or a degenerate window
        t_min, t_max = data_min, data_max
    span = t_max - t_min or 1.0

    def to_seconds(t: float) -> float:
        return (t - t_min) / span * duration_seconds

    inclination_rad = math.radians(params.inclination_deg)
    star_radius = 1.0
    planet_radius = params.rp_rs * star_radius * planet_radius_scale
    a = params.a_rs * orbit_scale

    def planet_position(t: float) -> list[float]:
        theta = 2.0 * math.pi * (t - params.t0_btjd) / params.period_days
        x = a * math.sin(theta)
        y = -a * math.cos(theta) * math.cos(inclination_rad)
        z = -a * math.cos(theta) * math.sin(inclination_rad)
        return [x, y, z]

    sample_times = np.linspace(t_min, t_max, num_keyframes)
    keyframes = [
        {"t": to_seconds(float(t)), "value": planet_position(float(t)), "interpolation": "linear"}
        for t in sample_times
    ]

    camera_distance = max(a * 3.0, star_radius * 6.0)

    in_window = (time >= t_min) & (time <= t_max)
    windowed_time = time[in_window] if in_window.any() else time
    windowed_flux = flux[in_window] if in_window.any() else flux
    overlay_idx = np.linspace(
        0, len(windowed_time) - 1, min(len(windowed_time), _MAX_OVERLAY_POINTS)
    ).astype(int)
    overlay_x = [to_seconds(float(t)) for t in windowed_time[overlay_idx]]
    overlay_y = [float(f) for f in windowed_flux[overlay_idx]]

    return {
        "ir_version": "1.0",
        "metadata": {"title": "TransitForge transit visualization", "description": None},
        "duration_seconds": duration_seconds,
        "fps": fps,
        "camera": {
            "position": [0.0, 0.0, camera_distance],
            "look_at": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fov": 40.0,
            "projection": "perspective",
        },
        "lights": [
            {"type": "ambient", "intensity": 0.3, "color": [1.0, 1.0, 1.0]},
            {
                "type": "directional",
                "direction": [0.3, -0.5, -1.0],
                "intensity": 1.0,
                "color": [1.0, 1.0, 1.0],
            },
        ],
        "primitives": [
            {
                "type": "sphere",
                "id": "star",
                "radius": star_radius,
                "position": [0.0, 0.0, 0.0],
                "color": [1.0, 0.85, 0.3],
                "emissive": True,
            },
            {
                "type": "sphere",
                "id": "planet",
                "radius": planet_radius,
                "position": planet_position(t_min),
                "color": [0.2, 0.3, 0.6],
                "emissive": False,
            },
        ],
        "timeline": [
            {"target_id": "planet", "property_path": "position", "keyframes": keyframes},
        ],
        "overlays_2d": [
            {
                "id": "flux",
                "kind": "line",
                "series": [{"x": overlay_x, "y": overlay_y, "label": "flux", "color": None}],
                "x_label": "time",
                "y_label": "normalized flux",
                "layout": "bottom-strip",
                "playhead": True,
                "time_domain": [0.0, duration_seconds],
            },
        ],
    }
