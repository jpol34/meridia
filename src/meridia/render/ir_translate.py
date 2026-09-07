from __future__ import annotations

import math

import numpy as np

from meridia.injection.inject import InjectionParams

_MAX_OVERLAY_POINTS = 500

_ORGANIC_NUM_POINTS = (
    1800  # modest per-frame point count -- keeps JSON payload/POST time reasonable
)
_ORGANIC_T_STEP_PER_FRAME = (
    math.pi / 60
)  # matches the source #tsubuyakiProcessing sketch's t += PI/60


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

    Orbit geometry (circular approximation -- ecc/w_deg NOT modeled, unlike the actual injected
    geometry as of injection/sampling.py's scheme v2, which samples real per-star eccentricity/
    argument of periapsis): the star sits at the origin with the camera looking down the z axis.
    A genuinely eccentric orbit has time-varying orbital radius/angular speed (solving Kepler's
    equation), which this scene builder does not do -- for an eccentric injection, this renders a
    circular orbit with the same period/inclination/a_rs, which is visually close but not exact
    for the (capped at e<=0.4) eccentricities this project now injects. Acceptable for this
    viewer's stated purpose (a legibility-first PoC animation, already trading real rp_rs/a_rs
    scale for visibility -- see the class docstring above), not fixed here; a real fix needs an
    eccentric Kepler-equation solver, which is out of scope for a correctness-fixes pass. Planet
    position at time `t` is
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
        "metadata": {"title": "Meridia transit visualization", "description": None},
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


def _organic_points_for_frame(t: float, *, twist_freq: float, amplitude_scale: float) -> np.ndarray:
    """Vectorized numpy port of a #tsubuyakiProcessing-style point-cloud formula --
    nested trig functions computing a per-point radius (`d`, via magnitude) and phase
    (`c`) from a loop index and a slowly-advancing time term `t`, producing a dense
    flowing point cloud. `twist_freq`/`amplitude_scale` are the two knobs
    build_organic_scene varies between its faithful-port and data-driven modes; at
    twist_freq=31, amplitude_scale=1.0 this matches the original sketch's constants."""
    i = np.arange(_ORGANIC_NUM_POINTS)
    y = i / _ORGANIC_NUM_POINTS
    k = (4 + np.cos(y * twist_freq + t)) * np.cos(i / 99)
    e = y / 5 - 11
    d = np.hypot(k, e) - 6
    c = d / 2 - t / 2 + (i % 3) * 8
    x = amplitude_scale * (79 + k * k) * np.cos(c)
    y_screen = amplitude_scale * (
        99 * np.sin(c / 3)
        + d * d * np.sin(t * 3 - d)
        + 3 * np.sin(k * 2)
        + y / 13 * k * (e + np.sin(e * 4 - d * 4))
    )
    world_x = x / 100.0
    world_y = y_screen / 100.0
    world_z = np.zeros_like(world_x)
    return np.stack([world_x, world_y, world_z], axis=-1)


def build_organic_scene(
    time: np.ndarray,
    flux: np.ndarray,
    params: InjectionParams,
    *,
    fps: int = 30,
    duration_seconds: float = 6.0,
    data_driven: bool = False,
    focus_periods: float = 3.0,
) -> dict:
    """Translate a light curve + injected transit into a #tsubuyakiProcessing-style
    flowing particle-art scene -- an alternate, opt-in visual style alongside
    build_transit_scene's literal sphere/orbit render, not a replacement for it.

    `data_driven=False` (faithful port): the point cloud animates purely from a `t`
    sweep, independent of `time`/`flux`/`params` -- a stylized visual with no claim to
    represent the transit data.

    `data_driven=True`: two of the formula's constants become functions of the actual
    transit geometry so the shape visibly reacts to it -- `twist_freq` (how many twists
    the point cloud makes) scales with orbital period (a shorter period spins faster),
    and `amplitude_scale` (overall size) pulses wider at mid-transit, driven by the same
    circular-orbit phase (`theta`) and transit depth (`rp_rs**2`) build_transit_scene
    uses, so deeper transits produce a bigger pulse. This is a stylistic encoding for
    comparison against the faithful port, not a physically precise mapping.
    """
    num_frames = round(fps * duration_seconds)

    if data_driven:
        data_min = float(time.min())
        data_max = float(time.max())
        window_half = abs(focus_periods) * params.period_days / 2.0
        t_min = max(data_min, params.t0_btjd - window_half)
        t_max = min(data_max, params.t0_btjd + window_half)
        if t_max <= t_min:
            t_min, t_max = data_min, data_max
        span = t_max - t_min or 1.0

        transit_depth = params.rp_rs**2
        base_twist_freq = 31.0
        reference_period_days = 3.5
        twist_freq = base_twist_freq * (reference_period_days / params.period_days)

        def amplitude_scale_at(frame_seconds: float) -> float:
            t_real = t_min + frame_seconds / duration_seconds * span
            theta = 2.0 * math.pi * (t_real - params.t0_btjd) / params.period_days
            # cos(theta) peaks at 1.0 exactly at mid-transit (theta=0) and falls off
            # away from it -- clamped to 0 so the pulse only widens near transit,
            # matching build_transit_scene's mid-transit convention (theta=0 => z=-a,
            # closest to camera).
            proximity_to_transit = max(math.cos(theta), 0.0)
            return 1.0 + 15.0 * transit_depth * proximity_to_transit
    else:
        twist_freq = 31.0

        def amplitude_scale_at(frame_seconds: float) -> float:
            return 1.0

    position_frames = [
        _organic_points_for_frame(
            frame_index * _ORGANIC_T_STEP_PER_FRAME,
            twist_freq=twist_freq,
            amplitude_scale=amplitude_scale_at(frame_index / fps),
        ).tolist()
        for frame_index in range(num_frames)
    ]

    return {
        "ir_version": "1.0",
        "metadata": {
            "title": "Meridia organic-style transit visualization",
            "description": "data-driven" if data_driven else "faithful tsubuyakiProcessing port",
        },
        "duration_seconds": duration_seconds,
        "fps": fps,
        "camera": {
            "position": [0.0, 0.0, 10.0],
            "look_at": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "projection": "orthographic",
        },
        "lights": [],
        "primitives": [
            {
                "type": "particles",
                "id": "field",
                "positions": position_frames[0],
                "position_frames": position_frames,
                "size": 0.03,
                "color": [1.0, 1.0, 1.0],
                "opacity": 0.5,
            }
        ],
        "timeline": [],
        "overlays_2d": [],
        "render_settings": {"width": 720, "height": 720, "trail_decay": 0.25},
    }
