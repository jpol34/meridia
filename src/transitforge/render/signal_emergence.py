from __future__ import annotations

import numpy as np

_T_STEP_PER_FRAME = np.pi / 60  # same slow drift as gen_tsubuyaki_scene.py


def _coherent_points_for_frame(t: float, coherence: float, *, num_points: int) -> np.ndarray:
    """Same structural formula as Shimryn's gen_tsubuyaki_scene.py::_points_for_frame,
    with four constants lerped by `coherence` (0=chaotic/noise-like, 1=structured/
    signal-like):
      - harmonic_amp_scale: multiplies the 4 radius-harmonic amplitudes (0.45/0.25/0.15/0.08)
      - fuzz_amp_scale: multiplies the 4 fuzz amplitudes (0.30/0.20/0.14/0.10) and, via the
        analytic gradient, the curl strength (since curl is derived from fuzz's own terms)
      - curl_scale: scaled separately from fuzz_amp_scale so it can recede at a
        different rate than radial fuzz
      - elongation_scale: multiplies the 0.35 elongation coefficient

    This is a synthetic prototype knob, not derived from any real detector score.
    """
    i = np.arange(num_points)
    u = i / num_points
    theta = u * 14 * np.pi
    loop_idx = np.floor(theta / (2 * np.pi))
    loop_phase = loop_idx * 2.399963
    loop_radial_scale = 1.0 + 0.12 * np.sin(loop_idx * 1.618034)
    theta_warped = theta + 0.08 * np.sin(theta * 0.45 + t * 0.15)

    harmonic_amp_scale = 0.35 + 0.65 * coherence
    radius = loop_radial_scale * (
        1.0
        + harmonic_amp_scale * 0.45 * np.sin(3 * theta_warped + t + loop_phase)
        + harmonic_amp_scale * 0.25 * np.sin(7 * theta_warped - 1.7 * t + loop_phase)
        + harmonic_amp_scale * 0.15 * np.sin(11 * theta_warped + 0.6 * t + loop_phase)
        + harmonic_amp_scale * 0.08 * np.sin(19 * theta_warped - 2.3 * t + loop_phase)
    )

    fuzz_amp_scale = 1.6 - 1.25 * coherence
    _fuzz_freqs = (0.271, 0.133, 0.617, 1.303)
    _fuzz_amps = tuple(fuzz_amp_scale * a for a in (0.30, 0.20, 0.14, 0.10))
    _fuzz_speeds = (1.1, -0.7, 2.3, -1.9)
    fuzz = sum(
        amp * np.sin(i * freq + t * speed)
        for amp, freq, speed in zip(_fuzz_amps, _fuzz_freqs, _fuzz_speeds, strict=False)
    )

    combined_radius = np.clip(radius + fuzz, 0.12, None)
    _tail_threshold, _tail_softness = 2.0, 0.4
    _excess = combined_radius - _tail_threshold
    combined_radius = np.where(
        _excess > 0,
        _tail_threshold + _tail_softness * np.tanh(_excess / _tail_softness),
        combined_radius,
    )

    twist = 0.30 * np.sin(2 * theta + 0.3 * t)
    angle_jitter = 0.05 * np.sin(i * 0.417 - t * 1.3)

    curl_scale = 1.5 - 1.2 * coherence
    fuzz_gradient = sum(
        amp * freq * np.cos(i * freq + t * speed)
        for amp, freq, speed in zip(_fuzz_amps, _fuzz_freqs, _fuzz_speeds, strict=False)
    )
    curl = 0.2 * curl_scale * fuzz_gradient

    angle = theta + twist + angle_jitter + curl

    elongation_scale = 0.05 + 0.95 * coherence
    primary_axis_angle = 0.15 * t
    elongation = 1.0 + elongation_scale * 0.35 * np.cos(angle - primary_axis_angle)
    combined_radius = combined_radius * elongation

    x = combined_radius * np.cos(angle)
    y = combined_radius * np.sin(angle) * 0.75
    return np.stack([x, y, np.zeros_like(x)], axis=-1)


def build_signal_emergence_scene(
    coherence: float,
    *,
    num_points: int = 6000,
    fps: int = 30,
    duration_seconds: float = 6.0,
    size: int = 720,
) -> dict:
    """Synthetic prototype scene: sweeps NOTHING over time except the existing t-drift
    -- `coherence` is a single fixed knob per render (0=chaotic/noise-like point
    cloud, 1=structured/signal-like feather shape), not yet wired to any real
    detector score or tau_q threshold. Returns a Shimryn IR v1 scene dict, same shape
    as Shimryn's gen_tsubuyaki_scene.py::build_scene() and this package's
    ir_translate.py::build_organic_scene()."""
    if not 0.0 <= coherence <= 1.0:
        raise ValueError(f"coherence must be in [0, 1], got {coherence}")
    num_frames = max(1, round(fps * duration_seconds))
    position_frames = [
        _coherent_points_for_frame(
            frame_index * _T_STEP_PER_FRAME, coherence, num_points=num_points
        ).tolist()
        for frame_index in range(num_frames)
    ]
    return {
        "ir_version": "1.0",
        "metadata": {
            "title": "Signal emergence prototype",
            "description": f"Synthetic coherence={coherence:.2f} -- not derived from real detection scores.",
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
        "render_settings": {"width": size, "height": size, "trail_decay": 0.25},
    }
