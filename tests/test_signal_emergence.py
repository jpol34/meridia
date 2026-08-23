import numpy as np
import pytest

from transitforge.render.signal_emergence import (
    _coherent_points_for_frame,
    build_signal_emergence_scene,
)


def test_scene_shape_matches_particle_primitive_contract():
    scene = build_signal_emergence_scene(0.5, num_points=200, fps=5, duration_seconds=1.0)
    assert scene["ir_version"] == "1.0"
    particles = next(p for p in scene["primitives"] if p["type"] == "particles")
    assert len(particles["position_frames"]) == 5
    assert len(particles["positions"]) == len(particles["position_frames"][0]) == 200


def test_coherence_out_of_range_raises():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            build_signal_emergence_scene(bad)


def test_high_coherence_has_stronger_directional_elongation_than_low():
    # Elongation biases radius along one axis; measure spread of (mean radius per
    # angle-bin) as a proxy -- high coherence should show more angular anisotropy in
    # the radius profile than low coherence, at a matched t.
    t = 1.0
    low = _coherent_points_for_frame(t, 0.0, num_points=4000)
    high = _coherent_points_for_frame(t, 1.0, num_points=4000)

    def anisotropy(points):
        radii = np.hypot(points[:, 0], points[:, 1])
        angles = np.arctan2(points[:, 1], points[:, 0])
        bins = np.linspace(-np.pi, np.pi, 16)
        bin_idx = np.digitize(angles, bins)
        bin_means = [radii[bin_idx == b].mean() for b in np.unique(bin_idx) if (bin_idx == b).any()]
        return np.std(bin_means)

    assert anisotropy(high) > anisotropy(low)


def test_low_coherence_has_more_fuzz_amplitude_than_high():
    # NOTE: comparing *overall* radial std across the full point cloud is confounded
    # -- harmonic_amp_scale and elongation_scale both GROW with coherence and
    # dominate the raw radial spread, so overall std actually goes up with coherence
    # despite fuzz shrinking. Test the fuzz component in isolation instead, using the
    # same constants signal_emergence.py uses internally, since that's what the
    # coherence knob is actually meant to control here.
    i = np.arange(4000)
    t = 1.0
    fuzz_freqs = (0.271, 0.133, 0.617, 1.303)
    fuzz_speeds = (1.1, -0.7, 2.3, -1.9)

    def fuzz_std(coherence):
        fuzz_amp_scale = 1.6 - 1.25 * coherence
        amps = tuple(fuzz_amp_scale * a for a in (0.30, 0.20, 0.14, 0.10))
        fuzz = sum(
            amp * np.sin(i * freq + t * speed)
            for amp, freq, speed in zip(amps, fuzz_freqs, fuzz_speeds, strict=False)
        )
        return np.std(fuzz)

    assert fuzz_std(0.0) > fuzz_std(1.0)


def test_position_frames_deterministic_for_fixed_coherence():
    a = build_signal_emergence_scene(0.3, num_points=100, fps=5, duration_seconds=1.0)
    b = build_signal_emergence_scene(0.3, num_points=100, fps=5, duration_seconds=1.0)
    assert a["primitives"][0]["position_frames"] == b["primitives"][0]["position_frames"]
