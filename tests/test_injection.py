from __future__ import annotations

import numpy as np

from transitforge.injection.inject import InjectionParams, inject_transit


def test_injection_is_deterministic(synthetic_light_curve):
    time, flux, _ = synthetic_light_curve
    params = InjectionParams(
        period_days=3.5, rp_rs=0.1, t0_btjd=1.0, inclination_deg=89.0, a_rs=10.0
    )

    injected_a = inject_transit(time, flux, params)
    injected_b = inject_transit(time, flux, params)

    assert np.array_equal(injected_a, injected_b)


def test_injection_dims_a_transit(synthetic_light_curve):
    time, flux, _ = synthetic_light_curve
    params = InjectionParams(
        period_days=3.5, rp_rs=0.1, t0_btjd=1.0, inclination_deg=89.0, a_rs=10.0
    )

    injected = inject_transit(time, flux, params)

    assert injected.min() < flux.min()
    assert injected.shape == flux.shape
