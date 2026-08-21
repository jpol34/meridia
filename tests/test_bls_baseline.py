from __future__ import annotations

from transitforge.detectors.baseline.bls import BLSDetector
from transitforge.injection.inject import InjectionParams, inject_transit


def test_bls_recovers_obvious_signal(synthetic_light_curve):
    time, flux, flux_err = synthetic_light_curve
    true_period = 3.5
    params = InjectionParams(
        period_days=true_period,
        rp_rs=0.15,
        t0_btjd=1.0,
        inclination_deg=89.0,
        a_rs=10.0,
    )
    injected_flux = inject_transit(time, flux, params)

    detector = BLSDetector()
    result = detector.detect(time, injected_flux, flux_err)

    assert len(result.candidates) > 0
    top = result.candidates[0]
    assert abs(top.period_days - true_period) / true_period < 0.01
