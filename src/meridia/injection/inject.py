from __future__ import annotations

from dataclasses import dataclass

import batman
import numpy as np


@dataclass(frozen=True)
class InjectionParams:
    """Parameters for a single synthetic transit injection. Deterministic and
    fully reproducible from these fields alone -- no separate injected light
    curve needs to be persisted, only (source curve id, these params)."""

    period_days: float
    rp_rs: float
    t0_btjd: float
    inclination_deg: float
    a_rs: float
    ecc: float = 0.0
    w_deg: float = 90.0
    limb_dark_model: str = "quadratic"
    limb_dark_coeffs: tuple[float, float] = (0.3, 0.2)
    seed: int = 0


def inject_transit(
    time: np.ndarray,
    flux: np.ndarray,
    params: InjectionParams,
) -> np.ndarray:
    """Multiply the observed flux by a batman transit model.

    Pure function of (time, flux, params): batman's transit model has no
    internal randomness, so calling this twice with identical inputs always
    returns a bit-identical array. `params.seed` is reserved for any future
    stochastic jitter and is unused here.
    """
    bm_params = batman.TransitParams()
    bm_params.t0 = params.t0_btjd
    bm_params.per = params.period_days
    bm_params.rp = params.rp_rs
    bm_params.a = params.a_rs
    bm_params.inc = params.inclination_deg
    bm_params.ecc = params.ecc
    bm_params.w = params.w_deg
    bm_params.limb_dark = params.limb_dark_model
    bm_params.u = list(params.limb_dark_coeffs)

    model = batman.TransitModel(bm_params, time)
    transit_flux = model.light_curve(bm_params)
    return flux * transit_flux
