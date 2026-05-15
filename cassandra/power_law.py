"""Power-law fitter: `y(x) ~ A * |x - x_c|^p`.

Generalises the Systrophe Phase 2a divergence-rate-at-horizon fit
(`stress_energy_ctc.divergence_rate_at_horizon`) to arbitrary 1-D
signals. Used by Cassandra to characterise the divergence type at an
approaching critical transition:

  * `p ≈ -1`: mean-field / saddle-node / fold (Critical Slowing Down
    canonical case; matches Phase 2a's universal Boulware power)
  * `-2 < p < -1`: more singular than mean-field; possible essential
    singularity
  * `-1 < p < 0`: weaker divergence; possibly a smooth crossover
  * positive p: not actually diverging; rejected by `fit_power_law`.

The fitter is a log-log linear regression after restricting to the
last fraction of the signal (where the divergence-trend should
dominate) and `y > 0` samples only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PowerLawFit:
    """Result of a power-law fit on a 1-D signal."""
    power: float
    amplitude_log: float
    n_samples_fit: int
    residual_rms: float
    is_diverging: bool
    fit_window_fraction: float


def fit_power_law(
    y: np.ndarray,
    fit_window_fraction: float = 0.4,
    eps_floor: float = 1e-12,
) -> PowerLawFit:
    """Fit ``log|y| = a + p * log(t_to_end)`` over the last fraction
    of the signal.

    Models the **distance from the (unknown) critical point** as
    `t_to_end = (N - 1 - i)`. If `y` is diverging as the critical
    point is approached, that's exactly `|x - x_c|`, and a log-log
    line gives the exponent.

    Parameters
    ----------
    y : 1-D array
        Indicator series (typically AR(1)-related or variance over
        sliding windows from `compute_slowing_down`).
    fit_window_fraction : float
        Fraction of the tail of `y` to use for the fit. Default 0.4.
    eps_floor : float
        Replace non-positive `y` values with this floor before
        log-transforming. Default 1e-12.
    """
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    if n < 6:
        raise ValueError(f"need n >= 6 samples for power-law fit, got {n}")
    if not (0.05 <= fit_window_fraction <= 1.0):
        raise ValueError("fit_window_fraction must be in [0.05, 1.0]")

    n_fit = max(6, int(round(n * fit_window_fraction)))
    tail = y[-n_fit:]
    t_to_end = np.arange(n_fit, 0, -1, dtype=float)  # n_fit, n_fit-1, ..., 1

    # Keep only positive y for log
    y_pos = np.maximum(tail, eps_floor)
    log_eps = np.log(t_to_end)
    log_y = np.log(y_pos)

    # Fit log|y| = a + p * log(t_to_end)
    p, log_a = np.polyfit(log_eps, log_y, 1)
    resid = log_y - (p * log_eps + log_a)
    rms = float(np.sqrt(np.mean(resid ** 2)))

    return PowerLawFit(
        power=float(p),
        amplitude_log=float(log_a),
        n_samples_fit=int(n_fit),
        residual_rms=rms,
        is_diverging=bool(p < -0.05),
        fit_window_fraction=float(fit_window_fraction),
    )
