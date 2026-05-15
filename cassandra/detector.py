"""Top-level Cassandra API: `diagnose(time_series) -> Diagnosis`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .network import (
    AddressNetwork,
    address_of_window,
    build_address_network,
)
from .power_law import PowerLawFit, fit_power_law
from .regime import SlowingDownIndicators, compute_slowing_down


@dataclass(frozen=True)
class Diagnosis:
    """Cassandra's verdict on a time series.

    Attributes
    ----------
    n_samples : int
    regime : {"stable", "drifting", "near_critical", "post"}
    catcher_verdict : {"uniform", "smooth", "novel_structure"}
        Heuristic on the address-space network's connectivity.
    ar1_trend_tau : float
        Kendall's tau of the AR(1) indicator trend. Positive ->
        approaching critical.
    var_trend_tau : float
        Kendall's tau of the variance indicator trend.
    divergence_power : float | None
        Power-law exponent of the variance trend if fittable; sign
        convention matches Phase 2a (negative = diverging).
    divergence_power_residual_rms : float | None
    transition_eta_steps : int | None
        Heuristic: estimated steps to transition based on
        extrapolation of the variance power-law to typical-divergence
        magnitude. None if not diverging.
    notes : str
        One-sentence interpretation.
    """
    n_samples: int
    regime: str
    catcher_verdict: str
    ar1_trend_tau: float
    var_trend_tau: float
    divergence_power: float | None
    divergence_power_residual_rms: float | None
    transition_eta_steps: int | None
    notes: str
    indicators: SlowingDownIndicators | None = None
    power_law_fit: PowerLawFit | None = None
    network: AddressNetwork | None = None


def _catcher_verdict(network: AddressNetwork) -> str:
    """Heuristic: classify the address-space connectivity."""
    n = len(network.addresses)
    if n < 4:
        return "uniform"
    # Degree distribution: if everyone is connected to almost everyone,
    # the addresses are all similar => stable / uniform regime.
    # If there are isolated clusters or zero-degree nodes, that's the
    # signature of a regime change.
    degrees = np.array([len(network.adjacency[i]) for i in range(n)])
    mean_deg = float(np.mean(degrees))
    if mean_deg >= 0.8 * (n - 1):
        return "uniform"
    isolated = int(np.sum(degrees == 0))
    if isolated >= max(1, n // 5):
        return "novel_structure"
    return "smooth"


def _classify_regime(
    ind: SlowingDownIndicators,
    pl: PowerLawFit | None,
    catcher: str,
) -> tuple[str, str]:
    """Combine slowing-down indicators + power-law + catcher into one
    regime label.

    Two-tier near_critical rule:
      * STRONG: BOTH AR(1) and variance Kendall-tau exceed 0.5 -- the
        canonical "both indicators clearly rising" signature for CSD,
        regardless of whether the power-law fit is clean. Real data is
        too noisy to require a tight power-law on top.
      * MEDIUM: power-law diverging at p < -0.3 AND at least one
        indicator rising at tau > 0.3.
    Below those: drifting / post / stable.
    """
    ar1 = ind.ar1_trend_tau
    var = ind.var_trend_tau
    ar1_up = ar1 > 0.3
    var_up = var > 0.3
    ar1_strong = ar1 > 0.5
    var_strong = var > 0.5
    div = pl is not None and pl.is_diverging
    div_sharp = (pl is not None and pl.is_diverging and pl.power < -0.3)

    if ar1_strong and var_strong:
        return ("near_critical",
                f"BOTH indicators clearly rising: AR(1) tau={ar1:.2f}, "
                f"variance tau={var:.2f} (Critical Slowing Down signature)")
    if div_sharp and (ar1_up or var_up):
        return ("near_critical",
                f"variance power-law p={pl.power:.3f} "
                f"(Phase 2a-like; mean-field p=-1), "
                f"ar1_tau={ar1:.2f}, var_tau={var:.2f}")
    if ar1_up or var_up or div:
        power_str = (f", power={pl.power:.3f}" if pl is not None else "")
        return ("drifting",
                f"slow-changing dynamics; ar1_tau={ar1:.2f}, "
                f"var_tau={var:.2f}{power_str}")
    if catcher == "novel_structure":
        return ("post",
                "address-space network shows distinct clusters -- "
                "transition likely already occurred")
    return ("stable",
            f"no slowing-down signature; ar1_tau={ar1:.2f}, "
            f"var_tau={var:.2f}")


_ETA_MAX_STEPS = 100_000  # clamp to avoid nonsense extrapolations


def _eta_estimate(ind: SlowingDownIndicators, pl: PowerLawFit | None
                    ) -> int | None:
    """Rough estimate: extrapolate variance trend forward until it
    reaches some 'critical' multiple of the early-window baseline."""
    if pl is None or not pl.is_diverging:
        return None
    if abs(pl.power) < 0.1:
        # Power too shallow for a meaningful extrapolation
        return None
    var = ind.variance
    if len(var) < 10:
        return None
    early_baseline = float(np.median(var[: len(var) // 4]))
    if early_baseline <= 0:
        return None
    current = float(var[-1])
    # Critical threshold = 10x baseline; project the linear-on-log-log
    # power law for `var` forward.
    crit_mult = 10.0
    if current >= crit_mult * early_baseline:
        return 0
    # var ~ |t_to_end|^p, so growth rate of var per step is roughly
    # |dvar/var| ~ |p / t_to_end|. Solve for additional steps:
    # current * (1 + dt/eta)^|p| = crit_mult * early_baseline
    # with eta = current effective t_to_end heuristic.
    ratio = crit_mult * early_baseline / current
    if ratio <= 1:
        return 0
    n_window = len(var)
    # Effective t_to_end at the end of the series:
    t_end_now = max(1, int(round(n_window * pl.fit_window_fraction * 0.5)))
    additional = t_end_now * (np.power(ratio, 1.0 / abs(pl.power)) - 1)
    additional = max(0, int(round(additional)))
    if additional > _ETA_MAX_STEPS:
        return None
    return additional


def diagnose(
    time_series: np.ndarray,
    window: int = 50,
    step: int = 1,
    network_step: int = 5,
    network_n_bits: int = 16,
    network_radius: int = 4,
    fit_window_fraction: float = 0.4,
) -> Diagnosis:
    """Run Cassandra on a 1-D time series."""
    x = np.asarray(time_series, dtype=float).ravel()
    n = len(x)
    if n < max(window + 1, 20):
        raise ValueError(f"need at least {max(window + 1, 20)} samples; got {n}")

    # 1) Critical Slowing Down indicators
    ind = compute_slowing_down(x, window=window, step=step)

    # 2) Variance power-law fit (Phase-2a-style)
    try:
        pl: PowerLawFit | None = fit_power_law(
            ind.variance, fit_window_fraction=fit_window_fraction,
        )
    except Exception:
        pl = None

    # 3) Address network + catcher verdict
    try:
        net: AddressNetwork | None = build_address_network(
            x, window=window, step=network_step,
            n_bits=network_n_bits, radius=network_radius,
        )
        verdict = _catcher_verdict(net)
    except Exception:
        net = None
        verdict = "uniform"

    regime, notes = _classify_regime(ind, pl, verdict)
    eta = _eta_estimate(ind, pl)

    return Diagnosis(
        n_samples=n,
        regime=regime,
        catcher_verdict=verdict,
        ar1_trend_tau=ind.ar1_trend_tau,
        var_trend_tau=ind.var_trend_tau,
        divergence_power=(pl.power if pl is not None else None),
        divergence_power_residual_rms=(pl.residual_rms if pl is not None else None),
        transition_eta_steps=eta,
        notes=notes,
        indicators=ind,
        power_law_fit=pl,
        network=net,
    )
