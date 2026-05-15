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
    regime label."""
    # Strong tipping-point signature: BOTH ar1 and variance rising,
    # AND a clear diverging power-law in the variance.
    ar1_up = ind.ar1_trend_tau > 0.3
    var_up = ind.var_trend_tau > 0.3
    div = pl is not None and pl.is_diverging and pl.power < -0.3

    if ar1_up and var_up and div:
        return ("near_critical",
                f"AR(1) trend tau={ind.ar1_trend_tau:.2f}, "
                f"variance trend tau={ind.var_trend_tau:.2f}, "
                f"variance power={pl.power:.3f} (Phase 2a-like if ~-1)")
    if ar1_up or var_up or div:
        return ("drifting",
                f"slow-changing dynamics; ar1_tau={ind.ar1_trend_tau:.2f}, "
                f"var_tau={ind.var_trend_tau:.2f}")
    if catcher == "novel_structure":
        return ("post",
                "address-space network shows distinct clusters -- "
                "transition likely already occurred")
    return ("stable",
            f"no slowing-down signature; ar1_tau={ind.ar1_trend_tau:.2f}, "
            f"var_tau={ind.var_trend_tau:.2f}")


def _eta_estimate(ind: SlowingDownIndicators, pl: PowerLawFit | None
                    ) -> int | None:
    """Rough estimate: extrapolate variance trend forward until it
    reaches some 'critical' multiple of the early-window baseline."""
    if pl is None or not pl.is_diverging:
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
    return max(0, int(round(additional)))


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
