"""Critical Slowing Down indicators on a 1-D time series.

Two standard indicators (Scheffer 2009, Dakos 2008):

  * **Lag-1 autocorrelation AR(1)** of detrended residuals in a sliding
    window. As the system approaches a fold/saddle-node bifurcation,
    AR(1) -> 1.
  * **Variance** of the same residuals. Variance diverges as the
    bifurcation is approached.

The detector reports the **trend** of these indicators across the
series (Kendall's tau is the standard non-parametric trend test;
positive trend = approaching tipping point).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SlowingDownIndicators:
    """AR(1) and variance over sliding windows + their trend.

    Attributes
    ----------
    times : np.ndarray
        Time index of each window's midpoint.
    ar1 : np.ndarray
        Lag-1 autocorrelation of detrended residuals per window.
    variance : np.ndarray
        Variance of detrended residuals per window.
    ar1_trend_tau : float
        Kendall's tau of `ar1` vs `times` (in [-1, 1]). Positive ->
        AR(1) is rising over time -> approaching critical.
    var_trend_tau : float
        Kendall's tau of `variance` vs `times`.
    """
    times: np.ndarray
    ar1: np.ndarray
    variance: np.ndarray
    ar1_trend_tau: float
    var_trend_tau: float


def _kendalls_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Standard Kendall's tau (no ties handling beyond the natural
    concordance count); good enough for trend detection on smooth
    sliding-window outputs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(n):
        dx = x[i + 1:] - x[i]
        dy = y[i + 1:] - y[i]
        prod = dx * dy
        concordant += int(np.sum(prod > 0))
        discordant += int(np.sum(prod < 0))
    total = n * (n - 1) // 2
    if total == 0:
        return 0.0
    return float((concordant - discordant) / total)


def _lag1_autocorr(x: np.ndarray) -> float:
    """Lag-1 autocorrelation of a 1-D array (zero-mean version)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return float("nan")
    x = x - np.mean(x)
    num = float(np.sum(x[1:] * x[:-1]))
    den = float(np.sum(x * x))
    return num / den if den > 0 else float("nan")


def _detrend(x: np.ndarray) -> np.ndarray:
    """Subtract a simple linear trend (least-squares)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return x - (np.mean(x) if n else 0.0)
    t = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(t, x, 1)
    return x - (slope * t + intercept)


def compute_slowing_down(time_series: np.ndarray, window: int = 50,
                          step: int = 1) -> SlowingDownIndicators:
    """Sliding-window AR(1) and variance on detrended residuals.

    Parameters
    ----------
    time_series : 1-D array
        Raw data; ignored if shorter than `2 * window`.
    window : int
        Window size in samples. Default 50.
    step : int
        Step between window starts. Default 1 (densely overlapping).
    """
    x = np.asarray(time_series, dtype=float).ravel()
    n = len(x)
    if n < window + 1:
        raise ValueError(
            f"time series length {n} < window+1 ({window + 1})",
        )
    starts = np.arange(0, n - window + 1, step)
    times = starts + window // 2
    ar1 = np.empty(len(starts), dtype=float)
    var = np.empty(len(starts), dtype=float)
    for i, s in enumerate(starts):
        w = x[s:s + window]
        d = _detrend(w)
        ar1[i] = _lag1_autocorr(d)
        var[i] = float(np.var(d, ddof=1))

    finite = np.isfinite(ar1)
    ar1_tau = (
        _kendalls_tau(times[finite].astype(float), ar1[finite])
        if finite.sum() >= 5 else 0.0
    )
    var_tau = (
        _kendalls_tau(times.astype(float), var)
        if len(var) >= 5 else 0.0
    )

    return SlowingDownIndicators(
        times=times.astype(float),
        ar1=ar1,
        variance=var,
        ar1_trend_tau=float(ar1_tau),
        var_trend_tau=float(var_tau),
    )
