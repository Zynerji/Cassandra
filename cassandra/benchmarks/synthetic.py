"""Synthetic saddle-node-fold simulation as a known-truth benchmark.

We integrate a 1-D stochastic dynamical system with a slowly
drifting control parameter:

    dx/dt = mu(t) - x^2 + sigma * dW

For mu > 0 the system has a stable fixed point at +sqrt(mu) and an
unstable one at -sqrt(mu); as mu -> 0+ the two collide (the
saddle-node bifurcation), and for mu < 0 there is no fixed point and
x runs off.

Cassandra should detect the approach to the bifurcation through
Critical Slowing Down: variance and AR(1) both rise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SaddleNodeSimulation:
    """Output of `simulate_saddle_node_fold`."""
    t: np.ndarray
    x: np.ndarray
    mu: np.ndarray
    bifurcation_index: int        # index at which mu first crosses 0
    sigma: float


def simulate_saddle_node_fold(
    n_steps: int = 4000,
    dt: float = 0.05,
    mu_start: float = 2.0,
    mu_end: float = -0.2,
    sigma: float = 0.15,
    x0: float | None = None,
    seed: int = 0,
) -> SaddleNodeSimulation:
    """Integrate dx/dt = mu(t) - x^2 + sigma * eta using Euler-Maruyama.

    The control parameter `mu(t)` ramps linearly from `mu_start` down
    to `mu_end` over the run. The bifurcation happens at mu = 0; the
    system collapses shortly after.

    Returns
    -------
    SaddleNodeSimulation
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps) * dt
    mu = np.linspace(mu_start, mu_end, n_steps)

    x = np.empty(n_steps, dtype=float)
    if x0 is None:
        x0 = float(np.sqrt(max(mu_start, 0.01)))  # near the stable branch
    x[0] = x0

    bifurc_idx = int(np.argmin(np.abs(mu)))  # mu crosses 0

    sqrt_dt = float(np.sqrt(dt))
    for i in range(1, n_steps):
        drift = mu[i - 1] - x[i - 1] ** 2
        noise = sigma * sqrt_dt * float(rng.standard_normal())
        x[i] = x[i - 1] + drift * dt + noise
        # After the bifurcation, the system runs off; clamp to a
        # finite window to avoid float overflow.
        if x[i] < -50 or x[i] > 50 or not np.isfinite(x[i]):
            x[i:] = x[i]
            break

    return SaddleNodeSimulation(
        t=t, x=x, mu=mu, bifurcation_index=bifurc_idx, sigma=sigma,
    )
