"""End-to-end smoke demo on the synthetic saddle-node benchmark.

Generates a 4000-step saddle-node-fold simulation, runs Cassandra on
the pre-bifurcation segment, prints the diagnosis.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from cassandra import diagnose
from cassandra.benchmarks import simulate_saddle_node_fold


def main():
    sim = simulate_saddle_node_fold(n_steps=4000, sigma=0.15, seed=1)
    cutoff = sim.bifurcation_index
    print(f"Saddle-node-fold simulation:")
    print(f"  n_steps = 4000  bifurcation at index {cutoff} (mu crosses 0)")
    print(f"  sigma_noise = {sim.sigma}")
    print()

    # Diagnose the pre-bifurcation segment
    print(f"=== diagnose() on pre-bifurcation segment (indices 0..{cutoff}) ===")
    rep = diagnose(sim.x[:cutoff], window=200, step=10)
    print(f"  regime:                  {rep.regime!r}")
    print(f"  catcher_verdict:         {rep.catcher_verdict!r}")
    print(f"  AR(1) trend tau:         {rep.ar1_trend_tau:.3f}")
    print(f"  variance trend tau:      {rep.var_trend_tau:.3f}")
    print(f"  divergence_power:        {rep.divergence_power}")
    if rep.divergence_power is not None:
        print(f"  power-law residual rms:  {rep.divergence_power_residual_rms:.3f}")
    print(f"  transition_eta_steps:    {rep.transition_eta_steps}")
    print(f"  notes:                   {rep.notes}")
    print()

    # Compare to a stable-noise baseline
    import numpy as np
    rng = np.random.default_rng(7)
    stable = rng.standard_normal(cutoff)
    print(f"=== diagnose() on stationary white noise ({cutoff} samples) ===")
    rep2 = diagnose(stable, window=200, step=10)
    print(f"  regime:                  {rep2.regime!r}")
    print(f"  catcher_verdict:         {rep2.catcher_verdict!r}")
    print(f"  AR(1) trend tau:         {rep2.ar1_trend_tau:.3f}")
    print(f"  variance trend tau:      {rep2.var_trend_tau:.3f}")
    print(f"  divergence_power:        {rep2.divergence_power}")
    print(f"  notes:                   {rep2.notes}")


if __name__ == "__main__":
    main()
