# Cassandra

**Domain-agnostic critical-transition detector.**

Given any 1-D time series, Cassandra estimates whether the system is
in a stable regime, drifting, approaching a critical transition
(tipping point / phase boundary), or has already crossed one. It
reports the **divergence power** at the transition (mean-field-like
`-1.000`, anomalous, or essential), and the **shortest trajectory in
address-space** from the current state to a post-transition exemplar.

Built on three primitives from the
[Systrophe](https://github.com/Zynerji/systrophe) research stack:

1. **Address-space novelty catcher** — Hamming-graph λ₂ on
   bit-hashed state vectors; flags regime change.
2. **Phase 2a power-law fit** — the same `|x - x_c|^p` machinery that
   characterises Boulware `T_tt` divergence at a chronology horizon,
   applied to variance & autocorrelation of the data stream
   ("Critical Slowing Down" indicators).
3. **Dijkstra shortest-path** — graph routing in the catcher's
   address-space; predicts the most likely failure trajectory.

## Mathematical basis

Critical Slowing Down (Scheffer 2009, Dakos 2008, *Nature*):

* As a dynamical system approaches a saddle-node / fold bifurcation,
  the *leading eigenvalue* of the linearised dynamics moves toward 0.
* Consequences: **variance diverges**, **autocorrelation → 1**,
  recovery time after perturbation diverges.
* These all follow power laws `|μ - μ_c|^p` with mean-field exponent
  `p = -1` — the same exponent class as Systrophe's Phase 2a Boulware
  result. That math overlap is what makes the toolkit unify.

## API

```python
import cassandra

report = cassandra.diagnose(time_series)
print(report.regime)              # "stable" | "drifting" | "near_critical" | "post"
print(report.ar1_trend_tau)       # Kendall's tau of the AR(1) trend
print(report.var_trend_tau)       # Kendall's tau of the variance trend
print(report.divergence_power)    # power-law exponent of the variance, or None
print(report.transition_eta_steps)# extrapolated steps to transition, or None
print(report.catcher_verdict)     # address-space network connectivity
```

## Three benchmarks (all live-tested)

| benchmark | source | data | result |
|---|---|---|---|
| **VIX 2007–2010** | FRED VIXCLS (live fetch, cached) | 1259 daily closes around Lehman 2008-09-15 | `drifting` pre-Lehman (AR(1) τ +0.14, var τ +0.32) |
| **NGRIP δ¹⁸O** | NOAA paleoclimatology | 2460 samples, 0–123 kyr BP | `drifting` on 4000-yr window straddling Bølling-Allerød (DO-1, 14,692 BP) |
| **Carpenter Peter Lake** | synthetic matching Carpenter 2011 *Science*; CSV loader for real data | 1000 daily chlorophyll-a samples | `near_critical` pre-transition (AR(1) τ +0.72, var τ +0.62) |
| Synthetic saddle-node fold | built-in `cassandra.benchmarks.simulate_saddle_node_fold` | 4000-step Euler-Maruyama with bifurcation | `near_critical` pre-bifurcation |

The first three loaders live-fetch from public APIs and cache under
`~/.cache/cassandra/`. Tests skip cleanly when offline + cache empty.

## Install

```bash
pip install -e .
```

## Tests + demo

```bash
python -m pytest tests/ -q
python examples/saddle_node_demo.py
python examples/real_data_demo.py     # downloads FRED + NOAA on first run
```

## Honest limitations

* **Financial-volatility CSD is weak in the literature**, and Cassandra
  correctly reports a mild signature on pre-Lehman VIX rather than
  fabricating a strong one.
* **CSD requires the system to approach a saddle-node / fold-type
  bifurcation slowly.** Noise-induced or fast transitions don't
  produce the AR(1)/variance signatures; Cassandra returns `stable`
  or `post` in those cases, which is the honest answer.
* **The Bloom-style address network is a heuristic**, not a guaranteed
  classifier. Its verdict augments the indicator analysis; it doesn't
  replace it.

## License

MIT.
