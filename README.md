# Cassandra

**Domain-agnostic critical-transition detector.**

Given any 1-D time series, Cassandra estimates whether the system is
in a stable regime, drifting, approaching a critical transition
(tipping point / phase boundary), or has already crossed one. It
reports the **divergence power** at the transition (mean-field-like
`-1.000`, anomalous, or essential), and the **shortest trajectory in
address-space** from the current state to a post-transition exemplar.

Built on three primitives from the Systrophe research stack
(`C:\Users\cknop\.local\bin\Systrophe`):

1. **Address-space novelty catcher** — Hamming-graph λ₂ on
   bit-hashed state vectors; flags regime change.
2. **Phase 2a power-law fit** — the same `|x - x_c|^p` machinery that
   characterizes Boulware T_tt divergence at a chronology horizon,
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
  `p = -1` (same exponent class as the Systrophe Phase 2a result —
  this is the math overlap that makes the toolkit unify).

## API sketch

```python
import cassandra

report = cassandra.diagnose(time_series, dt=1.0)
print(report.regime)              # "stable" | "drifting" | "near_critical" | "post"
print(report.divergence_power)    # float or None
print(report.transition_eta)      # estimated steps to transition, or None
print(report.catcher_verdict)     # passes through the underlying catcher result
```

## Three first benchmarks

1. **Synthetic saddle-node fold** (known truth; built in `benchmarks/`)
2. **Dansgaard-Oeschger climate events** (public ice-core data; loader stubbed)
3. **Lake Mendota eutrophication** (Carpenter 2011; loader stubbed)

## Status

* v0.1.0 implements (1) end-to-end with verified synthetic detection
* (2) and (3) are loader stubs; full integration is next-iteration work

## Install

```bash
cd C:\Users\cknop\.local\bin\Cassandra
pip install -e .
```

## License

MIT.
