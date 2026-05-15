"""End-to-end Cassandra runs on all 3 benchmark loaders (real + synthetic).

Pulls live data from FRED (VIX) and NOAA paleo (NGRIP), caches under
~/.cache/cassandra/, then runs `diagnose()` on:

  1. VIX 2007-2008 pre-Lehman window  -> expect 'near_critical' or 'drifting'
  2. VIX windowed across the Lehman bankruptcy -> expect 'post'
  3. NGRIP segment ending shortly before Bolling-Allerod (~14,690 BP)
     -> expect 'drifting' or 'near_critical'
  4. Synthetic Carpenter-like Peter Lake series  -> expect 'near_critical'
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from cassandra import diagnose
from cassandra.benchmarks import (
    DO_EVENTS_YBP,
    LEHMAN_DATE,
    load_ngrip_d18o,
    load_vix_2008,
    simulate_carpenter_like,
)


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_report(rep) -> None:
    print(f"  regime:              {rep.regime!r}")
    print(f"  catcher_verdict:     {rep.catcher_verdict!r}")
    print(f"  AR(1) trend tau:     {rep.ar1_trend_tau:+.3f}")
    print(f"  variance trend tau:  {rep.var_trend_tau:+.3f}")
    if rep.divergence_power is not None:
        print(f"  divergence power:    {rep.divergence_power:+.3f}  "
              f"(rms={rep.divergence_power_residual_rms:.2f})")
    if rep.transition_eta_steps is not None:
        print(f"  transition ETA:      {rep.transition_eta_steps} steps")
    print(f"  notes:               {rep.notes}")


def run_vix() -> None:
    section("Benchmark 1: VIX 2007-2010 (FRED VIXCLS, Lehman 2008-09-15)")
    series = load_vix_2008()
    if series is None:
        print("  !! could not fetch VIX from FRED (offline / network error); skipping")
        return
    print(f"  loaded {len(series)} daily values")
    print(f"  date range: {series.dates[0]} .. {series.dates[-1]}")

    print()
    print("  --- pre-Lehman window (2007-01-03 .. 2008-09-14) ---")
    pre, post = series.split_at(LEHMAN_DATE)
    rep_pre = diagnose(pre.vix, window=60, step=2)
    print_report(rep_pre)

    print()
    print("  --- post-Lehman window (2008-09-15 onward) ---")
    rep_post = diagnose(post.vix, window=60, step=2)
    print_report(rep_post)

    print()
    print("  --- full series 2007-2010 (one diagnostic) ---")
    rep_all = diagnose(series.vix, window=60, step=2)
    print_report(rep_all)


def run_ngrip() -> None:
    section("Benchmark 2: NGRIP delta-18O (NOAA paleo, DO events)")
    series = load_ngrip_d18o()
    if series is None:
        print("  !! could not fetch NGRIP from NOAA (offline / network error); skipping")
        return
    print(f"  loaded {len(series)} samples spanning "
          f"{series.age_ybp[0]:.0f} .. {series.age_ybp[-1]:.0f} years BP")

    # Window around the Bølling-Allerød (DO-1, ~14,690 BP).
    # NGRIP is ordered by *ascending age* (oldest last), so "shortly
    # before" the Holocene-warming transition means YOUNGER samples.
    da_age = DO_EVENTS_YBP[1]
    pre_age, pre_val = series.window_around_event(da_age, span=2000,
                                                     direction="older")
    print(f"  --- 2000-year window OLDER than DO-1 ({da_age} BP), "
          f"{len(pre_val)} samples ---")
    if len(pre_val) >= 25:
        # Reverse so time flows forward (older to younger)
        rep = diagnose(pre_val[::-1], window=min(20, len(pre_val) // 3),
                       step=1)
        print_report(rep)
    else:
        print("  too few samples")

    # Symmetric window straddling the transition
    sym_age, sym_val = series.window_around_event(da_age, span=2000,
                                                    direction="both")
    print()
    print(f"  --- 4000-year window AROUND DO-1, {len(sym_val)} samples ---")
    if len(sym_val) >= 25:
        rep = diagnose(sym_val[::-1], window=min(20, len(sym_val) // 3),
                       step=1)
        print_report(rep)
    else:
        print("  too few samples")


def run_lake() -> None:
    section("Benchmark 3: Carpenter-like Peter Lake (synthetic)")
    sim = simulate_carpenter_like(n_days=1000, transition_day=700, seed=2)
    print(f"  {len(sim)} synthetic daily samples; transition at day 700")

    pre = sim.values[:700]
    print()
    print("  --- pre-transition (days 0..699) ---")
    rep = diagnose(pre, window=80, step=3)
    print_report(rep)

    print()
    print("  --- full series (one diagnostic) ---")
    rep = diagnose(sim.values, window=80, step=3)
    print_report(rep)


def main() -> None:
    run_vix()
    run_ngrip()
    run_lake()
    print()


if __name__ == "__main__":
    main()
