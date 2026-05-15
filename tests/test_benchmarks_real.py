"""Tests for the real-data loaders.

Live-fetch tests are skipped if the cache is empty and the network
is unreachable (so CI without network still passes).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from cassandra import diagnose
from cassandra.benchmarks import (
    LEHMAN_DATE,
    DO_EVENTS_YBP,
    YD_HOLOCENE_YBP,
    load_lake_from_csv,
    load_ngrip_d18o,
    load_vix_2008,
    simulate_carpenter_like,
)


# ---------------------------------------------------------------------------
# VIX 2008 (FRED, live-fetch + cache)
# ---------------------------------------------------------------------------


def test_vix_loader_lehman_date_documented():
    """LEHMAN_DATE constant is the documented transition reference."""
    assert LEHMAN_DATE == "2008-09-15"


def test_vix_loader_fetches_or_skips():
    """Load VIX from FRED; skip if no network and no cache."""
    series = load_vix_2008()
    if series is None:
        pytest.skip("VIX FRED fetch failed (offline?); cache empty")
    assert len(series) > 500
    assert series.dates[0] < np.datetime64("2007-01-01")
    assert series.dates[-1] > np.datetime64("2010-01-01")
    # Pre-Lehman max VIX should be modest; crisis peak should be >50
    pre, post = series.split_at(LEHMAN_DATE)
    assert pre.vix.max() < 50, f"pre-Lehman VIX max {pre.vix.max()} too high"
    assert post.vix.max() > 50, f"post-Lehman VIX max {post.vix.max()} too low"


def test_vix_pre_lehman_diagnose_not_stable():
    """The pre-Lehman buildup should produce at LEAST a 'drifting'
    diagnosis (not the full 'near_critical' since equity vol CSD is
    weak in the literature)."""
    series = load_vix_2008()
    if series is None:
        pytest.skip("VIX cache empty + offline")
    pre, _ = series.split_at(LEHMAN_DATE)
    rep = diagnose(pre.vix, window=60, step=2)
    assert rep.regime in {"drifting", "near_critical"}, (
        f"expected drifting/near_critical; got {rep.regime!r} ({rep.notes})"
    )


# ---------------------------------------------------------------------------
# NGRIP delta-18O (NOAA paleo, live-fetch + cache)
# ---------------------------------------------------------------------------


def test_ngrip_events_documented():
    """Rasmussen 2014 DO event ages are present."""
    assert DO_EVENTS_YBP[1] == 14_692         # Bolling-Allerod
    assert YD_HOLOCENE_YBP == 11_703


def test_ngrip_loader_fetches_or_skips():
    series = load_ngrip_d18o()
    if series is None:
        pytest.skip("NGRIP NOAA fetch failed; cache empty")
    assert len(series) > 1000
    # Age range should span the last glacial period
    assert series.age_ybp.min() < 1000
    assert series.age_ybp.max() > 100_000
    # d18O should be in the canonical -50..-30 range
    assert -50 < series.d18O.min() < -30
    assert -50 < series.d18O.max() < -30


def test_ngrip_window_around_do1():
    series = load_ngrip_d18o()
    if series is None:
        pytest.skip("NGRIP cache empty + offline")
    ages, vals = series.window_around_event(DO_EVENTS_YBP[1], span=2000,
                                              direction="both")
    assert len(vals) > 30
    # Span 4000 years total => about 80 samples at 50-yr resolution
    assert 60 < len(vals) < 100


def test_ngrip_diagnose_runs_on_do1_window():
    series = load_ngrip_d18o()
    if series is None:
        pytest.skip("NGRIP cache empty + offline")
    _, vals = series.window_around_event(DO_EVENTS_YBP[1], span=2000,
                                            direction="both")
    rep = diagnose(vals[::-1], window=min(20, len(vals) // 3), step=1)
    # Just verify it runs cleanly on a real paleo signal
    assert rep.regime in {"stable", "drifting", "near_critical", "post"}


# ---------------------------------------------------------------------------
# Carpenter-style synthetic lake (always available, deterministic)
# ---------------------------------------------------------------------------


def test_carpenter_synthetic_is_reproducible():
    s1 = simulate_carpenter_like(n_days=500, transition_day=350, seed=42)
    s2 = simulate_carpenter_like(n_days=500, transition_day=350, seed=42)
    assert np.array_equal(s1.values, s2.values)


def test_carpenter_synthetic_metadata():
    s = simulate_carpenter_like(n_days=1000, transition_day=700, seed=0)
    assert s.is_synthetic
    assert s.known_transition == "day=700"
    assert len(s) == 1000


def test_carpenter_synthetic_pre_transition_near_critical():
    """The pre-transition segment should hit the STRONG near_critical
    rule because Critical Slowing Down is built into the simulation."""
    s = simulate_carpenter_like(n_days=1000, transition_day=700, seed=2)
    rep = diagnose(s.values[:700], window=80, step=3)
    assert rep.regime == "near_critical", (
        f"synthetic Carpenter pre-transition must be near_critical; "
        f"got {rep.regime!r} ({rep.notes})"
    )
    assert rep.ar1_trend_tau > 0.5
    assert rep.var_trend_tau > 0.5


def test_lake_loader_from_csv_round_trip(tmp_path):
    """Round-trip a synthetic series through the CSV loader."""
    s = simulate_carpenter_like(n_days=300, transition_day=200, seed=1)
    p = tmp_path / "fake_lake.csv"
    # Synthesise a fake date column to test the CSV path
    rows = ["date,chl_a"]
    for i, v in enumerate(s.values):
        rows.append(f"2010-01-{(i % 30) + 1:02d},{v}")
    # Make dates unique (year offset by i // 30)
    p.write_text("\n".join(rows[:1] + [
        f"{2008 + (i // 30):04d}-{(i % 12) + 1:02d}-15,{v}"
        for i, v in enumerate(s.values)
    ]), encoding="utf-8")
    loaded = load_lake_from_csv(p)
    assert len(loaded) == len(s.values)
    assert not loaded.is_synthetic
    np.testing.assert_allclose(loaded.values, s.values, atol=1e-6)


def test_lake_loader_csv_missing_column_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("date,wrong_column\n2020-01-01,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_lake_from_csv(p)
