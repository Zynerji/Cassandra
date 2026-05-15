"""Cassandra tests."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from cassandra import (
    Diagnosis,
    PowerLawFit,
    SlowingDownIndicators,
    build_address_network,
    compute_slowing_down,
    diagnose,
    fit_power_law,
    shortest_failure_path,
)
from cassandra.benchmarks import simulate_saddle_node_fold
from cassandra.network import address_of_window


# ---------------------------------------------------------------------------
# Slowing-down indicators
# ---------------------------------------------------------------------------


def test_slowing_down_iid_noise_flat_trends():
    """Stationary white noise: AR(1) and variance should NOT trend."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2000)
    ind = compute_slowing_down(x, window=100, step=5)
    assert isinstance(ind, SlowingDownIndicators)
    assert abs(ind.ar1_trend_tau) < 0.3
    assert abs(ind.var_trend_tau) < 0.3


def test_slowing_down_short_series_raises():
    with pytest.raises(ValueError):
        compute_slowing_down(np.arange(10), window=50)


def test_slowing_down_ar1_rising_in_saddle_node():
    """The saddle-node simulation should produce a clearly rising AR(1)."""
    sim = simulate_saddle_node_fold(n_steps=4000, sigma=0.15, seed=1)
    cutoff = sim.bifurcation_index
    x_pre = sim.x[:cutoff]
    ind = compute_slowing_down(x_pre, window=200, step=10)
    assert ind.ar1_trend_tau > 0.3, (
        f"expected rising AR(1) before bifurcation, got tau={ind.ar1_trend_tau:.3f}"
    )


def test_slowing_down_variance_rising_in_saddle_node():
    """Variance should also trend up before the bifurcation."""
    sim = simulate_saddle_node_fold(n_steps=4000, sigma=0.15, seed=1)
    cutoff = sim.bifurcation_index
    x_pre = sim.x[:cutoff]
    ind = compute_slowing_down(x_pre, window=200, step=10)
    assert ind.var_trend_tau > 0.3, (
        f"expected rising variance before bifurcation, got tau={ind.var_trend_tau:.3f}"
    )


# ---------------------------------------------------------------------------
# Power-law fit
# ---------------------------------------------------------------------------


def test_power_law_recovers_planted_exponent():
    """Planted y = (101 - i)^(-1) -> exponent ~ -1.0 (Phase 2a-like)."""
    t_to_end = np.arange(100, 0, -1, dtype=float)
    y = t_to_end ** (-1.0)
    fit = fit_power_law(y, fit_window_fraction=1.0)
    assert fit.power == pytest.approx(-1.0, abs=0.01)
    assert fit.residual_rms < 1e-6
    assert fit.is_diverging


def test_power_law_recovers_negative_two():
    t_to_end = np.arange(100, 0, -1, dtype=float)
    y = t_to_end ** (-2.0)
    fit = fit_power_law(y, fit_window_fraction=1.0)
    assert fit.power == pytest.approx(-2.0, abs=0.05)
    assert fit.is_diverging


def test_power_law_flat_signal_not_diverging():
    y = np.ones(100, dtype=float)
    fit = fit_power_law(y)
    assert not fit.is_diverging


def test_power_law_short_signal_raises():
    with pytest.raises(ValueError):
        fit_power_law(np.array([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# Network + Dijkstra
# ---------------------------------------------------------------------------


def test_address_of_window_returns_bits():
    rng = np.random.default_rng(0)
    w = rng.standard_normal(100)
    a = address_of_window(w, n_bits=16)
    assert a.shape == (16,)
    assert set(a.tolist()) <= {0, 1}


def test_build_address_network_smoke():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    net = build_address_network(x, window=50, step=10, n_bits=16, radius=8)
    assert net.addresses.shape[1] == 16
    assert net.n_bits == 16
    assert net.radius == 8


def test_dijkstra_self_to_self_zero():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    net = build_address_network(x, window=50, step=10, n_bits=16, radius=16)
    path, cost = shortest_failure_path(net, source=0, exemplars=[0])
    assert path == [0]
    assert cost == 0


def test_dijkstra_finds_path_in_connected_graph():
    """Densely connected network: every node should have a path to any other."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(800)
    net = build_address_network(x, window=50, step=5, n_bits=16, radius=16)
    n = len(net.addresses)
    if n < 5:
        pytest.skip("not enough nodes")
    result = shortest_failure_path(net, source=0, exemplars=[n - 1])
    assert result is not None
    path, cost = result
    assert path[0] == 0
    assert path[-1] == n - 1


def test_dijkstra_disconnected_returns_none():
    """Tiny radius -> graph disconnected -> no path."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(800)
    # radius=0 means edges only between identical addresses
    net = build_address_network(x, window=50, step=5, n_bits=32, radius=0)
    n = len(net.addresses)
    # Find two nodes that ARE different (Hamming > 0 from each other)
    from cassandra.network import _hamming
    target = None
    for j in range(1, n):
        if _hamming(net.addresses[0], net.addresses[j]) > 0:
            target = j
            break
    if target is None:
        pytest.skip("addresses all identical")
    result = shortest_failure_path(net, source=0, exemplars=[target])
    assert result is None


# ---------------------------------------------------------------------------
# End-to-end diagnose() on saddle-node benchmark
# ---------------------------------------------------------------------------


def test_diagnose_iid_noise_is_stable():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(2000)
    rep = diagnose(x, window=100, step=5)
    assert isinstance(rep, Diagnosis)
    assert rep.regime in {"stable", "drifting"}
    # Mostly stable on iid noise:
    assert rep.ar1_trend_tau < 0.3 or rep.var_trend_tau < 0.3


def test_diagnose_saddle_node_flags_near_critical():
    """The acid test: Cassandra correctly flags the pre-bifurcation
    segment of the saddle-node simulation as approaching critical."""
    sim = simulate_saddle_node_fold(n_steps=4000, sigma=0.15, seed=1)
    x_pre = sim.x[:sim.bifurcation_index]
    rep = diagnose(x_pre, window=200, step=10)
    assert rep.regime in {"near_critical", "drifting"}, (
        f"expected near_critical/drifting on pre-bifurcation segment; "
        f"got {rep.regime!r} (notes: {rep.notes})"
    )
    # AR(1) trend must be positive and substantial:
    assert rep.ar1_trend_tau > 0.3
    # Variance must trend up:
    assert rep.var_trend_tau > 0.3


def test_diagnose_returns_finite_power_law():
    sim = simulate_saddle_node_fold(n_steps=4000, sigma=0.15, seed=1)
    x_pre = sim.x[:sim.bifurcation_index]
    rep = diagnose(x_pre, window=200, step=10)
    if rep.divergence_power is not None:
        assert np.isfinite(rep.divergence_power)


def test_diagnose_short_series_raises():
    with pytest.raises(ValueError):
        diagnose(np.arange(15))


def test_diagnose_includes_subobjects():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(1000)
    rep = diagnose(x, window=80, step=5)
    assert rep.indicators is not None
    assert rep.power_law_fit is not None or rep.divergence_power is None
    assert rep.network is not None
