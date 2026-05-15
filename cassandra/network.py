"""Address-space network: Hamming graph + Dijkstra shortest path.

This is the Systrophe address-space catcher pattern, repurposed as a
**failure-trajectory predictor**:

  1. Bin each time-series window's state into an N-bit address (the
     binarised quantile profile of the window).
  2. Build a graph whose nodes are observed addresses, edges connect
     addresses at Hamming distance <= `radius`, with edge weight =
     Hamming distance.
  3. Given a current address and a set of "post-transition" exemplar
     addresses, Dijkstra returns the shortest path from current to any
     exemplar — that's the most likely state trajectory if the
     transition proceeds.

For Cassandra v0.1 we expose just the **building blocks**: a network
constructor and a shortest-path routine. Identifying exemplars from
an unsupervised stream is left to higher-level callers (or future
auto-detection from the regime classifier's "post" flag).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class AddressNetwork:
    """Hamming graph + adjacency."""
    addresses: np.ndarray            # shape (n_nodes, n_bits), int 0/1
    adjacency: dict                  # node_idx -> list[(neighbour_idx, hamming)]
    radius: int
    n_bits: int


def _quantile_address(window: np.ndarray, n_bits: int) -> np.ndarray:
    """Bin a 1-D window into an n_bits bit address by per-bit quantiles
    of the window's own value distribution."""
    w = np.asarray(window, dtype=float).ravel()
    n = len(w)
    if n == 0:
        return np.zeros(n_bits, dtype=int)
    # Sort the window; bit k is set iff the k-th quantile of the
    # window's values is above the median. This is a stable per-window
    # signature -- the bit pattern reflects shape, not absolute level.
    quantiles = np.quantile(w, np.linspace(0, 1, n_bits + 2)[1:-1])
    med = float(np.median(w))
    return (quantiles > med).astype(int)


def address_of_window(window: np.ndarray, n_bits: int = 16) -> np.ndarray:
    """Public helper: shape-based address of a single window."""
    return _quantile_address(window, n_bits=int(n_bits))


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a != b))


def build_address_network(
    time_series: np.ndarray,
    window: int = 50,
    step: int = 5,
    n_bits: int = 16,
    radius: int = 4,
) -> AddressNetwork:
    """Slide a window across the series, hash each window to an
    address, and build a Hamming-radius graph."""
    x = np.asarray(time_series, dtype=float).ravel()
    n = len(x)
    if n < window + 1:
        raise ValueError(
            f"time series length {n} < window+1 ({window + 1})",
        )
    starts = np.arange(0, n - window + 1, step)
    addresses = np.zeros((len(starts), n_bits), dtype=int)
    for i, s in enumerate(starts):
        addresses[i] = _quantile_address(x[s:s + window], n_bits=n_bits)

    # Build adjacency on the Hamming graph
    adjacency: dict[int, list[tuple[int, int]]] = {
        i: [] for i in range(len(addresses))
    }
    for i in range(len(addresses)):
        for j in range(i + 1, len(addresses)):
            d = _hamming(addresses[i], addresses[j])
            if d <= radius:
                adjacency[i].append((j, d))
                adjacency[j].append((i, d))

    return AddressNetwork(
        addresses=addresses, adjacency=adjacency,
        radius=int(radius), n_bits=int(n_bits),
    )


def shortest_failure_path(
    network: AddressNetwork,
    source: int,
    exemplars: Iterable[int],
) -> tuple[list[int], int] | None:
    """Dijkstra shortest path from `source` to the nearest of `exemplars`.

    Returns
    -------
    (path, cost) where path is a list of node indices starting with
    `source` and ending in one of `exemplars`, and `cost` is the sum
    of Hamming-distance edge weights. Returns None if no path exists.
    """
    exemplars = set(int(e) for e in exemplars)
    if source in exemplars:
        return ([source], 0)
    n_nodes = len(network.addresses)
    if source < 0 or source >= n_nodes:
        raise ValueError(f"source {source} out of range [0, {n_nodes})")
    if not exemplars or max(exemplars) >= n_nodes or min(exemplars) < 0:
        raise ValueError("exemplars contains out-of-range indices")

    # Standard Dijkstra
    dist = {source: 0}
    prev: dict[int, int] = {}
    pq: list[tuple[int, int]] = [(0, source)]
    target_hit: int | None = None
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        if u in exemplars:
            target_hit = u
            break
        for v, w in network.adjacency[u]:
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if target_hit is None:
        return None
    # Reconstruct path
    path = [target_hit]
    while path[-1] != source:
        path.append(prev[path[-1]])
    path.reverse()
    return (path, int(dist[target_hit]))
