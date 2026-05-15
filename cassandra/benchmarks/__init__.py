"""Cassandra benchmarks.

  - `synthetic.py`: known-truth synthetic time series with a fold/
    saddle-node bifurcation. Verified-detection target.
  - `dansgaard_oeschger.py`: loader stub for ice-core data.
  - `lake_mendota.py`: loader stub for Carpenter 2011.
"""

from .synthetic import (
    SaddleNodeSimulation,
    simulate_saddle_node_fold,
)

__all__ = [
    "SaddleNodeSimulation",
    "simulate_saddle_node_fold",
]
