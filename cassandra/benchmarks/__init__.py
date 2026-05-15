"""Cassandra benchmarks.

  - `synthetic.py`: known-truth saddle-node fold simulation.
  - `financial_2008.py`: VIX index across the 2008 crash (FRED).
  - `dansgaard_oeschger.py`: NGRIP delta-18O ice core (NOAA paleo).
  - `lake_eutrophication.py`: Carpenter 2011-style synthetic + CSV loader.
"""

from .synthetic import (
    SaddleNodeSimulation,
    simulate_saddle_node_fold,
)
from .financial_2008 import (
    LEHMAN_DATE,
    VIXSeries,
    load_vix_2008,
)
from .dansgaard_oeschger import (
    DO_EVENTS_YBP,
    NGRIPSeries,
    YD_HOLOCENE_YBP,
    load_ngrip_d18o,
)
from .lake_eutrophication import (
    REGIME_SHIFT_DATE,
    LakeSeries,
    load_lake_from_csv,
    simulate_carpenter_like,
)

__all__ = [
    "DO_EVENTS_YBP",
    "LEHMAN_DATE",
    "LakeSeries",
    "NGRIPSeries",
    "REGIME_SHIFT_DATE",
    "SaddleNodeSimulation",
    "VIXSeries",
    "YD_HOLOCENE_YBP",
    "load_lake_from_csv",
    "load_ngrip_d18o",
    "load_vix_2008",
    "simulate_carpenter_like",
    "simulate_saddle_node_fold",
]
