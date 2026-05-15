"""cassandra: domain-agnostic critical-transition detector.

Public API:
  - diagnose(time_series, ...) -> Diagnosis
  - Diagnosis dataclass with regime / divergence_power / transition_eta / verdict
"""

from __future__ import annotations

from .detector import Diagnosis, diagnose
from .regime import (
    SlowingDownIndicators,
    compute_slowing_down,
)
from .power_law import (
    PowerLawFit,
    fit_power_law,
)
from .network import (
    AddressNetwork,
    build_address_network,
    shortest_failure_path,
)

__all__ = [
    "AddressNetwork",
    "Diagnosis",
    "PowerLawFit",
    "SlowingDownIndicators",
    "build_address_network",
    "compute_slowing_down",
    "diagnose",
    "fit_power_law",
    "shortest_failure_path",
]

__version__ = "0.1.0"
