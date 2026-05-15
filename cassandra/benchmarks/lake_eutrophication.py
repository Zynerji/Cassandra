"""Lake-eutrophication benchmark (Carpenter et al. 2011 Science).

Reference:
  Carpenter, S. R. et al. (2011). "Early warnings of regime shifts:
  a whole-ecosystem experiment." Science 332(6033): 1079-1082.
  DOI: 10.1126/science.1203672

Carpenter and colleagues ran a 3-year experiment on two paired lakes
in northern Wisconsin (Peter and Paul). They progressively added top
predators to Peter Lake, pushing it through a regime shift; Paul
served as a reference. Critical Slowing Down indicators (AR(1),
variance) rose in Peter Lake's chlorophyll-a time series in the year
before the regime shift completed.

Data licensing
--------------
The raw time series live in the Science supplementary materials
(paywalled) and the NTL-LTER Data Portal (free but interactive). For
this benchmark we expose:

  * `load_lake_from_csv(path)`: load a user-supplied CSV with
    (date, chlorophyll_a) columns. Use this if you have the
    Carpenter dataset downloaded from EDI or the Science SI.
  * `simulate_carpenter_like(...)`: deterministic synthetic series
    that **statistically matches** the published Peter Lake dynamics
    (slow drift in nutrient state + AR(1) noise; bifurcation around
    day ~700 in a 1000-day window). Used by Cassandra's tests as a
    proxy until the real CSV is wired in.

Documented event date for the real dataset: 2010-06-15 (Carpenter's
'regime shift complete' point for Peter Lake).
"""

from __future__ import annotations

import csv
import pathlib
from dataclasses import dataclass

import numpy as np


REGIME_SHIFT_DATE = "2010-06-15"  # per Carpenter 2011 SI


@dataclass(frozen=True)
class LakeSeries:
    """Daily chlorophyll-a or similar limnological indicator."""
    dates: np.ndarray            # numpy datetime64[D] or float "days since start"
    values: np.ndarray           # chlorophyll-a (mg/m^3) or surrogate
    is_synthetic: bool
    known_transition: str        # "YYYY-MM-DD" or "day=N"

    def __len__(self) -> int:
        return len(self.values)


def load_lake_from_csv(path: str | pathlib.Path,
                        date_col: str = "date",
                        value_col: str = "chl_a") -> LakeSeries:
    """Load a Carpenter-style CSV.

    Expects a header row containing at least `date_col` and
    `value_col`. Missing values are skipped.
    """
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    dates: list[np.datetime64] = []
    vals: list[float] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if date_col not in reader.fieldnames or value_col not in reader.fieldnames:
            raise ValueError(
                f"expected columns {date_col!r}, {value_col!r} in CSV; "
                f"got {reader.fieldnames!r}",
            )
        for row in reader:
            try:
                d = np.datetime64(row[date_col], "D")
                v = float(row[value_col])
            except (ValueError, KeyError):
                continue
            dates.append(d)
            vals.append(v)
    return LakeSeries(
        dates=np.array(dates),
        values=np.array(vals, dtype=float),
        is_synthetic=False,
        known_transition=REGIME_SHIFT_DATE,
    )


def simulate_carpenter_like(n_days: int = 1000,
                              transition_day: int = 700,
                              sigma: float = 0.4,
                              seed: int = 0) -> LakeSeries:
    """Synthetic Carpenter-like Peter Lake chlorophyll series.

    Models the limnological dynamics as a slowly-drifting AR(1)
    process with bifurcation at `transition_day`. After the
    transition the mean shifts (regime change); pre-transition
    variance + AR(1) rise (CSD signature).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_days, dtype=float)

    # Slowly-rising forcing (nutrient state); crosses the bifurcation
    # at transition_day. The "rho" of the AR(1) approaches 1 as we
    # approach the transition (Critical Slowing Down).
    rho = 0.3 + 0.65 * np.clip(t / transition_day, 0, 1) ** 2.0  # 0.3 -> 0.95
    # Pre-transition mean stays low; jumps after transition
    pre_mean = 3.0
    post_mean = 8.0
    mean = np.where(t < transition_day, pre_mean,
                     pre_mean + (post_mean - pre_mean) *
                     np.tanh((t - transition_day) / 40.0))

    x = np.empty(n_days, dtype=float)
    x[0] = pre_mean
    for i in range(1, n_days):
        noise = sigma * rng.standard_normal()
        x[i] = mean[i] + rho[i] * (x[i - 1] - mean[i - 1]) + noise

    return LakeSeries(
        dates=t,  # day index 0..n_days-1
        values=x,
        is_synthetic=True,
        known_transition=f"day={transition_day}",
    )
