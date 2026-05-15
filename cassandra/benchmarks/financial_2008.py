"""2008 financial-crisis benchmark via the CBOE VIX (FRED VIXCLS series).

Public source: Federal Reserve Economic Data (FRED), no auth needed.
URL: https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS

Cassandra should flag a regime change in the VIX time series around
the Lehman bankruptcy (2008-09-15). The known transition is one of
the cleanest in financial history: VIX jumped from ~25 (Aug 2008) to
80+ (late Oct 2008).

Pre-crisis baseline volatility:  ~15 (Jan 2007 - mid 2008)
Crisis peak:                     ~80 (late Oct 2008)
Post-crisis decay:               ~20 by late 2009

Cassandra's `diagnose(...)` on a pre-Lehman window should flag
'drifting' or 'near_critical' (the volatility had been creeping up
from mid-2007 onward); on a window straddling Lehman it should flag
'post' (transition has occurred).
"""

from __future__ import annotations

import csv
import datetime
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ._io import fetch_cached, is_offline_only


# Documented transition date — Lehman Brothers bankruptcy
LEHMAN_DATE = "2008-09-15"

# Pre-crisis stable regime, used for baseline-stats sanity checks
PRE_CRISIS_END = "2007-12-31"

FRED_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id=VIXCLS&cosd=2006-01-01&coed=2010-12-31"
)


@dataclass(frozen=True)
class VIXSeries:
    """Daily VIX closing values."""
    dates: np.ndarray            # numpy datetime64[D]
    vix: np.ndarray              # close
    known_transition_date: str   # "YYYY-MM-DD"

    def split_at(self, date_str: str) -> tuple["VIXSeries", "VIXSeries"]:
        """Return (pre, post) at date_str."""
        boundary = np.datetime64(date_str)
        mask_pre = self.dates < boundary
        return (
            VIXSeries(self.dates[mask_pre], self.vix[mask_pre],
                       self.known_transition_date),
            VIXSeries(self.dates[~mask_pre], self.vix[~mask_pre],
                       self.known_transition_date),
        )

    def __len__(self) -> int:
        return len(self.vix)


def _parse_fred_csv(text: str) -> tuple[list[str], list[float]]:
    """Parse FRED CSV (columns: observation_date, VIXCLS)."""
    lines = text.splitlines()
    dates: list[str] = []
    vals: list[float] = []
    reader = csv.reader(lines)
    header = next(reader)
    if header[0] not in ("observation_date", "DATE"):
        raise ValueError(f"unexpected FRED header: {header!r}")
    for row in reader:
        if len(row) < 2:
            continue
        d, v = row[0].strip(), row[1].strip()
        if not v or v == ".":
            continue
        try:
            vals.append(float(v))
            dates.append(d)
        except ValueError:
            continue
    return dates, vals


def load_vix_2008(force_refresh: bool = False) -> VIXSeries | None:
    """Load the FRED VIXCLS series spanning 2006-2010.

    Returns None if the file isn't cached and the network is
    unavailable (offline mode).
    """
    if is_offline_only() and not fetch_cached(FRED_URL, force=False):
        return None
    path = fetch_cached(FRED_URL, suffix=".csv", force=force_refresh)
    if path is None:
        return None
    dates_str, vals = _parse_fred_csv(path.read_text(encoding="utf-8"))
    dates = np.array([np.datetime64(d, "D") for d in dates_str])
    return VIXSeries(
        dates=dates, vix=np.array(vals, dtype=float),
        known_transition_date=LEHMAN_DATE,
    )
