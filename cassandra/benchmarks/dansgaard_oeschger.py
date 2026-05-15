"""Dansgaard-Oeschger climate transitions, NGRIP delta-18O ice core.

Public source: NOAA Paleoclimatology (NCEI), no auth needed.
URL: https://www.ncei.noaa.gov/pub/data/paleo/icecore/greenland/summit/ngrip/isotopes/ngrip-d18o-50yr.txt

Format: 50-year resolution; columns are (age years BP, delta-18O
permille). Step-function values; each is repeated for the interval
endpoints. The header sits at line ~79; data is the rest.

Dansgaard-Oeschger (DO) events are abrupt climate transitions:
warm/cold flips of ~5-10 deg C over decades-to-centuries, seen as
~5 permille jumps in d18O. Rasmussen 2014 catalogues 25 DO events
in the NGRIP record between ~14,690 BP (Bolling-Allerod, DO-1)
and ~120,000 BP (DO-25).

Some — not all — DO transitions show Critical Slowing Down precursors
(Dakos 2008 PNAS analyses 8 paleoclimate transitions). The most
robust CSD signature is on the Bolling-Allerod warming (DO-1) and the
Younger Dryas / Holocene transition (~11,700 BP, sometimes referred
to as "DO-0").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._io import fetch_cached, is_offline_only


NGRIP_URL = (
    "https://www.ncei.noaa.gov/pub/data/paleo/icecore/greenland/"
    "summit/ngrip/isotopes/ngrip-d18o-50yr.txt"
)


# Documented DO event ages (years before 2000 AD) from Rasmussen et al.
# 2014, "A stratigraphic framework for abrupt climatic changes during
# the Last Glacial period based on three synchronized Greenland
# ice-core records" (Quaternary Science Reviews). Approximate
# midpoints of the transition intervals.
DO_EVENTS_YBP: dict[int, float] = {
    1: 14_692,        # Bolling-Allerod warming
    2: 23_340,
    3: 27_780,
    4: 28_900,
    5: 32_500,
    6: 33_740,
    7: 35_480,
    8: 38_220,
    9: 40_160,
    10: 41_460,
    11: 43_340,
    12: 46_860,
    13: 49_280,
    14: 54_220,
    15: 55_800,
    16: 58_280,
    17: 59_440,
    18: 64_100,
    19: 72_340,
    20: 76_440,
    21: 85_060,
    22: 90_040,
    23: 104_040,
    24: 106_750,
    25: 115_370,
}

# Younger-Dryas to Holocene transition (often called "DO-0")
YD_HOLOCENE_YBP: float = 11_703


@dataclass(frozen=True)
class NGRIPSeries:
    """NGRIP delta-18O time series."""
    age_ybp: np.ndarray          # ascending; years before 2000 AD
    d18O: np.ndarray             # permille
    documented_events_ybp: dict  # DO event index -> age (ybp)
    yd_holocene_ybp: float

    def __len__(self) -> int:
        return len(self.d18O)

    def window_around_event(self, ybp: float, span: int = 1000,
                              direction: str = "younger") -> tuple[np.ndarray, np.ndarray]:
        """Return (age, d18O) for samples within `span` years of `ybp`.

        `direction`: 'younger' = age < ybp, 'older' = age > ybp,
        'both' = symmetric.
        """
        if direction == "younger":
            mask = (self.age_ybp >= ybp) & (self.age_ybp < ybp + span)
        elif direction == "older":
            mask = (self.age_ybp >= ybp - span) & (self.age_ybp < ybp)
        else:
            mask = (self.age_ybp >= ybp - span) & (self.age_ybp <= ybp + span)
        return self.age_ybp[mask], self.d18O[mask]


def _parse_ngrip(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse the NGRIP file: skip header until 'Age d18O', then read two-col rows."""
    lines = text.splitlines()
    # Find the column-name line
    start = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("Age") and "d18O" in s:
            start = i + 1
            break
    if start is None:
        raise ValueError("could not locate NGRIP data start")
    ages: list[float] = []
    vals: list[float] = []
    for line in lines[start:]:
        s = line.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        try:
            a = float(parts[0].replace(",", ""))
            v = float(parts[1])
        except ValueError:
            continue
        ages.append(a)
        vals.append(v)
    if len(ages) < 100:
        raise ValueError(f"only parsed {len(ages)} rows; file format may have changed")
    # The file has duplicate rows for interval endpoints; collapse:
    a = np.array(ages, dtype=float)
    v = np.array(vals, dtype=float)
    # Keep one row per unique age (keep the first occurrence)
    _, idx = np.unique(a, return_index=True)
    idx.sort()
    return a[idx], v[idx]


def load_ngrip_d18o(force_refresh: bool = False) -> NGRIPSeries | None:
    """Load NGRIP delta-18O time series from NOAA. Returns None on
    offline failure."""
    if is_offline_only() and fetch_cached(NGRIP_URL) is None:
        return None
    path = fetch_cached(NGRIP_URL, suffix=".txt", force=force_refresh)
    if path is None:
        return None
    ages, vals = _parse_ngrip(path.read_text(encoding="utf-8", errors="replace"))
    return NGRIPSeries(
        age_ybp=ages, d18O=vals,
        documented_events_ybp=dict(DO_EVENTS_YBP),
        yd_holocene_ybp=YD_HOLOCENE_YBP,
    )
