"""Input-space definition, sampling (LHS / Sobol) and validation for commercial-building REopt runs."""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import qmc

# CRB reference cities (REopt `city` names) with lat/lon of the representative TMY site.
CITIES: dict[str, tuple[float, float]] = {
    "Miami": (25.80, -80.29),
    "Houston": (29.98, -95.36),
    "Phoenix": (33.43, -112.01),
    "Atlanta": (33.64, -84.43),
    "LasVegas": (36.08, -115.15),
    "LosAngeles": (33.94, -118.41),
    "SanFrancisco": (37.62, -122.37),
    "Baltimore": (39.18, -76.67),
    "Albuquerque": (35.04, -106.62),
    "Seattle": (47.45, -122.31),
    "Chicago": (41.99, -87.92),
    "Boulder": (39.99, -105.26),
    "Minneapolis": (44.88, -93.23),
    "Helena": (46.60, -111.97),
    "Duluth": (46.84, -92.19),
    "Fairbanks": (64.80, -147.88),
}

BUILDING_TYPES = [
    "MediumOffice",
    "LargeOffice",
    "SmallOffice",
    "RetailStore",
    "Warehouse",
    "PrimarySchool",
    "Hospital",
    "SmallHotel",
    "FullServiceRest",
    "Supermarket",
]


@dataclass(frozen=True)
class Numeric:
    name: str
    low: float
    high: float
    log: bool = False
    integer: bool = False

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        if self.log:
            v = np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low)))
        else:
            v = self.low + u * (self.high - self.low)
        return np.round(v) if self.integer else v


@dataclass(frozen=True)
class Categorical:
    name: str
    choices: tuple[str, ...]

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        idx = np.minimum((u * len(self.choices)).astype(int), len(self.choices) - 1)
        return np.array(self.choices, dtype=object)[idx]


@dataclass
class InputSpace:
    numeric: list[Numeric] = field(default_factory=list)
    categorical: list[Categorical] = field(default_factory=list)

    @property
    def dim(self) -> int:
        return len(self.numeric) + len(self.categorical)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.categorical] + [p.name for p in self.numeric]

    def _unit_to_frame(self, u: np.ndarray) -> pd.DataFrame:
        cols = {}
        j = 0
        for p in self.categorical:
            cols[p.name] = p.from_unit(u[:, j])
            j += 1
        for p in self.numeric:
            cols[p.name] = p.from_unit(u[:, j])
            j += 1
        df = pd.DataFrame(cols)
        df["latitude"] = df["city"].map(lambda c: CITIES[c][0])
        df["longitude"] = df["city"].map(lambda c: CITIES[c][1])
        return df

    def sample(self, n: int, method: str = "sobol", seed: int = 0) -> pd.DataFrame:
        """Draw n points. method: 'sobol' | 'lhs' | 'random'."""
        if method == "sobol":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                u = qmc.Sobol(d=self.dim, scramble=True, seed=seed).random(n)
        elif method == "lhs":
            u = qmc.LatinHypercube(d=self.dim, seed=seed).random(n)
        elif method == "random":
            u = np.random.default_rng(seed).random((n, self.dim))
        else:
            raise ValueError(f"unknown sampling method {method!r}")
        df = self._unit_to_frame(u)
        return df.reset_index(drop=True)

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a boolean frame (one column per parameter) of in-range flags; raises on missing columns."""
        missing = [n for n in self.names if n not in df.columns]
        if missing:
            raise ValueError(f"missing input columns: {missing}")
        ok = pd.DataFrame(index=df.index)
        for p in self.categorical:
            ok[p.name] = df[p.name].isin(p.choices)
        for p in self.numeric:
            ok[p.name] = df[p.name].between(p.low, p.high)
        return ok

    def check(self, row: dict) -> list[str]:
        """List of human-readable problems for a single input dict (empty list = valid)."""
        ok = self.validate(pd.DataFrame([row]))
        return [f"{c}={row[c]!r} outside validation range" for c in ok.columns if not ok.loc[0, c]]


def default_space() -> InputSpace:
    return InputSpace(
        categorical=[
            Categorical("building_type", tuple(BUILDING_TYPES)),
            Categorical("city", tuple(CITIES)),
        ],
        numeric=[
            Numeric("annual_kwh", 2.0e5, 5.0e6, log=True),
            Numeric("energy_rate", 0.05, 0.25),  # $/kWh blended
            Numeric("demand_rate", 0.0, 25.0),  # $/kW-month
            Numeric("tou_ratio", 1.0, 3.0),  # peak / off-peak energy price (1 = flat)
            Numeric("export_rate_frac", 0.0, 1.0),  # wholesale export rate as fraction of energy_rate
            Numeric("discount_rate", 0.04, 0.12),
            Numeric("elec_escalation", 0.0, 0.05),
            Numeric("tax_rate", 0.0, 0.30),
            Numeric("itc_pv", 0.0, 0.50),
            Numeric("itc_storage", 0.0, 0.50),
            Numeric("pv_cost_per_kw", 900.0, 2500.0),
            Numeric("batt_cost_per_kw", 300.0, 1200.0),
            Numeric("batt_cost_per_kwh", 200.0, 800.0),
            Numeric("analysis_years", 15, 30, integer=True),
        ],
    )


# Outputs the surrogate predicts.
OUTPUTS = [
    "pv_kw",
    "storage_kw",
    "storage_kwh",
    "lcc",
    "npv",
    "capex",
    "year1_utility_cost",
    "year1_savings",
]


def input_hash(row: dict, ndigits: int = 8) -> str:
    """Stable hash of an input dict, used for dedup/resume."""
    clean = {}
    for k in sorted(row):
        v = row[k]
        if isinstance(v, (float, np.floating)):
            v = round(float(v), ndigits)
        elif isinstance(v, (np.integer,)):
            v = int(v)
        clean[k] = v
    return hashlib.sha1(json.dumps(clean, sort_keys=True).encode()).hexdigest()[:16]
