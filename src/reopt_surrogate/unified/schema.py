"""The shared record: one row per run, holding the values REopt actually used (user inputs AND defaults).

Both sources convert to this format, so a model never sees which inputs were typed and which were defaults:
  - API database: defaults are already stored; api_export.sql reads them.
  - REopt.jl:     defaults are applied when REoptInputs is built; the Julia worker reads them back from the structs.

To add an input: add it to FIELDS, api_export.sql and jl_source.to_record, then to features() if it should drive
predictions. test_unified.py fails if a source stops supplying a field. Bump SCHEMA_VERSION if a meaning changes.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1

IDS = ["run_id", "source", "reopt_version", "created", "status", "group_id"]
CONTEXT = ["lat_deg", "lon_deg", "off_grid", "other_techs", "gen_allowed", "wind_allowed"]
LOAD = ["load_kwh", "load_peak_kw", "avg_monthly_peak_kw", "midday_share", "evening_share", "summer_share"]
TARIFF = ["rate_avg", "rate_max", "rate_min", "rate_midday", "rate_evening", "demand_cost_bau", "bill_bau",
          "wholesale_rate", "nem_limit_kw"]
FINANCE = ["analysis_years", "elec_escalation", "offtaker_discount", "owner_discount", "offtaker_tax", "owner_tax",
           "third_party", "lcc_bau"]
PV = ["pv_allowed", "pv_min_kw", "pv_max_kw", "pv_existing_kw", "pv_space_kw", "pv_cost_per_kw", "pv_om_per_kw",
      "pv_itc", "pv_macrs_years", "pv_macrs_bonus", "pv_state_ibi", "pv_utility_ibi", "pv_pbi_per_kwh",
      "pv_can_net_meter", "pv_cf"]
BATT = ["batt_allowed", "batt_min_kw", "batt_max_kw", "batt_min_kwh", "batt_max_kwh", "batt_cost_per_kw",
        "batt_cost_per_kwh", "batt_cost_constant", "batt_replace_per_kwh", "batt_om_frac", "batt_itc",
        "batt_macrs_years", "batt_grid_charge"]
GOALS = ["outage_hours", "critical_share", "voll", "re_min_frac", "co2_min_frac", "climate_obj", "health_obj"]
TARGETS = ["pv_kw", "batt_kw", "batt_kwh", "lcc", "capex"]
INPUTS = CONTEXT + LOAD + TARIFF + FINANCE + PV + BATT + GOALS
FIELDS = IDS + INPUTS + TARGETS
TEXT = {"run_id", "source", "reopt_version", "created", "status", "group_id"}


def group_id(lat: float, lon: float) -> str:
    """Same site -> same id in both sources. Train/test splits use this, so repeat runs never straddle a split."""
    return hashlib.md5(f"{lat:.3f}|{lon:.3f}".encode()).hexdigest()[:12]


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Exact columns, order and types. A missing column is an error rather than a silent blank."""
    missing = [c for c in FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"source is missing fields: {missing}")
    out = df[FIELDS].copy()
    for c in FIELDS:
        if c in TEXT:
            out[c] = out[c].astype(object).where(out[c].notna(), None)
        else:
            out[c] = pd.to_numeric(out[c].replace({"t": 1, "f": 0, True: 1, False: 0}), errors="coerce").astype(float)
    return out


def usable(df: pd.DataFrame) -> pd.Series:
    """Scope of the current model: solved, grid-connected, PV and/or battery (optionally generator or wind)."""
    rate = df["bill_bau"] / df["load_kwh"]
    return ((df["status"] == "ok") & (df["off_grid"] == 0) & (df["other_techs"] == 0)
            & ((df["pv_allowed"] == 1) | (df["batt_allowed"] == 1)) & (df["pv_existing_kw"].fillna(0) == 0)
            & df["load_kwh"].between(1e3, 1e9) & (df["load_peak_kw"] > 0) & (df["bill_bau"] > 0)
            & rate.between(0.005, 2) & (df["lcc_bau"] > 0) & df["lcc"].notna()
            # Profitable export with no size limit sends sizes to REopt's cap (1e9 kW), which teaches nothing.
            & (df["pv_kw"].fillna(0) < 100 * df["load_peak_kw"]) & (df["batt_kw"].fillna(0) < 100 * df["load_peak_kw"]))


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Size-independent model inputs. Uses only values known before the optimization."""
    pk = df["load_peak_kw"].clip(lower=1e-6)
    f = pd.DataFrame(index=df.index)
    f["log_load"] = np.log10(df["load_kwh"].clip(lower=1))
    f["load_factor"] = df["load_kwh"] / (pk * 8760)
    f["monthly_peak_ratio"] = df["avg_monthly_peak_kw"] / pk
    for c in ["midday_share", "evening_share", "summer_share", "rate_avg", "rate_midday", "rate_evening",
              "analysis_years", "elec_escalation", "third_party", "pv_om_per_kw", "pv_itc", "pv_macrs_bonus",
              "pv_state_ibi", "pv_utility_ibi", "pv_pbi_per_kwh", "pv_cf", "batt_cost_per_kw", "batt_cost_per_kwh",
              "batt_replace_per_kwh", "batt_om_frac", "batt_itc", "batt_grid_charge", "outage_hours",
              "climate_obj", "health_obj", "gen_allowed", "wind_allowed"]:
        f[c] = df[c]
    f["pv_cost_per_kw"] = df["pv_cost_per_kw"].clip(upper=2e4)
    f["rate_spread"] = df["rate_max"] - df["rate_min"]
    f["bill_per_kwh"] = df["bill_bau"] / df["load_kwh"]
    f["demand_per_kw"] = df["demand_cost_bau"] / (12 * df["avg_monthly_peak_kw"].clip(lower=1e-6))
    f["wholesale_rate"] = df["wholesale_rate"].fillna(0)
    f["nem_ratio"] = (df["nem_limit_kw"].fillna(0) * df["pv_can_net_meter"].fillna(0) / pk).clip(0, 100)
    f["discount"] = np.where(df["third_party"] == 1, df["owner_discount"], df["offtaker_discount"])
    f["tax"] = np.where(df["third_party"] == 1, df["owner_tax"], df["offtaker_tax"])
    f["pv_macrs"] = (df["pv_macrs_years"] > 0).astype(float)
    f["batt_macrs"] = (df["batt_macrs_years"] > 0).astype(float)
    f["batt_fixed_per_peak"] = (df["batt_cost_constant"] / pk).clip(upper=1e5)
    f["critical_share"] = np.where(df["outage_hours"] > 0, df["critical_share"], 0.0)
    f["voll"] = np.where(df["outage_hours"] > 0, df["voll"].clip(upper=1000), 0.0)
    f["re_min_frac"], f["co2_min_frac"] = df["re_min_frac"].fillna(0), df["co2_min_frac"].fillna(0)
    f["pv_allowed"], f["batt_allowed"] = df["pv_allowed"], df["batt_allowed"]
    for c in ["pv_min_kw", "pv_max_kw", "pv_space_kw", "batt_min_kw", "batt_max_kw", "batt_min_kwh", "batt_max_kwh"]:
        f[c + "_ratio"] = (df[c].fillna(0) / pk).clip(0, 100)
    return f.astype(float).replace([np.inf, -np.inf], np.nan)


def hourly_stats(load, rates, steps_per_hour: int = 1) -> dict[str, float]:
    """Load-shape and rate statistics. api_export.sql computes the same definitions in the database."""
    load, n = np.asarray(load, float), int(steps_per_hour)
    i = np.arange(len(load))
    hour, doy = (i // n) % 24, i // (24 * n) + 1
    tot = load.sum()
    share = lambda m: float(load[m].sum() / tot) if tot else np.nan  # noqa: E731
    out = {"load_kwh": float(tot / n), "load_peak_kw": float(load.max()),
           "midday_share": share((hour >= 10) & (hour <= 15)), "evening_share": share((hour >= 17) & (hour <= 21)),
           "summer_share": share((doy >= 152) & (doy <= 273))}
    r = np.asarray(rates if rates is not None else [], float)
    h = (np.arange(len(r)) // n) % 24
    mean = lambda m: float(r[m].mean()) if len(r) and m.any() else np.nan  # noqa: E731
    out.update(rate_avg=mean(h >= 0), rate_max=float(r.max()) if len(r) else np.nan,
               rate_min=float(r.min()) if len(r) else np.nan, rate_midday=mean((h >= 10) & (h <= 15)),
               rate_evening=mean((h >= 17) & (h <= 21)))
    return out
