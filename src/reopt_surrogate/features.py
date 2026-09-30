"""Feature engineering and target scaling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .space import BUILDING_TYPES, CITIES, OUTPUTS

KW_OUTPUTS = {"pv_kw", "storage_kw", "storage_kwh"}


def target_scale(df: pd.DataFrame, output: str) -> np.ndarray:
    """Per-row scale making targets roughly size-invariant: kW/kWh by mean load, $ by annual kWh."""
    if output in KW_OUTPUTS:
        return (df["annual_kwh"].to_numpy(float) / 8760.0)
    return df["annual_kwh"].to_numpy(float)


def scale_targets(df: pd.DataFrame, outputs: list[str] = OUTPUTS) -> pd.DataFrame:
    return pd.DataFrame({o: df[o].to_numpy(float) / target_scale(df, o) for o in outputs}, index=df.index)


def unscale_targets(df: pd.DataFrame, Y: np.ndarray | pd.DataFrame, outputs: list[str] = OUTPUTS) -> pd.DataFrame:
    Y = np.asarray(Y)
    return pd.DataFrame({o: Y[:, j] * target_scale(df, o) for j, o in enumerate(outputs)}, index=df.index)


NUMERIC_RAW = ["annual_kwh", "energy_rate", "demand_rate", "tou_ratio", "export_rate_frac", "discount_rate",
               "elec_escalation", "tax_rate", "itc_pv", "itc_storage", "pv_cost_per_kw", "batt_cost_per_kw",
               "batt_cost_per_kwh", "analysis_years", "latitude", "longitude"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature matrix (fixed columns, so no fit state is needed)."""
    f = pd.DataFrame(index=df.index)
    for c in NUMERIC_RAW:
        f[c] = df[c].astype(float)
    f["log_annual_kwh"] = np.log(f["annual_kwh"])
    f["avg_load_kw"] = f["annual_kwh"] / 8760.0
    f["net_pv_cost"] = f["pv_cost_per_kw"] * (1 - f["itc_pv"])
    f["net_batt_cost_kw"] = f["batt_cost_per_kw"] * (1 - f["itc_storage"])
    f["net_batt_cost_kwh"] = f["batt_cost_per_kwh"] * (1 - f["itc_storage"])
    f["peak_energy_rate"] = f["energy_rate"] * f["tou_ratio"]
    f["export_rate"] = f["energy_rate"] * f["export_rate_frac"]
    f["real_discount"] = (1 + f["discount_rate"]) / (1 + f["elec_escalation"]) - 1
    f["demand_to_energy"] = f["demand_rate"] / f["energy_rate"]
    f["pv_cost_vs_energy"] = f["net_pv_cost"] / (f["energy_rate"] * 1500.0 * f["analysis_years"])
    f["batt_arbitrage"] = f["energy_rate"] * (f["tou_ratio"] - 1) * 365 / f["net_batt_cost_kwh"]
    f["annuity"] = (1 - (1 + f["real_discount"]) ** -f["analysis_years"]) / f["real_discount"].where(
        f["real_discount"].abs() > 1e-6, 1e-6)
    for b in BUILDING_TYPES:
        f[f"bt_{b}"] = (df["building_type"] == b).astype(float)
    for c in CITIES:
        f[f"city_{c}"] = (df["city"] == c).astype(float)
    return f.replace([np.inf, -np.inf], np.nan).fillna(0.0)
