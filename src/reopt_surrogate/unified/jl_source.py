"""Run REopt.jl scenarios (ordinary inputs.json files) and store them in the shared record format.

An inputs.json usually lists only what differs from the defaults. The Julia worker returns the values REopt actually
used, so these records line up with API records, and a later change to REopt's defaults shows up in the data.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..runner import JuliaWorker
from .schema import conform, group_id, hourly_stats
from .store import RecordStore


class FullWorker(JuliaWorker):
    """Adds the "full" command: resolve defaults, and optionally optimize, any REopt scenario."""

    def full(self, scenario: dict, optimize: bool = True, timeout: float = 900, time_limit: float = 300,
             mip_gap: float = 0.01) -> dict:
        req = {"cmd": "full", "scenario": scenario, "optimize": optimize, "time_limit": time_limit, "mip_gap": mip_gap}
        with self._lock:
            try:
                self.proc.stdin.write(json.dumps(req) + "\n")
                self.proc.stdin.flush()
            except OSError:
                return {"status": "worker_died"}
            resp = self._read(timeout)
        if resp is None:
            self.close()
            return {"status": "timeout"}
        return resp


def run_id(scenario: dict, reopt_version: str) -> str:
    """The same scenario on a new REopt version is a new run, because the defaults may differ."""
    text = json.dumps(scenario, sort_keys=True) + "|" + str(reopt_version)
    return "jl-" + hashlib.sha256(text.encode()).hexdigest()[:32]


def _mean(rows: list[dict], key: str) -> float:
    v = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else np.nan


def to_record(resp: dict, rid: str, reopt_version: str) -> dict:
    r, res = resp["resolved"], resp.get("results") or {}
    n, load = int(r["steps_per_hour"]), np.asarray(r["loads_kw"], float)
    fin, pvs, b = r["financial"], r["pvs"], r["battery"] or {}
    peaks = [load[a - 1:z].max() for a, z in r["month_steps"]]

    def space(pv: dict) -> float:
        ground = roof = 0.0
        if pv["location"] in ("ground", "both"):
            ground = 1e9 if r["land_acres"] is None else r["land_acres"] / pv["acres_per_kw"]
        if pv["location"] in ("roof", "both"):
            roof = 1e9 if r["roof_squarefeet"] is None else r["roof_squarefeet"] * pv["kw_per_square_foot"]
        return min(1e9, ground + roof)

    stats = hourly_stats(load, r["energy_rates"], n)
    pv_max = sum(p["max_kw"] for p in pvs)
    return {
        "run_id": rid, "source": "reopt_jl", "reopt_version": reopt_version, "status": "ok",
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "group_id": group_id(r["latitude"], r["longitude"]), "lat_deg": round(r["latitude"]), "lon_deg": round(r["longitude"]),
        "off_grid": r["off_grid"], "other_techs": r["other_techs"], "gen_allowed": r["gen_allowed"],
        "wind_allowed": r["wind_allowed"], **stats, "avg_monthly_peak_kw": float(np.mean(peaks)),
        "demand_cost_bau": r["demand_cost_bau"], "bill_bau": r["bill_bau"], "lcc_bau": r["lcc_bau"],
        "wholesale_rate": r["wholesale_rate"] or 0.0, "nem_limit_kw": r["nem_limit_kw"],
        "analysis_years": fin["analysis_years"], "elec_escalation": fin["elec_cost_escalation_rate_fraction"],
        "offtaker_discount": fin["offtaker_discount_rate_fraction"], "owner_discount": fin["owner_discount_rate_fraction"],
        "offtaker_tax": fin["offtaker_tax_rate_fraction"], "owner_tax": fin["owner_tax_rate_fraction"],
        "third_party": fin["third_party_ownership"], "voll": fin["value_of_lost_load_per_kwh"],
        "pv_allowed": bool(pvs) and pv_max > 0,
        "pv_min_kw": sum(p["min_kw"] for p in pvs) if pvs else np.nan, "pv_max_kw": pv_max if pvs else np.nan,
        "pv_existing_kw": sum(p["existing_kw"] for p in pvs) if pvs else np.nan,
        "pv_space_kw": max(space(p) for p in pvs) if pvs else np.nan,
        "pv_cost_per_kw": _mean(pvs, "installed_cost_per_kw"), "pv_om_per_kw": _mean(pvs, "om_cost_per_kw"),
        "pv_itc": _mean(pvs, "federal_itc_fraction"), "pv_macrs_years": _mean(pvs, "macrs_option_years"),
        "pv_macrs_bonus": _mean(pvs, "macrs_bonus_fraction"), "pv_state_ibi": _mean(pvs, "state_ibi_fraction"),
        "pv_utility_ibi": _mean(pvs, "utility_ibi_fraction"), "pv_pbi_per_kwh": _mean(pvs, "production_incentive_per_kwh"),
        "pv_can_net_meter": max((float(p["can_net_meter"]) for p in pvs), default=np.nan), "pv_cf": _mean(pvs, "cf"),
        "batt_allowed": bool(b) and b["max_kw"] > 0 and b["max_kwh"] > 0,
        "batt_min_kw": b.get("min_kw"), "batt_max_kw": b.get("max_kw"), "batt_min_kwh": b.get("min_kwh"),
        "batt_max_kwh": b.get("max_kwh"), "batt_cost_per_kw": b.get("installed_cost_per_kw"),
        "batt_cost_per_kwh": b.get("installed_cost_per_kwh"), "batt_cost_constant": b.get("installed_cost_constant"),
        "batt_replace_per_kwh": b.get("replace_cost_per_kwh"), "batt_om_frac": b.get("om_cost_fraction_of_installed_cost"),
        "batt_itc": b.get("total_itc_fraction"), "batt_macrs_years": b.get("macrs_option_years"),
        "batt_grid_charge": b.get("can_grid_charge"),
        "outage_hours": r["outage_steps"] / n,
        "critical_share": r["critical_kwh"] / stats["load_kwh"] if stats["load_kwh"] else np.nan,
        "re_min_frac": r["re_min_frac"] or 0.0, "co2_min_frac": r["co2_min_frac"] or 0.0,
        "climate_obj": r["climate_obj"], "health_obj": r["health_obj"],
        **{k: res.get(k, np.nan) for k in ("pv_kw", "batt_kw", "batt_kwh", "lcc", "capex")},
    }


def resolve(worker: FullWorker, scenario: dict) -> pd.DataFrame:
    """The record for a scenario without optimizing it: what the model needs to make a prediction."""
    resp = worker.full(scenario, optimize=False)
    if resp.get("status") != "ok":
        raise ValueError(f"REopt could not read this scenario: {resp.get('error') or resp.get('status')}")
    return conform(pd.DataFrame([to_record(resp, "query", worker.reopt_version)]))


def run_scenarios(store: RecordStore, scenarios: list[dict], worker: FullWorker, log=print) -> dict[str, int]:
    """Optimize scenarios with REopt.jl and store them. Ones already solved on this REopt version are skipped."""
    stats = {"solved": 0, "skipped": 0, "failed": 0}
    for i, sc in enumerate(scenarios, 1):
        rid = run_id(sc, worker.reopt_version)
        if store.has(rid):
            stats["skipped"] += 1
            continue
        resp = worker.full(sc)
        if resp.get("status") == "ok":
            store.upsert(pd.DataFrame([to_record(resp, rid, worker.reopt_version)]))
            store.save_scenario(rid, json.dumps(sc))
            stats["solved"] += 1
            log(f"{i}/{len(scenarios)} solved in {resp['solve_s']:.0f} s")
        else:
            stats["failed"] += 1
            log(f"{i}/{len(scenarios)} {resp.get('status')}: {str(resp.get('error'))[:300]}")
            if resp.get("status") in ("worker_died", "timeout"):
                raise RuntimeError("The Julia worker stopped. Run the same command again to continue.")
    return stats
