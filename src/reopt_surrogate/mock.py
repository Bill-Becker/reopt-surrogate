"""Deterministic analytic stand-in for REopt (tests / dry runs; NOT ground truth)."""
from __future__ import annotations

import math


class MockSolver:
    def __init__(self, infeasible_frac: float = 0.0):
        self.infeasible_frac = infeasible_frac
        self.calls = 0

    def solve(self, inputs: dict, timeout=None, **_) -> dict:
        self.calls += 1
        x = inputs
        avg = x["annual_kwh"] / 8760.0
        if self.infeasible_frac and (hash(round(x["annual_kwh"], 3)) % 1000) / 1000 < self.infeasible_frac:
            return {"status": "infeasible", "outputs": {}, "solve_s": 0.01}
        net_pv = x["pv_cost_per_kw"] * (1 - x["itc_pv"])
        value = x["energy_rate"] * (1 + x["elec_escalation"] * 10) * 1500 * x["analysis_years"] * 0.6
        pv = avg * max(0.0, min(3.0, 2.2 * (value / net_pv - 0.6))) * (1 + 0.004 * (40 - abs(x["latitude"] - 35)))
        arb = x["energy_rate"] * (x["tou_ratio"] - 1) * 300 + x["demand_rate"] * 12 * 0.3
        net_b = x["batt_cost_per_kwh"] * (1 - x["itc_storage"])
        sk = avg * max(0.0, math.tanh((arb / net_b - 0.15) * 4)) * 0.6
        skwh = sk * 3.0
        capex = pv * x["pv_cost_per_kw"] + sk * x["batt_cost_per_kw"] + skwh * x["batt_cost_per_kwh"]
        bau = x["annual_kwh"] * x["energy_rate"] + avg * 4 * x["demand_rate"] * 12
        sav = min(0.6 * bau, pv * 1500 * x["energy_rate"] * 0.8 + sk * x["demand_rate"] * 12 * 0.5 + skwh * arb * 0.02)
        y1 = bau - sav
        ann = (1 - (1 + x["discount_rate"]) ** -x["analysis_years"]) / x["discount_rate"]
        lcc = y1 * ann * (1 + x["elec_escalation"] * 5) * (1 - x["tax_rate"]) + capex * 0.85
        lcc_bau = bau * ann * (1 + x["elec_escalation"] * 5) * (1 - x["tax_rate"])
        return {"status": "ok", "solve_s": 0.01, "outputs": {
            "pv_kw": pv, "storage_kw": sk, "storage_kwh": skwh, "lcc": lcc, "npv": lcc_bau - lcc,
            "capex": capex, "year1_utility_cost": y1, "year1_savings": sav}}

    def close(self) -> None:
        pass
