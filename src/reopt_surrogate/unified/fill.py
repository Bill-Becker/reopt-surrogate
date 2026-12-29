"""Find parts of the scenario space with little data, and solve REopt.jl runs there."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..space import BUILDING_TYPES, CITIES
from .jl_source import FullWorker, run_scenarios, to_record
from .model import UnifiedSurrogate, project_key
from .schema import conform, features, usable
from .store import RecordStore

GRID = {"Energy rate ($/kWh)": ("rate_avg", [0, .06, .08, .10, .13, .17, .25, 2]),
        "Demand charge ($/kW-month)": ("demand_per_kw", [-1, .01, 5, 10, 15, 20, 30, 1e6])}


def coverage(store: RecordStore) -> pd.DataFrame:
    """Projects per combination of energy rate and demand charge."""
    df = store.load()
    df = df[usable(df)]
    f, cut = features(df), {}
    for name, (col, edges) in GRID.items():
        cut[name] = pd.cut(f[col], edges, labels=[f"{max(a, 0):g}-{b:g}" if b < 100 else f"{a:g}+" for a, b in zip(edges, edges[1:])])
    names = list(GRID)
    return project_key(df).groupby([cut[names[0]], cut[names[1]]], observed=False).nunique().unstack()


def candidates(n: int, seed: int = 0) -> list[dict]:
    """Random scenarios. Costs are left out about half the time, so REopt's current defaults are well represented."""
    r, out = np.random.default_rng(seed), []
    u = lambda a, b: float(r.uniform(a, b))  # noqa: E731
    for _ in range(n):
        city = str(r.choice(list(CITIES)))
        kwh = float(np.exp(u(np.log(5e4), np.log(3e7))))
        rate, tou = u(.04, .32), float(r.choice([1, 1, u(1.2, 3)]))
        sc: dict = {
            "Site": {"latitude": CITIES[city][0], "longitude": CITIES[city][1]},
            "ElectricLoad": {"doe_reference_name": str(r.choice(BUILDING_TYPES)), "city": city, "annual_kwh": kwh},
            "ElectricTariff": {"blended_annual_demand_rate": float(r.choice([0, u(0, 15), u(15, 40)]))},
            "PV": {}, "ElectricStorage": {}}
        t = sc["ElectricTariff"]
        if tou > 1:
            t["tou_energy_rates_per_kwh"] = [rate * tou if 12 <= h % 24 < 20 else rate for h in range(8760)]
        else:
            t["blended_annual_energy_rate"] = rate
        if r.random() < .3:
            t["wholesale_rate"] = u(0, rate)
            sc["PV"]["max_kw"] = u(.3, 3) * kwh / 1500  # without a limit, profitable export grows without bound
        elif r.random() < .3:
            sc["ElectricUtility"] = {"net_metering_limit_kw": float(r.choice([100, 1000, 5000]))}
        if r.random() < .5:
            sc["PV"].update(installed_cost_per_kw=u(900, 3000), federal_itc_fraction=float(r.choice([0, .3, .4])))
        if r.random() < .5:
            sc["ElectricStorage"].update(installed_cost_per_kw=u(200, 1200), installed_cost_per_kwh=u(150, 800),
                                         installed_cost_constant=float(r.choice([0, 0, u(0, 2.5e5)])),
                                         total_itc_fraction=float(r.choice([0, .3, .4])))
        if r.random() < .5:
            sc["Financial"] = {"offtaker_discount_rate_fraction": u(.03, .12), "elec_cost_escalation_rate_fraction": u(0, .05),
                               "offtaker_tax_rate_fraction": float(r.choice([0, .26])), "analysis_years": int(r.integers(10, 31))}
        if r.random() < .3:
            start, hours = int(r.integers(1, 8400)), int(r.choice([4, 8, 24, 48, 72]))
            sc.setdefault("ElectricUtility", {}).update(outage_start_time_step=start, outage_end_time_step=start + hours - 1)
            sc["ElectricLoad"]["critical_load_fraction"] = u(.2, 1)
        if r.random() < .15:
            sc["Site"]["renewable_electricity_min_fraction"] = u(.1, 1)
        out.append(sc)
    return out


def rank(have: pd.DataFrame, query: pd.DataFrame, model: UnifiedSurrogate | None) -> np.ndarray:
    """High where stored runs are far away and the model is unsure."""
    a, b = features(have), features(query)
    mu, sd = a.mean(), a.std().replace(0, np.nan)
    z = lambda f: ((f - mu) / sd).clip(-4, 4).fillna(0).to_numpy(float)  # noqa: E731
    A, B = z(a.sample(min(len(a), 20000), random_state=0)), z(b)
    near = np.array([np.sqrt(((A - row) ** 2).mean(1)).min() for row in B])
    pct = lambda v: pd.Series(v).rank(pct=True).to_numpy()  # noqa: E731
    return pct(near) + (pct(model.predict(query)["uncertainty"]) if model is not None else 0)


def fill(store: RecordStore, worker: FullWorker, n: int, model: UnifiedSurrogate | None = None, pool: int = 4,
         seed: int = 0, log=print) -> dict:
    """Try pool*n random scenarios, keep the n that add the most, and optimize those with REopt.jl."""
    have = store.load()
    have = have[usable(have)]
    scs, recs = [], []
    for sc in candidates(n * pool, seed):
        resp = worker.full(sc, optimize=False)
        if resp.get("status") == "ok":
            scs.append(sc)
            recs.append(to_record(resp, "candidate", worker.reopt_version))
    if not recs:
        raise RuntimeError("REopt.jl could not read any of the trial scenarios")
    order = np.arange(len(scs)) if have.empty else np.argsort(-rank(have, conform(pd.DataFrame(recs)), model))
    log(f"Checked {len(scs)} scenarios; solving the {min(n, len(scs))} that add the most")
    return run_scenarios(store, [scs[i] for i in order[:n]], worker, log)
