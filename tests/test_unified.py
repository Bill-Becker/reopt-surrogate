import json
import re

import numpy as np
import pandas as pd
import pytest

from reopt_surrogate.unified import schema
from reopt_surrogate.unified.api_source import SQL, query
from reopt_surrogate.unified.fill import candidates, coverage
from reopt_surrogate.unified.jl_source import run_id, to_record
from reopt_surrogate.unified.model import UnifiedSurrogate, split
from reopt_surrogate.unified.store import RecordStore
from reopt_surrogate.unified.update import fit_and_compare


def fake_runs(n=600, seed=0, batt_const=0.0, created="2026-05-01T00:00:00Z", source="api"):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({c: np.zeros(n) for c in schema.FIELDS})
    pk = np.exp(r.uniform(3, 8, n))
    d["run_id"] = [f"{source}-{seed}-{i}" for i in range(n)]
    d["group_id"] = [schema.group_id(i / 2, 1.0) for i in r.integers(0, 150, n)]
    d["source"], d["reopt_version"], d["status"], d["created"] = source, "1.0", "ok", created
    d["load_peak_kw"], d["avg_monthly_peak_kw"], d["load_kwh"] = pk, pk * .9, pk * 4000
    rate, dem = r.uniform(.03, .35, n), r.uniform(0, 40, n)
    d["rate_avg"] = d["rate_max"] = d["rate_min"] = d["rate_midday"] = d["rate_evening"] = rate
    d["demand_cost_bau"] = dem * 12 * pk * .9
    d["bill_bau"] = rate * d["load_kwh"] + d["demand_cost_bau"]
    d["lcc_bau"], d["analysis_years"] = d["bill_bau"] * 12, 25
    d["pv_allowed"] = d["batt_allowed"] = 1
    d["pv_max_kw"] = d["pv_space_kw"] = d["batt_max_kw"] = d["batt_max_kwh"] = 1e9
    d["pv_cost_per_kw"], d["pv_cf"], d["batt_cost_constant"] = 1800, .16, batt_const
    d["pv_kw"] = np.where(rate > .1, pk * rate * 5, 0)
    d["batt_kw"] = np.where(dem * pk > 3000 + batt_const / 10, pk * dem / 80, 0)
    d["batt_kwh"], d["lcc"] = d["batt_kw"] * 4, d["lcc_bau"] * (1 - rate)
    return d


def test_api_sql_supplies_every_field():
    names = set(re.findall(r"\bas (\w+)", SQL.read_text(encoding="utf-8")))
    bare = {"reopt_version", "load_kwh", "load_peak_kw", "midday_share", "evening_share", "summer_share", "rate_avg",
            "rate_max", "rate_min", "rate_midday", "rate_evening", "analysis_years", "lcc_bau", "lcc"}
    assert set(schema.FIELDS) - names - bare == set()
    with pytest.raises(ValueError):
        query("2026-01-01'; drop table x; --")


def test_reopt_jl_supplies_every_field():
    pv = {"min_kw": 0, "max_kw": 1e9, "existing_kw": 0, "installed_cost_per_kw": 1772, "om_cost_per_kw": 18,
          "federal_itc_fraction": .3, "macrs_option_years": 5, "macrs_bonus_fraction": 1, "state_ibi_fraction": 0,
          "utility_ibi_fraction": 0, "production_incentive_per_kwh": 0, "can_net_meter": True, "location": "both",
          "acres_per_kw": .006, "kw_per_square_foot": .01, "cf": .16}
    fin = dict.fromkeys(["analysis_years", "elec_cost_escalation_rate_fraction", "offtaker_discount_rate_fraction",
                         "owner_discount_rate_fraction", "offtaker_tax_rate_fraction", "owner_tax_rate_fraction",
                         "third_party_ownership", "value_of_lost_load_per_kwh"], 0)
    resp = {"resolved": {
        "latitude": 39.7, "longitude": -105.2, "land_acres": 6, "roof_squarefeet": 1000, "re_min_frac": None,
        "co2_min_frac": None, "off_grid": False, "steps_per_hour": 1, "climate_obj": False, "health_obj": False,
        "loads_kw": [1.0] * 8760, "critical_kwh": 4380, "month_steps": [[1, 744]], "wholesale_rate": None,
        "nem_limit_kw": 0, "outage_steps": 0, "financial": fin, "pvs": [pv], "battery": None, "gen_allowed": False,
        "wind_allowed": False, "other_techs": False, "energy_rates": [.1] * 8760, "demand_cost_bau": 0, "bill_bau": 876,
        "lcc_bau": 9000}}
    rec = to_record(resp, "x", "1.1.0")
    assert set(rec) == set(schema.FIELDS)
    assert rec["pv_space_kw"] == pytest.approx(1010) and rec["critical_share"] == pytest.approx(.5)
    assert not rec["batt_allowed"]


def test_missing_field_is_an_error():
    with pytest.raises(ValueError, match="pv_cf"):
        schema.conform(fake_runs(5).drop(columns="pv_cf"))


def test_features_never_use_results():
    a = fake_runs(50)
    b = a.assign(**{t: -1.0 for t in schema.TARGETS})
    pd.testing.assert_frame_equal(schema.features(a), schema.features(b))


def test_runaway_sizes_are_not_used():
    d = fake_runs(10)
    d.loc[0, "pv_kw"] = 1e9
    assert not schema.usable(d)[0]


def test_new_reopt_version_is_a_new_run():
    assert run_id({"PV": {}}, "1.0") != run_id({"PV": {}}, "1.1") and run_id({"PV": {}}, "1.0") == run_id({"PV": {}}, "1.0")


def test_reimport_replaces(tmp_path):
    s = RecordStore(tmp_path / "r.sqlite")
    d = fake_runs(20)
    assert s.upsert(d)["added"] == 20
    assert s.upsert(d) == {"read": 20, "added": 0, "updated": 20}


def test_sites_never_straddle_the_split():
    d = pd.concat([fake_runs(300), fake_runs(300, seed=1)], ignore_index=True)
    assert split(d).groupby(d["group_id"]).nunique().max() == 1


def test_update_switches_only_when_better(tmp_path):
    s = RecordStore(tmp_path / "r.sqlite")
    kw = dict(n_members=2, n_estimators=60)
    s.upsert(fake_runs(900))
    assert fit_and_compare(s, tmp_path / "m", **kw)["promoted"]
    # Defaults change: a fixed battery cost appears, from both sources.
    s.upsert(fake_runs(900, seed=2, batt_const=2e5, created="2026-10-20T00:00:00Z"))
    s.upsert(fake_runs(200, seed=3, batt_const=2e5, created="2026-10-21T00:00:00Z", source="reopt_jl"))
    up = fit_and_compare(s, tmp_path / "m", **kw)
    assert up["promoted"] and set(up["trained_on"]) == {"api", "reopt_jl"}
    # A much weaker model must not replace it.
    assert not fit_and_compare(s, tmp_path / "m", n_members=1, n_estimators=1)["promoted"]
    assert coverage(s).to_numpy().sum() > 0


def test_predictions_respect_limits():
    d = fake_runs(500)
    m = UnifiedSurrogate(n_members=2, n_estimators=40).fit(d)
    q = d.head(40).assign(pv_max_kw=10.0, batt_allowed=0)
    p = m.predict(q)
    assert p["pv_kw"].max() <= 10 and p["batt_kw"].max() == 0


def test_candidates_are_plain_json():
    assert len(json.loads(json.dumps(candidates(20)))) == 20


@pytest.mark.julia
def test_worker_returns_defaults():
    from reopt_surrogate.unified.jl_source import FullWorker, resolve
    w = FullWorker()
    try:
        sc = {"Site": {"latitude": 39.7, "longitude": -105.2},
              "ElectricLoad": {"doe_reference_name": "MediumOffice", "annual_kwh": 1e6, "city": "Boulder"},
              "ElectricTariff": {"blended_annual_energy_rate": .12, "blended_annual_demand_rate": 15}, "PV": {}, "ElectricStorage": {}}
        r = resolve(w, sc).iloc[0]
        assert r["batt_cost_per_kwh"] > 0 and r["pv_cost_per_kw"] > 0 and r["load_kwh"] == pytest.approx(1e6)
    finally:
        w.close()


@pytest.mark.julia
def test_worker_reports_errors_and_keeps_going(monkeypatch):
    from reopt_surrogate.unified.jl_source import FullWorker
    monkeypatch.setenv("NLR_DEVELOPER_API_KEY", "not-a-real-key")
    w = FullWorker()
    try:
        site = {"latitude": 39.7, "longitude": -105.2}
        tariff = {"blended_annual_energy_rate": .12}
        load = {"doe_reference_name": "MediumOffice", "annual_kwh": 1e6, "city": "Boulder"}
        for bad in ({"Site": site, "ElectricTariff": tariff},  # no load
                    {"Site": site, "ElectricLoad": load, "ElectricTariff": tariff, "PV": {}}):  # rejected API key
            r = w.full(bad, optimize=False)
            assert r["status"] == "error" and r["error"] and "not-a-real-key" not in r["error"]
        ok = {"Site": site, "ElectricLoad": load, "ElectricTariff": tariff, "ElectricStorage": {}}
        assert w.full(ok, optimize=False)["status"] == "ok"
    finally:
        w.close()
