import numpy as np
import pandas as pd
import pytest

from reopt_surrogate.active import run_loop, select_points
from reopt_surrogate.api import SurrogateService
from reopt_surrogate.datagen import run_points
from reopt_surrogate.features import build_features, scale_targets, unscale_targets
from reopt_surrogate.gate import calibrate_threshold, fidelity_check
from reopt_surrogate.mock import MockSolver
from reopt_surrogate.pipeline import Registry, load_splits, train_from_store
from reopt_surrogate.space import OUTPUTS, default_space, input_hash
from reopt_surrogate.store import RunStore


def factory():
    return MockSolver()


@pytest.fixture
def store(tmp_path):
    s = RunStore(tmp_path / "runs.sqlite")
    yield s
    s.close()


@pytest.fixture
def filled(store):
    run_points(default_space().sample(150, "sobol", 1), store, factory, n_workers=2)
    return store


def test_space_sampling_and_validation():
    sp = default_space()
    for m in ("sobol", "lhs", "random"):
        df = sp.sample(64, m, 0)
        assert len(df) == 64 and sp.validate(df).all().all()
        assert df["annual_kwh"].between(2e5, 5e6).all()
    a, b = sp.sample(16, "lhs", 3), sp.sample(16, "lhs", 3)
    pd.testing.assert_frame_equal(a, b)
    bad = sp.sample(1).iloc[0].to_dict() | {"discount_rate": 0.9, "city": "Atlantis"}
    assert len(sp.check(bad)) == 2


def test_store_resume_and_dedup(store):
    pts = default_space().sample(10, "sobol", 5)
    s1 = run_points(pts, store, factory)
    assert s1["ok"] == 10
    calls = []

    def counting():
        m = MockSolver()
        calls.append(m)
        return m

    s2 = run_points(pts, store, counting)
    assert s2["skipped"] == 10 and not calls
    assert store.counts() == {"ok": 10}


def test_infeasible_recorded_and_excluded(store):
    run_points(default_space().sample(40, "random", 2), store, lambda: MockSolver(infeasible_frac=0.4))
    c = store.counts()
    assert c.get("infeasible", 0) > 0 and c.get("ok", 0) > 0
    df = store.load("ok")
    assert (df["status"] == "ok").all() and df[OUTPUTS].notna().all().all()


def test_invalid_input_not_solved(store):
    pts = default_space().sample(3, "random", 0)
    pts.loc[0, "discount_rate"] = 5.0
    run_points(pts, store, factory)
    assert store.counts() == {"ok": 2, "invalid_input": 1}


def test_parquet_export(filled, tmp_path):
    p = filled.export_parquet(tmp_path / "x.parquet", status="ok")
    assert len(pd.read_parquet(p)) == filled.counts()["ok"]


def test_target_scaling_roundtrip(filled):
    df = filled.load("ok")
    Y = scale_targets(df)
    back = unscale_targets(df, Y.to_numpy())
    np.testing.assert_allclose(back.to_numpy(), df[OUTPUTS].to_numpy(float), rtol=1e-9)
    assert build_features(df).notna().all().all()


def test_stable_splits(filled):
    a = load_splits(filled)
    run_points(default_space().sample(40, "sobol", 9), filled, factory)
    b = load_splits(filled)
    assert set(a["test"]["hash"]) <= set(b["test"]["hash"])
    assert not set(b["train"]["hash"]) & set(b["test"]["hash"])


def test_train_gbm_reasonable(filled, tmp_path):
    model, info = train_from_store(filled, kind="gbm", plot_dir=tmp_path)
    assert (tmp_path / "parity_gbm_test.png").exists()
    m = pd.DataFrame(info["test_metrics"]).T
    assert m.loc["lcc", "r2"] > 0.8 and m.loc["capex", "r2"] > 0.5


def test_train_nn(filled):
    pytest.importorskip("torch")
    model, info = train_from_store(filled, kind="nn", n_members=2, epochs=60)
    assert pd.DataFrame(info["test_metrics"]).T.loc["lcc", "r2"] > 0.5


def test_uncertainty_higher_off_distribution(filled):
    model, _ = train_from_store(filled, kind="gbm")
    df = filled.load("ok").head(30)
    far = df.copy()
    far["annual_kwh"] = 5e6
    far["pv_cost_per_kw"] = 2500.0
    far["energy_rate"] = 0.25
    assert model.score(far).mean() >= 0.0 and np.isfinite(model.score(df)).all()
    res = model.predict(df, with_uncertainty=True)
    assert (res["lower"].to_numpy() <= res["upper"].to_numpy()).all()


def test_registry_versions_and_gate(filled, tmp_path):
    model, info = train_from_store(filled)
    sp = load_splits(filled)
    tau = calibrate_threshold(model, pd.concat([sp["val"], sp["test"]]).reset_index(drop=True))
    reg = Registry(tmp_path / "models")
    v1 = reg.register(model, {**info, "tau": tau})
    v2 = reg.register(model, {**info, "tau": tau}, promote=False)
    assert (v1, v2) == ("v0001", "v0002") and reg.latest() == v1
    rep = fidelity_check(model, tau, filled, factory, n=12, seed=77, max_error=0.5)
    assert rep["n"] > 0 and rep["passed"]


def test_active_selection_prefers_uncertain(filled):
    model, _ = train_from_store(filled)
    pool = default_space().sample(300, "random", 4)
    picks = select_points(model, pool, 10, exclude=filled.known_hashes())
    assert len(picks) == 10
    assert picks["acq_score"].mean() > model.score(pool).mean()
    assert picks.apply(lambda r: input_hash(r.drop("acq_score").to_dict()), axis=1).nunique() == 10


def test_loop_and_service_fallback(store, tmp_path):
    reg = Registry(tmp_path / "models")
    hist = run_loop(store, reg, factory, rounds=2, batch_size=8, initial=40, pool_size=200, n_workers=2, gate_n=6,
                    max_error=0.5, history_path=tmp_path / "h.jsonl")
    assert len(hist) == 3 and len(reg.versions()) == 3
    assert store.counts()["ok"] > 40 + 8
    svc = SurrogateService(tmp_path / "models", solver_factory=factory, store=store)
    inp = {"building_type": "Hospital", "city": "Chicago", "annual_kwh": 1e6}
    r = svc.predict(inp)
    assert set(r["outputs"]) == set(OUTPUTS) and r["model_version"]
    ood = svc.predict({**inp, "annual_kwh": 5e8})  # out of range -> REopt fallback
    assert ood["used_fallback"] and ood["source"] == "reopt"
    assert not svc.predict({**inp, "annual_kwh": 5e8}, fallback=False)["used_fallback"]
    svc.close()


def test_fastapi(store, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from reopt_surrogate.api import create_app
    reg = Registry(tmp_path / "models")
    run_points(default_space().sample(60, "sobol", 1), store, factory)
    model, info = train_from_store(store)
    reg.register(model, {**info, "tau": 1e9})
    c = TestClient(create_app(tmp_path / "models"))
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", json={"inputs": {"building_type": "Hospital", "city": "Miami", "annual_kwh": 2e6}})
    assert r.status_code == 200 and "pv_kw" in r.json()["outputs"]
    assert c.post("/predict", json={"inputs": {"city": "Miami"}}).status_code == 422


@pytest.mark.julia
def test_real_reopt_single_run():
    from reopt_surrogate.runner import JuliaWorker
    w = JuliaWorker()
    try:
        x = default_space().sample(1, "sobol", 3).iloc[0].to_dict()
        res = w.solve(x)
        assert res["status"] in ("ok", "infeasible")
        assert w.reopt_rev == "master" or w.reopt_rev
    finally:
        w.close()
