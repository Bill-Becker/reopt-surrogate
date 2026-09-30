import time
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from reopt_surrogate.web import create_web_app


def wait(c, jid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.3)
    raise TimeoutError


def test_web_flow(tmp_path):
    c = TestClient(create_web_app(str(tmp_path / "r.sqlite"), str(tmp_path / "m"), backend="mock"))
    assert "REopt surrogate" in c.get("/").text
    assert c.post("/api/predict", json={"inputs": {"building_type": "Hospital", "city": "Miami", "annual_kwh": 1e6}}).status_code == 409
    assert wait(c, c.post("/api/generate", json={"n": 64, "workers": 2}).json()["job"])["status"] == "done"
    j = wait(c, c.post("/api/train", json={"kind": "gbm"}).json()["job"])
    assert j["status"] == "done", j
    assert c.get("/api/status").json()["latest"] == "v0001"
    inp = {"building_type": "Hospital", "city": "Miami", "annual_kwh": 1e6}
    assert "lcc" in c.post("/api/predict", json={"inputs": inp}).json()["outputs"]
    r = c.post("/api/compare", json={"inputs": inp}).json()
    res = wait(c, r["job"])["result"]
    assert res["status"] == "ok" and len(res["rows"]) == 8 and res["rows"][0]["reopt"] is not None
    assert len(c.get("/api/comparisons").json()) == 1
    p = c.get("/api/parity").json()
    assert p["n"] > 0 and "lcc" in p["points"]
    assert c.get("/api/runs").json()

def test_solver_pool_reuses_workers():
    from reopt_surrogate.runner import SolverPool
    p = SolverPool("mock")
    a = p.acquire(); s = a._solver; a.close()
    assert p.idle_count() == 1
    b = p.acquire()
    assert b._solver is s
    b.close(); p.shutdown()

def test_seeds_endpoint(tmp_path):
    from fastapi.testclient import TestClient
    from reopt_surrogate.web import create_web_app
    from reopt_surrogate.store import RunStore
    s = RunStore(tmp_path / "r.sqlite")
    s.add({"a": 1}, "ok", {}, 1.0, batch="sobol-7-123", source="sample")
    s.add({"a": 2}, "ok", {}, 1.0, batch="al-0", source="active")
    c = TestClient(create_web_app(str(tmp_path / "r.sqlite"), str(tmp_path / "m"), "mock"))
    r = c.get("/api/seeds").json()
    assert [x["seed"] for x in r] == [7] and r[0]["runs"] == 1
