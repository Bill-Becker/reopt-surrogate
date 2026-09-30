"""Web UI + JSON API: train, run data generation / active learning, predict, and compare with real REopt runs."""
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .api import DEFAULTS, SurrogateService
from .pipeline import Registry, load_splits, train_from_store
from .runner import SolverPool, check_env
from .space import CITIES, BUILDING_TYPES, OUTPUTS, default_space
from .store import RunStore

STATIC = Path(__file__).parent / "static"


class Jobs:
    """Background jobs (one at a time per kind of heavy work so the machine isn't oversubscribed)."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.heavy = threading.Lock()

    def submit(self, name: str, fn, heavy: bool = True) -> str:
        jid = uuid.uuid4().hex[:8]
        job = {"id": jid, "name": name, "status": "queued", "log": [], "result": None, "error": None,
               "created": time.time(), "finished": None}
        with self.lock:
            self.jobs[jid] = job

        def log(msg):
            job["log"].append(f"{time.strftime('%H:%M:%S')} {msg}")
            del job["log"][:-200]

        def run():
            ctx = self.heavy if heavy else threading.Lock()
            with ctx:
                job["status"] = "running"
                try:
                    job["result"] = fn(log)
                    job["status"] = "done"
                except Exception as e:  # noqa: BLE001
                    job["status"] = "failed"
                    job["error"] = f"{e!r}"
                    log(traceback.format_exc(limit=4))
                job["finished"] = time.time()

        threading.Thread(target=run, daemon=True).start()
        return jid

    def list(self):
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: -j["created"])


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def create_web_app(data: str = "data/runs.sqlite", models: str = "models", backend: str = "subprocess",
                   warm: int = 1):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from pydantic import BaseModel

    store = RunStore(data)
    registry = Registry(models)
    jobs = Jobs()
    space = default_space()
    cache: dict[str, Any] = {}
    app = FastAPI(title="REopt surrogate UI")

    pools: dict[str, SolverPool] = {}

    def pool_for(be: Optional[str] = None) -> SolverPool:
        be = be or backend
        if be not in pools:
            pools[be] = SolverPool(be)
        return pools[be]

    def solver_factory(be: Optional[str] = None):
        return pool_for(be).acquire

    if backend == "subprocess" and warm > 0:
        pool_for().warm(warm)

    @app.on_event("shutdown")
    def _shutdown_pools():
        for p in pools.values():
            p.shutdown()

    @app.get("/api/seeds")
    def seeds():
        """Sobol seeds already used (from batch labels), with run counts."""
        import re
        out: dict[int, dict] = {}
        with store._lock:
            rows = store.conn.execute(
                "select batch, count(*), max(created_at) from runs group by batch").fetchall()
        for batch, n, last in rows:
            m = re.match(r"^(?:sobol|init)-(\d+)(?:-|$)", batch or "")
            if m:
                d = out.setdefault(int(m.group(1)), {"seed": int(m.group(1)), "runs": 0, "last": last})
                d["runs"] += n
                d["last"] = max(d["last"] or "", last or "")
        return sorted(out.values(), key=lambda d: d["seed"])

    @app.get("/api/pool")
    def pool_status():
        return {be: {"idle_workers": p.idle_count()} for be, p in pools.items()}

    def service(version: Optional[str] = None) -> SurrogateService:
        v = version or registry.latest()
        if v is None:
            raise HTTPException(409, "No trained model yet. Generate data and train first.")
        key = f"svc:{v}"
        if key not in cache:
            cache[key] = SurrogateService(models, version=v, allow_fallback=False)
        return cache[key]

    class Train(BaseModel):
        kind: str = "gbm"
        seed: int = 0
        max_error: float = 0.10

    class Generate(BaseModel):
        n: int = 16
        seed: int = 0
        workers: int = 2
        backend: Optional[str] = None

    class Loop(BaseModel):
        rounds: int = 2
        batch_size: int = 8
        initial: int = 24
        workers: int = 2
        gate_n: int = 0
        kind: str = "gbm"
        max_error: float = 0.25
        backend: Optional[str] = None

    class Predict(BaseModel):
        inputs: dict[str, Any]
        version: Optional[str] = None

    class Compare(BaseModel):
        inputs: dict[str, Any]
        version: Optional[str] = None
        backend: Optional[str] = None

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config():
        return {"building_types": BUILDING_TYPES, "cities": list(CITIES), "defaults": DEFAULTS,
                "numeric": [{"name": p.name, "low": p.low, "high": p.high, "log": p.log, "integer": p.integer}
                            for p in space.numeric],
                "outputs": OUTPUTS, "backend": backend}

    @app.get("/api/status")
    def status():
        reg = registry.history()
        return _clean({"runs": store.counts(), "latest": registry.latest(),
                       "versions": reg.to_dict("records") if len(reg) else []})

    @app.get("/api/env")
    def env():
        return check_env(start_worker=False)

    @app.get("/api/model/{version}")
    def model_meta(version: str):
        try:
            return _clean(registry.meta(version))
        except FileNotFoundError:
            raise HTTPException(404, "unknown version")

    @app.post("/api/promote/{version}")
    def promote(version: str):
        if version not in registry.versions():
            raise HTTPException(404, "unknown version")
        (registry.root / "LATEST").write_text(version)
        return {"latest": version}

    @app.get("/api/runs")
    def runs(limit: int = 200, status: str = "ok"):
        df = store.load(status=None if status == "all" else status)
        df = df.tail(limit).iloc[::-1]
        return _clean(df.to_dict("records"))

    @app.get("/api/parity")
    def parity(version: Optional[str] = None, split: str = "test"):
        svc = service(version)
        df = load_splits(store)[split]
        if len(df) == 0:
            return {"n": 0, "points": {}}
        pred = svc.model.predict(df)
        pts = {o: {"true": df[o].tolist(), "pred": pred[o].tolist()} for o in svc.model.outputs}
        return _clean({"n": len(df), "version": svc.version, "points": pts})

    @app.post("/api/train")
    def train(req: Train):
        def fn(log):
            from .gate import calibrate_threshold
            log(f"training {req.kind} on {store.counts().get('ok', 0)} runs")
            model, info = train_from_store(store, kind=req.kind, seed=req.seed)
            sp = load_splits(store)
            calib = pd.concat([sp["val"], sp["test"]]).reset_index(drop=True)
            info["tau"] = calibrate_threshold(model, calib if len(calib) >= 5 else sp["train"], req.max_error)
            v = registry.register(model, info)
            log(f"registered {v} sMAPE={info['summary_smape_pct']:.1f}% tau={info['tau']:.3f}")
            return {"version": v, "smape_pct": info["summary_smape_pct"]}
        return {"job": jobs.submit(f"train {req.kind}", fn)}

    @app.post("/api/generate")
    def generate(req: Generate):
        def fn(log):
            from .datagen import generate as gen
            log(f"generating {req.n} REopt runs ({req.backend or backend})")
            r = gen(store, req.n, seed=req.seed, n_workers=req.workers, solver_factory=solver_factory(req.backend),
                    progress=lambda d, t, s: log(f"run {d}/{t}: {s}"))
            return r
        return {"job": jobs.submit(f"generate {req.n}", fn)}

    @app.post("/api/loop")
    def loop(req: Loop):
        def fn(log):
            from .active import run_loop
            log("starting active-learning loop")
            hist = run_loop(store, registry, solver_factory(req.backend), rounds=req.rounds,
                            batch_size=req.batch_size, initial=req.initial, kind=req.kind, n_workers=req.workers,
                            gate_n=req.gate_n, max_error=req.max_error)
            for h in hist:
                log(f"round {h['round']}: {h['version']} n_ok={h['n_ok']} sMAPE={h['smape_pct']:.1f}% "
                    f"promoted={h['promoted']}")
            return hist
        return {"job": jobs.submit("active-learning loop", fn)}

    @app.post("/api/predict")
    def predict(req: Predict):
        try:
            return _clean(service(req.version).predict(req.inputs, fallback=False))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/compare")
    def compare(req: Compare):
        """Surrogate prediction immediately; the real REopt solve runs as a background job."""
        svc = service(req.version)
        try:
            pred = svc.predict(req.inputs, fallback=False)
        except ValueError as e:
            raise HTTPException(422, str(e))
        row = svc._complete(req.inputs)

        def fn(log):
            log("solving with REopt")
            pool = pool_for(req.backend)
            log("using a warm Julia worker" if pool.idle_count() else
                "starting a Julia worker (one-time startup, 20-50 s; later solves reuse it)")
            solver = pool.acquire()
            try:
                res = solver.solve(row)
            finally:
                solver.close()
            log(f"REopt status: {res.get('status')} in {res.get('solve_s', 0):.1f}s")
            if res.get("status") != "ok":
                return {"prediction": pred, "reopt": None, "status": res.get("status"), "error": res.get("error")}
            store.add(row, "ok", res["outputs"], res.get("solve_s"), batch="ui-compare", source="compare")
            rows = []
            for o in OUTPUTS:
                t, p = res["outputs"].get(o), pred["outputs"][o]
                lo, hi = pred.get("interval", {}).get(o, [None, None])
                rows.append({"output": o, "reopt": t, "surrogate": p, "abs_err": None if t is None else p - t,
                             "pct_err": None if not t else (p - t) / abs(t) * 100, "lower": lo, "upper": hi,
                             "in_interval": None if lo is None or t is None else bool(lo <= t <= hi)})
            return {"prediction": pred, "reopt": res["outputs"], "solve_s": res.get("solve_s"), "rows": rows,
                    "status": "ok"}
        return {"job": jobs.submit("compare vs REopt", fn), "prediction": _clean(pred)}

    @app.get("/api/comparisons")
    def comparisons():
        df = store.load(status="ok", source="compare")
        out = []
        for r in df.to_dict("records"):
            try:
                pred = service().predict({k: r[k] for k in space.names + ["latitude", "longitude"]},
                                         fallback=False)
            except Exception:  # noqa: BLE001
                continue
            out.append({"hash": r["hash"], "building_type": r["building_type"], "city": r["city"],
                        "annual_kwh": r["annual_kwh"], "reopt": {o: r[o] for o in OUTPUTS},
                        "surrogate": pred["outputs"]})
        return _clean(out)

    @app.get("/api/jobs")
    def list_jobs():
        return _clean(jobs.list())

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str):
        j = jobs.jobs.get(jid)
        if j is None:
            raise HTTPException(404, "unknown job")
        return _clean(j)

    return app
