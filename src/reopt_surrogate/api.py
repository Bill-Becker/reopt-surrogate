"""Inference: Python API with uncertainty-aware fallback to REopt.jl, plus optional FastAPI app."""
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .gate import needs_fallback
from .pipeline import Registry
from .runner import make_solver
from .space import CITIES, OUTPUTS, default_space
from .store import RunStore

DEFAULTS: dict[str, Any] = {
    "energy_rate": 0.12, "demand_rate": 12.0, "tou_ratio": 1.0, "export_rate_frac": 0.5, "discount_rate": 0.08,
    "elec_escalation": 0.02, "tax_rate": 0.26, "itc_pv": 0.30, "itc_storage": 0.30, "pv_cost_per_kw": 1600.0,
    "batt_cost_per_kw": 600.0, "batt_cost_per_kwh": 400.0, "analysis_years": 25,
}


class SurrogateService:
    def __init__(self, registry_dir: str | Path = "models", version: str | None = None, allow_fallback: bool = True,
                 solver_factory=None, store: RunStore | None = None):
        self.registry = Registry(registry_dir)
        self.version = version or self.registry.latest()
        self.model = self.registry.load(self.version)
        self.meta = self.registry.meta(self.version)
        self.tau = float(self.meta.get("tau", float("inf")))
        self.allow_fallback = allow_fallback
        self.solver_factory = solver_factory or make_solver
        self.store = store
        self.space = default_space()
        self._solver = None

    def _complete(self, inputs: dict) -> dict:
        row = {**DEFAULTS, **inputs}
        if "city" in row and row["city"] in CITIES:
            row.setdefault("latitude", CITIES[row["city"]][0])
            row.setdefault("longitude", CITIES[row["city"]][1])
        return row

    def predict(self, inputs: dict | list[dict], fallback: bool | None = None) -> list[dict]:
        """Predict outputs for one or many input dicts.

        Each result: outputs, uncertainty_score, tau, interval (10/90%), source ('surrogate'|'reopt'),
        used_fallback, reasons, model_version. Falls back to a real REopt solve when the uncertainty score
        exceeds the calibrated threshold or an input is out of the training range.
        """
        single = isinstance(inputs, dict)
        rows = [self._complete(r) for r in ([inputs] if single else inputs)]
        use_fb = self.allow_fallback if fallback is None else fallback
        df = pd.DataFrame(rows)
        missing = [c for c in self.space.names if c not in df.columns]
        if missing:
            raise ValueError(f"missing required inputs: {missing}")
        in_range = self.space.validate(df).all(axis=1).to_numpy()
        res = self.model.predict(df, with_uncertainty=True)
        flag = needs_fallback(res["score"], self.tau, in_range)
        out = []
        for i, row in enumerate(rows):
            entry = {
                "outputs": {o: float(res["pred"].iloc[i][o]) for o in self.model.outputs},
                "uncertainty_score": float(res["score"][i]),
                "tau": self.tau,
                "source": "surrogate", "used_fallback": False, "reasons": [],
                "model_version": self.version,
            }
            if "lower" in res:
                entry["interval"] = {o: [float(res["lower"].iloc[i][o]), float(res["upper"].iloc[i][o])]
                                     for o in self.model.outputs}
            if not in_range[i]:
                entry["reasons"].append("input outside training range: " + "; ".join(self.space.check(row)))
            if res["score"][i] > self.tau:
                entry["reasons"].append(f"uncertainty {res['score'][i]:.3f} > threshold {self.tau:.3f}")
            if flag[i]:
                entry["flagged"] = True
                if use_fb:
                    entry = self._fallback(row, entry)
            out.append(entry)
        return out[0] if single else out

    def _fallback(self, row: dict, entry: dict) -> dict:
        if self._solver is None:
            self._solver = self.solver_factory()
        r = self._solver.solve(row)
        if r.get("status") == "ok":
            entry.update(outputs={o: r["outputs"].get(o) for o in OUTPUTS}, source="reopt", used_fallback=True,
                         solve_s=r.get("solve_s"))
            if self.store is not None:
                self.store.add(row, "ok", r["outputs"], r.get("solve_s"), batch="fallback", source="fallback")
        else:
            entry["reasons"].append(f"REopt fallback failed: status={r.get('status')}")
        return entry

    def close(self) -> None:
        if self._solver is not None:
            self._solver.close()


def predict(inputs: dict | list[dict], registry_dir: str | Path | None = None, **kw):
    """One-shot convenience wrapper."""
    svc = SurrogateService(registry_dir or os.environ.get("REOPT_SURROGATE_MODELS", "models"), **kw)
    try:
        return svc.predict(inputs)
    finally:
        svc.close()


def create_app(registry_dir: str | Path | None = None, allow_fallback: bool = False, store_path: str | None = None):
    """FastAPI app: POST /predict {inputs|batch}, GET /health, GET /model."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    svc = SurrogateService(registry_dir or os.environ.get("REOPT_SURROGATE_MODELS", "models"),
                           allow_fallback=allow_fallback, store=RunStore(store_path) if store_path else None)
    app = FastAPI(title="REopt commercial-building surrogate")

    class Req(BaseModel):
        inputs: dict[str, Any] | list[dict[str, Any]]
        fallback: bool | None = None

    @app.get("/health")
    def health():
        return {"status": "ok", "version": svc.version}

    @app.get("/model")
    def model():
        return {k: v for k, v in svc.meta.items() if not k.endswith("_metrics")} | {
            "test_metrics": svc.meta.get("test_metrics")}

    @app.post("/predict")
    def do_predict(req: Req):
        try:
            return svc.predict(req.inputs, fallback=req.fallback)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    return app
