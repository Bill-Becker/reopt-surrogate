"""Fidelity gate: calibrate an uncertainty threshold, verify against fresh REopt runs, decide fallbacks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datagen import run_points
from .space import InputSpace, default_space
from .store import RunStore
from .train import Surrogate, metrics


def normalized_error(model: Surrogate, df: pd.DataFrame) -> np.ndarray:
    """Per-row mean |error| / training-target std over outputs (comparable to the uncertainty score)."""
    from .features import target_scale
    pred = model.predict(df)
    err = ((pred[model.outputs] - df[model.outputs]).to_numpy() / np.column_stack([target_scale(df, o) for o in model.outputs]))
    return (np.abs(err) / model.y_std).mean(axis=1)


def calibrate_threshold(model: Surrogate, df: pd.DataFrame, max_error: float = 0.10, min_frac: float = 0.2) -> float:
    """Largest uncertainty score tau such that rows with score <= tau have mean normalized error <= max_error.

    Falls back to the `min_frac` quantile of scores if even the most confident rows exceed max_error.
    """
    if len(df) < 5:
        return float("inf")
    s = model.score(df)
    e = normalized_error(model, df)
    order = np.argsort(s)
    cum = np.cumsum(e[order]) / np.arange(1, len(e) + 1)
    ok = np.where(cum <= max_error)[0]
    if len(ok) == 0:
        return float(np.quantile(s, min_frac))
    return float(s[order][ok[-1]])


def needs_fallback(score: np.ndarray | float, tau: float, in_range: np.ndarray | bool = True):
    return (np.asarray(score) > tau) | ~np.asarray(in_range)


def fidelity_check(model: Surrogate, tau: float, store: RunStore, solver_factory, n: int = 10, seed: int = 10_000,
                   n_workers: int = 2, max_error: float = 0.10, space: InputSpace | None = None,
                   batch: str = "gate") -> dict:
    """Run n fresh REopt solves at new random points and compare with surrogate predictions.

    Passes when mean normalized error <= max_error AND, among points the surrogate would serve (score <= tau),
    mean normalized error <= max_error. Fresh runs are stored (source='gate') and become training data later.
    """
    space = space or default_space()
    pts = space.sample(n, method="random", seed=seed)
    run_points(pts, store, solver_factory, n_workers=n_workers, batch=batch, source="gate", space=space)
    df = store.load(status="ok", source="gate")
    df = df[df["hash"].isin(_hashes(pts))].reset_index(drop=True)
    if len(df) == 0:
        return {"passed": False, "n": 0, "reason": "no successful fresh REopt runs"}
    e = normalized_error(model, df)
    s = model.score(df)
    served = s <= tau
    m = metrics(df[model.outputs], model.predict(df))
    rep = {
        "n": int(len(df)),
        "mean_norm_error": float(e.mean()),
        "served_frac": float(served.mean()),
        "served_mean_norm_error": float(e[served].mean()) if served.any() else None,
        "fallback_frac": float(1 - served.mean()),
        "metrics": m.to_dict("index"),
    }
    rep["passed"] = bool(rep["mean_norm_error"] <= max_error or
                         (rep["served_mean_norm_error"] is not None and rep["served_mean_norm_error"] <= max_error))
    return rep


def _hashes(pts: pd.DataFrame) -> set[str]:
    from .space import input_hash
    return {input_hash(r) for r in pts.to_dict("records")}
