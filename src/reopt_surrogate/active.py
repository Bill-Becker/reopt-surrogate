"""Active learning: pick the REopt runs where the surrogate is weakest, retrain, version, gate."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .datagen import run_points
from .features import build_features
from .gate import calibrate_threshold, fidelity_check
from .pipeline import Registry, load_splits, train_from_store
from .space import InputSpace, default_space, input_hash
from .store import RunStore
from .train import Surrogate

log = logging.getLogger(__name__)


def select_points(model: Surrogate, pool: pd.DataFrame, k: int, exclude: set[str] | None = None,
                  diversity: float = 1.0) -> pd.DataFrame:
    """Greedy uncertainty sampling with a diversity penalty.

    Score = ensemble uncertainty; after each pick, candidates close (in standardised feature space) to picked
    points are down-weighted by min(1, dist / median_dist)**diversity so batches don't cluster.
    """
    pool = pool.copy()
    pool["hash"] = [input_hash(r) for r in pool.to_dict("records")]
    if exclude:
        pool = pool[~pool["hash"].isin(exclude)]
    pool = pool.reset_index(drop=True)
    if len(pool) == 0 or k <= 0:
        return pool.iloc[:0].drop(columns="hash")
    k = min(k, len(pool))
    unc = model.score(pool.drop(columns="hash"))
    F = build_features(pool)[model.columns].to_numpy(float)
    F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    sub = F[: min(len(F), 200)]
    med = np.median(np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)) + 1e-9
    w = np.ones(len(pool))
    chosen: list[int] = []
    for _ in range(k):
        i = int(np.argmax(unc * w))
        chosen.append(i)
        d = np.linalg.norm(F - F[i], axis=1)
        w = np.minimum(w, np.minimum(1.0, d / med) ** diversity)
        w[i] = 0.0
    out = pool.iloc[chosen].drop(columns="hash").reset_index(drop=True)
    out["acq_score"] = unc[chosen]
    return out


def run_loop(
    store: RunStore,
    registry: Registry,
    solver_factory,
    rounds: int = 3,
    batch_size: int = 10,
    initial: int = 24,
    pool_size: int = 2000,
    kind: str = "gbm",
    n_workers: int = 2,
    gate_n: int = 0,
    max_error: float = 0.10,
    seed: int = 0,
    space: InputSpace | None = None,
    history_path: str | Path | None = None,
    plot_dir: str | Path | None = None,
    retire_worse: bool = True,
) -> list[dict]:
    """Continuous training loop. Each round: train -> evaluate -> calibrate gate -> register -> query REopt.

    A new version is only promoted (LATEST) if its held-out sMAPE is not >10% worse than the current one
    and (when gate_n > 0) it passes the fidelity gate against fresh REopt runs. The model is retrained on the
    full, grown dataset each round (hash-stable splits keep test data fixed).
    """
    space = space or default_space()
    history_path = Path(history_path) if history_path else Path(registry.root) / "history.jsonl"
    hist: list[dict] = []
    n_ok = store.counts().get("ok", 0)
    if n_ok < initial:
        run_points(space.sample(initial - n_ok + 4, "sobol", seed), store, solver_factory, n_workers,
                   batch=f"init-{seed}", space=space)
    for r in range(rounds + 1):
        model, info = train_from_store(store, kind=kind, seed=seed + r, plot_dir=plot_dir)
        sp = load_splits(store)
        calib = pd.concat([sp["val"], sp["test"]]) if len(sp["val"]) + len(sp["test"]) >= 5 else sp["train"]
        tau = calibrate_threshold(model, calib.reset_index(drop=True), max_error=max_error)
        info.update(tau=tau, round=r, counts=store.counts())
        prev = registry.latest()
        promote = True
        if prev and retire_worse:
            old = registry.meta(prev).get("summary_smape_pct")
            new = info["summary_smape_pct"]
            promote = not (old is not None and np.isfinite(old) and np.isfinite(new) and new > 1.1 * old)
        if gate_n > 0:
            g = fidelity_check(model, tau, store, solver_factory, gate_n, seed=50_000 + 97 * r + seed,
                               n_workers=n_workers, max_error=max_error, space=space)
            info["gate"] = {k: v for k, v in g.items() if k != "metrics"}
            if prev:
                promote = promote and g.get("passed", False)
        v = registry.register(model, info, promote=promote)
        rec = {"round": r, "version": v, "promoted": promote, "n_ok": info["counts"].get("ok", 0),
               "n_train": info["n_train"], "smape_pct": info["summary_smape_pct"], "tau": tau,
               "gate": info.get("gate"), "time": time.time()}
        hist.append(rec)
        with open(history_path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        log.info("round %d: %s", r, rec)
        if r == rounds:
            break
        pool = space.sample(pool_size, "random", seed=1000 + seed + r)
        picks = select_points(model, pool, batch_size, exclude=store.known_hashes())
        run_points(picks.drop(columns=["acq_score"]), store, solver_factory, n_workers,
                   batch=f"al-{r}", source="active", space=space)
    return hist
