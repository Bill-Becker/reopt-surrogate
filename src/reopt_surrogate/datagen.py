"""Parallel, resumable REopt data generation."""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import pandas as pd

from .runner import Solver, make_solver
from .space import OUTPUTS, InputSpace, default_space, input_hash
from .store import RunStore

log = logging.getLogger(__name__)
REQUIRED_OUTPUTS = ("pv_kw", "storage_kw", "storage_kwh", "lcc", "npv", "capex")
RETRY_STATUSES = ("timeout", "worker_died")


def run_points(
    points: pd.DataFrame,
    store: RunStore,
    solver_factory: Callable[[], Solver] | None = None,
    n_workers: int = 2,
    batch: str = "batch",
    source: str = "sample",
    timeout: float = 900,
    space: InputSpace | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, int]:
    """Solve every not-yet-stored point with REopt, recording ok/infeasible/error/timeout rows.

    Resumable: points whose input hash is already stored are skipped (timeouts/worker deaths are retried).
    Infeasible / failed runs are stored with their status but never used for training.
    """
    space = space or default_space()
    solver_factory = solver_factory or make_solver
    known = store.known_hashes(retry_statuses=RETRY_STATUSES)
    todo = []
    for rec in points.to_dict("records"):
        if input_hash(rec) in known:
            continue
        problems = space.check(rec)
        if problems:
            store.add(rec, "invalid_input", batch=batch, source=source, error="; ".join(problems))
            continue
        todo.append(rec)
    stats = {"requested": len(points), "skipped": len(points) - len(todo), "ok": 0, "failed": 0}
    if not todo:
        return stats

    local = threading.local()
    workers: list[Solver] = []
    wlock = threading.Lock()

    def get_solver() -> Solver:
        if getattr(local, "solver", None) is None:
            s = solver_factory()
            local.solver = s
            with wlock:
                workers.append(s)
        return local.solver

    def work(rec: dict) -> tuple[dict, dict]:
        res: dict = {}
        for _ in range(2):
            try:
                res = get_solver().solve(rec, timeout=timeout)
            except Exception as e:  # noqa: BLE001
                res = {"status": "error", "outputs": {}, "solve_s": 0.0, "error": repr(e)}
            if res.get("status") in ("timeout", "worker_died"):
                local.solver = None  # respawn worker and retry once
                continue
            break
        return rec, res

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as ex:
        futs = [ex.submit(work, r) for r in todo]
        for f in as_completed(futs):
            rec, res = f.result()
            status = res.get("status", "error")
            outs = res.get("outputs") or {}
            if status == "ok" and any(outs.get(k) is None for k in REQUIRED_OUTPUTS):
                status = "bad_output"
            store.add(rec, status, {k: outs.get(k) for k in OUTPUTS} if status == "ok" else outs,
                      res.get("solve_s"), batch=batch, source=source, error=res.get("error"))
            stats["ok" if status == "ok" else "failed"] += 1
            done += 1
            if progress:
                progress(done, len(todo), status)
            else:
                log.info("run %d/%d: %s (%.1fs)", done, len(todo), status, res.get("solve_s") or 0.0)
    for s in workers:
        try:
            s.close()
        except Exception:  # noqa: BLE001
            pass
    return stats


def generate(store: RunStore, n: int, seed: int = 0, method: str = "sobol", n_workers: int = 2,
             batch: str | None = None, solver_factory=None, space: InputSpace | None = None, **kw) -> dict[str, int]:
    space = space or default_space()
    pts = space.sample(n, method=method, seed=seed)
    return run_points(pts, store, solver_factory, n_workers, batch or f"{method}-{seed}-{int(time.time())}",
                      space=space, **kw)
