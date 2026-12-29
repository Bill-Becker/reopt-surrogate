"""Commands for the shared API + REopt.jl model:  reopt-surrogate data ...  (see README, "Two data sources")."""
from __future__ import annotations

import json
from pathlib import Path

DATA, MODELS = "data/records.sqlite", "models/unified"


def _store(a):
    from .store import RecordStore
    return RecordStore(a.records)


def _model(a, required=True):
    from ..pipeline import Registry
    r = Registry(a.registry)
    if not r.latest():
        if required:
            raise SystemExit("No model yet. Run: reopt-surrogate data train")
        return None
    return r.load()


def _worker():
    from .jl_source import FullWorker
    return FullWorker()


def _scenarios(paths) -> list[dict]:
    files = [f for p in paths for f in (sorted(Path(p).glob("*.json")) if Path(p).is_dir() else [Path(p)])]
    if not files:
        raise SystemExit("No .json scenario files found")
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def cmd_import_api(a):
    import os
    from .api_source import LOCAL_DSN, import_api
    print(import_api(_store(a), a.dsn or os.environ.get("REOPT_SURROGATE_DB") or LOCAL_DSN, a.since, a.csv))


def cmd_run_jl(a):
    from .jl_source import run_scenarios
    w = _worker()
    try:
        print(run_scenarios(_store(a), _scenarios(a.files), w))
    finally:
        w.close()


def cmd_fill(a):
    from .fill import fill
    w = _worker()
    try:
        print(fill(_store(a), w, a.n, _model(a, required=False), seed=a.seed))
    finally:
        w.close()


def cmd_coverage(a):
    from .fill import coverage
    print("Projects by energy rate (rows, $/kWh) and demand charge (columns, $/kW-month)\n")
    print(coverage(_store(a)).to_string())


def _table(info):
    import pandas as pd
    t = pd.DataFrame(info["scores"]).T
    pct = [c for c in t if c not in ("runs", "projects", "sites")]
    t[pct] = t[pct].map(lambda v: "" if v != v else f"{v:.0%}")
    return t.T.to_string()


def cmd_train(a):
    from .update import fit_and_compare
    info = fit_and_compare(_store(a), a.registry, a.recent_days, force=a.force, half_life_days=a.half_life_days,
                           jl_weight=a.jl_weight, seed=a.seed)
    print(f"{info['version']}: trained on {info['n_train']:,} runs, {info['n_projects']:,} projects {info['trained_on']}")
    print(_table(info))
    print(("Now in use" if info["promoted"] else "Kept the previous model") + f": {info['reason']}")


def cmd_estimate(a):
    from .jl_source import resolve
    m, w = _model(a), _worker()
    try:
        for sc in _scenarios(a.files):
            print(json.dumps(m.predict(resolve(w, sc)).iloc[0].to_dict(), indent=2, default=float))
    finally:
        w.close()


def cmd_status(a):
    from ..pipeline import Registry
    print(_store(a).summary().to_string(index=False))
    r = Registry(a.registry)
    for v in r.versions():
        m = r.meta(v)
        print(f"{v}{' (in use)' if v == r.latest() else ''}: {m['n_train']:,} runs to {m['trained_to']}; {m['reason']}")


def register(sub) -> None:
    p = sub.add_parser("data", help="train on REopt API database runs and REopt.jl runs together")
    p.add_argument("--records", default=DATA)
    p.add_argument("--registry", default=MODELS)
    s = p.add_subparsers(dest="data_cmd", required=True)
    c = s.add_parser("import-api", help="add new runs from a PostgreSQL copy of the API database")
    c.add_argument("--dsn", help="PostgreSQL connection; default is REOPT_SURROGATE_DB, then the local copy")
    c.add_argument("--since", help="YYYY-MM-DD; default continues from the newest API run stored")
    c.add_argument("--csv", help="read a CSV made with api_export.sql instead"); c.set_defaults(f=cmd_import_api)
    c = s.add_parser("run-jl", help="solve inputs.json files with REopt.jl and add them")
    c.add_argument("files", nargs="+", help="inputs.json files or folders"); c.set_defaults(f=cmd_run_jl)
    c = s.add_parser("coverage", help="show where there is little data"); c.set_defaults(f=cmd_coverage)
    c = s.add_parser("fill", help="solve REopt.jl runs where there is little data")
    c.add_argument("-n", type=int, default=20); c.add_argument("--seed", type=int, default=0); c.set_defaults(f=cmd_fill)
    c = s.add_parser("train", help="train, compare with the model in use, and switch if better")
    c.add_argument("--recent-days", type=int, default=45); c.add_argument("--half-life-days", type=float)
    c.add_argument("--jl-weight", type=float, default=1.0); c.add_argument("--seed", type=int, default=0)
    c.add_argument("--force", action="store_true", help="use the new model even if it is not better"); c.set_defaults(f=cmd_train)
    c = s.add_parser("estimate", help="predict for inputs.json files without optimizing")
    c.add_argument("files", nargs="+"); c.set_defaults(f=cmd_estimate)
    c = s.add_parser("status"); c.set_defaults(f=cmd_status)
