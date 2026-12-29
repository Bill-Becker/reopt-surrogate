"""Command line interface: reopt-surrogate <command>."""
from __future__ import annotations

import argparse
import json
import logging
import sys

DATA = "data/runs.sqlite"
MODELS = "models"


def _store(a):
    from .store import RunStore
    return RunStore(a.data)


def cmd_check_env(a):
    from .runner import SETUP_HELP, check_env
    info = check_env(start_worker=not a.quick)
    print(json.dumps(info, indent=2))
    if not info["nlr_api_key"]:
        print("NOTE: no NLR_DEVELOPER_API_KEY, so PV uses a synthetic solar profile. Add the key to .env (see .env.example).")
    if not info["ok"] and not a.quick:
        print("\n" + SETUP_HELP)
    elif info.get("reopt_master") is False:
        print("WARNING: REopt is not tracking the master branch.")
    return 0 if (info["ok"] or a.quick) else 1


def cmd_sample(a):
    from .space import default_space
    df = default_space().sample(a.n, a.method, a.seed)
    df.to_parquet(a.out, index=False) if a.out.endswith(".parquet") else df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} points to {a.out}")


def cmd_generate(a):
    from .datagen import generate
    st = _store(a)
    print(generate(st, a.n, seed=a.seed, method=a.method, n_workers=a.workers))
    print("store:", st.counts())


def cmd_train(a):
    from .gate import calibrate_threshold
    from .pipeline import Registry, load_splits, train_from_store
    st = _store(a)
    model, info = train_from_store(st, kind=a.kind, seed=a.seed, plot_dir=a.plots)
    sp = load_splits(st)
    import pandas as pd
    calib = pd.concat([sp["val"], sp["test"]]).reset_index(drop=True)
    info["tau"] = calibrate_threshold(model, calib if len(calib) >= 5 else sp["train"], a.max_error)
    v = Registry(a.models).register(model, info)
    print(f"registered {v}: n_train={info['n_train']} smape={info['summary_smape_pct']:.2f}% tau={info['tau']:.3f}")


def cmd_loop(a):
    from .active import run_loop
    from .pipeline import Registry
    from .runner import make_solver
    hist = run_loop(_store(a), Registry(a.models), lambda: make_solver(a.backend), rounds=a.rounds,
                    batch_size=a.batch_size, initial=a.initial, kind=a.kind, n_workers=a.workers, gate_n=a.gate_n,
                    max_error=a.max_error, plot_dir=a.plots)
    for h in hist:
        print(h)


def cmd_gate(a):
    from .gate import fidelity_check
    from .pipeline import Registry
    from .runner import make_solver
    reg = Registry(a.models)
    v = a.version or reg.latest()
    rep = fidelity_check(reg.load(v), reg.meta(v).get("tau", float("inf")), _store(a),
                         lambda: make_solver(a.backend), n=a.n, seed=a.seed, n_workers=a.workers,
                         max_error=a.max_error)
    reg.update_meta(v, gate={k: x for k, x in rep.items() if k != "metrics"})
    print(json.dumps({k: x for k, x in rep.items() if k != "metrics"}, indent=2))
    return 0 if rep["passed"] else 2


def cmd_predict(a):
    from .api import SurrogateService
    inputs = json.loads(open(a.file).read() if a.file else a.json)
    svc = SurrogateService(a.models, allow_fallback=not a.no_fallback)
    try:
        print(json.dumps(svc.predict(inputs), indent=2))
    finally:
        svc.close()


def cmd_serve(a):
    import uvicorn
    from .api import create_app
    uvicorn.run(create_app(a.models, allow_fallback=a.fallback, store_path=a.data if a.fallback else None),
                host=a.host, port=a.port)


def cmd_ui(a):
    import uvicorn
    from .web import create_web_app
    print(f"UI on http://{a.host}:{a.port}")
    uvicorn.run(create_web_app(a.data, a.models, a.backend, warm=a.warm), host=a.host, port=a.port)


def cmd_status(a):
    from .pipeline import Registry
    print("runs:", _store(a).counts())
    reg = Registry(a.models)
    print(reg.history().to_string(index=False) if reg.versions() else "no models registered")


def main(argv=None):
    from .env import load_env
    load_env()
    p = argparse.ArgumentParser(prog="reopt-surrogate", description=__doc__)
    p.add_argument("--data", default=DATA, help="SQLite run store")
    p.add_argument("--models", default=MODELS, help="model registry dir")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("check-env", help="check Julia + REopt#master"); s.add_argument("--quick", action="store_true")
    s.set_defaults(f=cmd_check_env)
    s = sub.add_parser("sample"); s.add_argument("-n", type=int, default=32); s.add_argument("--method", default="sobol")
    s.add_argument("--seed", type=int, default=0); s.add_argument("--out", default="data/points.parquet")
    s.set_defaults(f=cmd_sample)
    s = sub.add_parser("generate", help="sample + solve with REopt (resumable)")
    s.add_argument("-n", type=int, default=32); s.add_argument("--method", default="sobol")
    s.add_argument("--seed", type=int, default=0); s.add_argument("--workers", type=int, default=2)
    s.set_defaults(f=cmd_generate)
    s = sub.add_parser("train"); s.add_argument("--kind", default="gbm", choices=["gbm", "nn"])
    s.add_argument("--seed", type=int, default=0); s.add_argument("--plots", default="reports")
    s.add_argument("--max-error", type=float, default=0.10); s.set_defaults(f=cmd_train)
    s = sub.add_parser("loop", help="active-learning loop")
    s.add_argument("--rounds", type=int, default=3); s.add_argument("--batch-size", type=int, default=10)
    s.add_argument("--initial", type=int, default=24); s.add_argument("--kind", default="gbm", choices=["gbm", "nn"])
    s.add_argument("--workers", type=int, default=2); s.add_argument("--gate-n", type=int, default=0)
    s.add_argument("--max-error", type=float, default=0.10); s.add_argument("--plots", default="reports")
    s.add_argument("--backend", default="subprocess"); s.set_defaults(f=cmd_loop)
    s = sub.add_parser("gate", help="fidelity gate vs fresh REopt runs"); s.add_argument("-n", type=int, default=10)
    s.add_argument("--version"); s.add_argument("--seed", type=int, default=10000)
    s.add_argument("--workers", type=int, default=2); s.add_argument("--max-error", type=float, default=0.10)
    s.add_argument("--backend", default="subprocess"); s.set_defaults(f=cmd_gate)
    s = sub.add_parser("predict"); s.add_argument("--json"); s.add_argument("--file")
    s.add_argument("--no-fallback", action="store_true"); s.set_defaults(f=cmd_predict)
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    s.add_argument("--fallback", action="store_true", help="enable REopt fallback (needs Julia)"); s.set_defaults(f=cmd_serve)
    s = sub.add_parser("ui", help="web UI: train, predict, compare with REopt"); s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000); s.add_argument("--backend", default="subprocess", help="subprocess|mock|juliacall")
    s.add_argument("--warm", type=int, default=1, help="Julia workers to pre-start at launch (kept alive between jobs)")
    s.set_defaults(f=cmd_ui)
    s = sub.add_parser("status"); s.set_defaults(f=cmd_status)
    from .unified.cli import register
    register(sub)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")
    if a.cmd == "predict" and not (a.json or a.file):
        p.error("predict needs --json or --file")
    return a.f(a) or 0


if __name__ == "__main__":
    sys.exit(main())
