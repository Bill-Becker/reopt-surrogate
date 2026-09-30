"""End-to-end demo: sample -> REopt (ground truth) -> train GBM(+NN) -> active learning -> gate -> predict.

    python examples/demo.py                 # real REopt.jl runs (~40-50 solves, several minutes)
    python examples/demo.py --mock          # instant analytic stand-in, no Julia needed
    python examples/demo.py --workers 4 --initial 32 --rounds 1 --batch-size 8
"""
import argparse
import json
import logging
from pathlib import Path

from reopt_surrogate.active import run_loop
from reopt_surrogate.api import SurrogateService
from reopt_surrogate.pipeline import Registry, train_from_store
from reopt_surrogate.runner import check_env, make_solver
from reopt_surrogate.store import RunStore
from reopt_surrogate.train import parity_plot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--initial", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gate-n", type=int, default=4)
    ap.add_argument("--out", default="demo_out")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not a.mock:
        env = check_env()
        print(json.dumps(env, indent=2))
        if not env["ok"]:
            raise SystemExit("Julia/REopt not ready; see `reopt-surrogate check-env` or run with --mock")
    out = Path(a.out)
    backend = "mock" if a.mock else "subprocess"
    store = RunStore(out / "runs.sqlite")
    reg = Registry(out / "models")

    hist = run_loop(store, reg, lambda: make_solver(backend), rounds=a.rounds, batch_size=a.batch_size,
                    initial=a.initial, n_workers=a.workers, gate_n=a.gate_n, max_error=0.25, pool_size=1000,
                    plot_dir=out / "reports")
    print("\nrun counts:", store.counts())
    print(reg.history().to_string(index=False))
    store.export_parquet(out / "runs.parquet")

    try:  # baseline NN comparison on the same splits
        nn, info = train_from_store(store, kind="nn", n_members=3, epochs=200, plot_dir=out / "reports")
        print(f"NN sMAPE {info['summary_smape_pct']:.1f}% vs GBM {reg.meta()['summary_smape_pct']:.1f}%")
    except Exception as e:  # noqa: BLE001
        print("NN skipped:", e)

    svc = SurrogateService(out / "models", solver_factory=lambda: make_solver(backend), store=store)
    ex = {"building_type": "Hospital", "city": "Phoenix", "annual_kwh": 2.5e6, "energy_rate": 0.13,
          "demand_rate": 15.0}
    print("\nprediction:", json.dumps(svc.predict(ex), indent=2))
    svc.close()


if __name__ == "__main__":
    main()
