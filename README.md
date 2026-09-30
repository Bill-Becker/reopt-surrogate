# reopt-surrogate

A continuously-trained surrogate of [REopt.jl](https://github.com/NatLabRockies/REopt.jl) for **commercial buildings**
(CRB reference load profiles by building type + city). It predicts REopt sizing and economics
(`pv_kw, storage_kw, storage_kwh, lcc, npv, capex, year1_utility_cost, year1_savings`) in milliseconds, and
falls back to a real REopt solve when it is not confident.

```
space (LHS/Sobol) ─► datagen (parallel Julia workers, HiGHS) ─► SQLite/Parquet
        ▲                                                            │
        │  active learning picks high-uncertainty points             ▼
   fidelity gate ◄── registry (versions+metrics) ◄── train (XGBoost ensemble / PyTorch MLP ensemble)
        │
        ▼
   predict() / FastAPI / CLI ──(uncertain or out-of-range)──► REopt.jl fallback
```

## Setup

REopt.jl is used from the **`master` branch** (`REopt#master`), in its own Julia project under `julia/`
(the local `REopt.jl` clone is never touched).

```powershell
# 1. Julia (>=1.10; 1.13 works with REopt master)
winget install julialang.juliaup
# 2. REopt#master + HiGHS (precompiles; takes several minutes the first time)
julia julia/setup.jl
# 3. Python env (uv shown; any venv works)
uv venv --python 3.12 .venv
$env:VIRTUAL_ENV = "$PWD\.venv"; uv pip install -e ".[nn,api,dev]"
# 4. verify
.venv\Scripts\reopt-surrogate check-env
```

`check-env` starts a worker, reports Julia/REopt versions and that REopt tracks `master`, and prints these
instructions if something is missing. Env vars: `JULIA` (executable), `REOPT_SURROGATE_JULIA_PROJECT`
(Julia project dir), `REOPT_SURROGATE_MODELS` (registry dir for `predict()`).
Extras: `nn` (PyTorch), `api` (FastAPI), `juliacall` (in-process backend instead of subprocess workers), `dev`.

### PV resource note
PVWatts needs network + an NLR developer API key. If `NLR_DEVELOPER_API_KEY` (or `NREL_DEVELOPER_API_KEY`) is set,
REopt uses PVWatts. Otherwise `worker.jl` supplies an **offline synthetic hourly PV production profile**
(clear-sky, latitude-tilt, latitude-dependent clearness) via `production_factor_series`. The surrogate is therefore a
surrogate of REopt *with that PV resource*; set the key to train on PVWatts. Tariffs are parametric
(blended energy rate, demand rate, 2-period TOU ratio, export rate) so no URDB key is needed.
PV/storage sizes are capped relative to load in `worker.jl` (PV <= annual_kWh/1000 kW, a roof-area-style limit; storage <= 5x mean load kW / 20x mean load kWh). The caps are part of the scenario definition, so cap-bound results are valid training data.

## Input space (`space.py`)
`building_type` (10 CRB types) × `city` (16 CRB cities → lat/lon), `annual_kwh` (log 2e5–5e6), `energy_rate`,
`demand_rate`, `tou_ratio`, `export_rate_frac`, `discount_rate`, `elec_escalation`, `tax_rate`, `itc_pv`,
`itc_storage`, `pv_cost_per_kw`, `batt_cost_per_kw`, `batt_cost_per_kwh`, `analysis_years`. Sampling: Sobol (default),
LHS, random. Ranges double as validation ranges (out-of-range inputs are rejected in data generation and trigger
fallback at inference).

## CLI
```powershell
reopt-surrogate check-env
reopt-surrogate generate -n 64 --workers 4          # resumable; re-run to continue / skips stored inputs
reopt-surrogate train --kind gbm                    # or --kind nn; writes parity plots to reports/
reopt-surrogate loop --rounds 3 --batch-size 10 --gate-n 6 --workers 4   # active learning + retrain + gate
reopt-surrogate gate -n 10                          # fresh REopt runs vs latest model
reopt-surrogate status
reopt-surrogate predict --json '{"building_type":"Hospital","city":"Phoenix","annual_kwh":2.5e6}'
reopt-surrogate serve --port 8000 [--fallback]      # FastAPI: POST /predict, GET /health, GET /model
```
Global flags: `--data data/runs.sqlite --models models`. `--backend mock` (loop/gate) uses an analytic stand-in
(tests/dry runs only).

## Web UI
```powershell
reopt-surrogate ui --port 8000            # add --backend mock to try it without Julia
```
Open http://127.0.0.1:8000. Tabs: **Predict & compare** (fill a scenario, get a surrogate prediction with 10-90% intervals,
or run the real REopt solve in the background and see a side-by-side table with % errors and interval coverage; the REopt
result is saved as training data), **Train & data** (generate REopt runs, train XGBoost/NN, run the active-learning loop,
watch jobs and recent runs), **Models** (versions, choose which one serves, held-out metrics and parity plots),
**Comparisons** (all saved REopt-vs-surrogate comparisons). Heavy jobs run one at a time; the JSON API is documented at `/docs`.
The UI has no authentication - bind to localhost only.

## Python
```python
from reopt_surrogate.api import SurrogateService
svc = SurrogateService("models")            # allow_fallback=True needs Julia
r = svc.predict({"building_type": "Hospital", "city": "Phoenix", "annual_kwh": 2.5e6})
r["outputs"], r["uncertainty_score"], r["interval"], r["source"]   # 'surrogate' or 'reopt'
```
Omitted financial/cost inputs use sensible defaults (`api.DEFAULTS`).

## How it works
- **Data**: each Julia worker is a persistent process (`worker.jl`, JSON lines) so REopt compiles once. Results are stored in
  SQLite (WAL) keyed by an input hash: inputs, outputs, status, solve time, batch, source. Infeasible/error/timeout
  runs are recorded but excluded from training; timeouts are retried on resume. Export with `RunStore.export_parquet`.
- **Features/targets**: derived economics (net-of-ITC costs, real discount, rate ratios, one-hot categorical, lat/lon).
  Targets are scaled by mean load (kW/kWh) or annual kWh ($) so one model spans building sizes.
- **Models**: XGBoost bootstrap ensemble (+ 10/90% quantile models) and a PyTorch MLP ensemble. Ensemble spread gives the
  uncertainty score (mean over outputs of std / training-target std).
- **Splits/metrics**: stable hash-based train/val/test (a run never changes split as data grows). Per-output MAE, MAPE
  (rows with |y| above 5% of mean |y|), sMAPE, R²; parity plots per model/split.
- **Continuous loop** (`active.run_loop`): train → evaluate → calibrate uncertainty threshold τ → (optional) fidelity gate
  → register version → score a Sobol/random candidate pool → pick top-uncertainty, diversity-penalised points → run
  REopt → repeat. Models are retrained on the full grown dataset each round. Versions live in `models/vNNNN/`
  (`model.joblib`, `meta.json`, `history.jsonl`); `LATEST` only advances if held-out sMAPE didn't regress >10% and the gate passes.
- **Fidelity gate** (`gate.py`): τ is the largest score whose in-range mean normalized error ≤ `max_error` (validation data).
  `fidelity_check` runs fresh random REopt solves, compares to predictions, and passes if error (overall, or on points
  the surrogate would serve) ≤ `max_error`. At inference, score > τ or out-of-range input ⇒ flagged and re-solved with
  REopt (and stored as new training data with `source=fallback`).

## Tests and demo
```powershell
pytest                       # fast tests use an analytic mock solver
pytest -m julia              # real REopt integration test (needs Julia setup)
python examples/demo.py --mock            # seconds
python examples/demo.py --workers 4       # ~45 real REopt solves end-to-end
```
