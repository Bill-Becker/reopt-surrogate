"""Training pipeline over a RunStore + versioned model registry."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .space import OUTPUTS
from .store import RunStore
from .train import Surrogate, assign_split, metrics, parity_plot


def load_splits(store: RunStore) -> dict[str, pd.DataFrame]:
    df = store.load(status="ok")
    if df.empty:
        return {"train": df, "val": df, "test": df}
    df["split"] = assign_split(df)
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}


def train_from_store(store: RunStore, kind: str = "gbm", seed: int = 0, plot_dir: str | Path | None = None,
                     **kw) -> tuple[Surrogate, dict]:
    sp = load_splits(store)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    if len(tr) < 8:
        raise ValueError(f"need at least 8 training runs, have {len(tr)} (total ok={len(tr) + len(va) + len(te)})")
    # tiny datasets: fold val into train so the model still has data; metrics then come from test only
    model = Surrogate(kind=kind, seed=seed, **kw).fit(tr, va if len(va) >= 5 else None)
    info: dict = {"kind": kind, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "created_at": time.time()}
    for name, part in (("val", va), ("test", te)):
        if len(part) >= 3:
            m = model.evaluate(part)
            info[f"{name}_metrics"] = m.to_dict("index")
            if plot_dir:
                parity_plot(part[model.outputs], model.predict(part), Path(plot_dir) / f"parity_{kind}_{name}.png",
                            f"{kind} {name} (n={len(part)})")
    ref = info.get("test_metrics") or info.get("val_metrics")
    info["summary_smape_pct"] = float(pd.DataFrame(ref).T["smape_pct"].mean()) if ref else float("nan")
    return model, info


class Registry:
    """Directory of versions: <root>/v0001/{model.joblib,meta.json}; <root>/LATEST names the served version."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def versions(self) -> list[str]:
        return sorted(p.name for p in self.root.glob("v[0-9]*") if p.is_dir())

    def latest(self) -> str | None:
        f = self.root / "LATEST"
        return f.read_text().strip() if f.exists() else None

    def register(self, model: Surrogate, meta: dict, promote: bool = True) -> str:
        v = f"v{len(self.versions()) + 1:04d}"
        d = self.root / v
        d.mkdir()
        model.save(d / "model.joblib")
        meta = {**meta, "version": v}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
        if promote:
            (self.root / "LATEST").write_text(v)
        return v

    def meta(self, version: str | None = None) -> dict:
        v = version or self.latest()
        if v is None:
            raise FileNotFoundError(f"no model registered in {self.root}")
        return json.loads((self.root / v / "meta.json").read_text())

    def update_meta(self, version: str, **fields) -> None:
        m = self.meta(version)
        m.update(fields)
        (self.root / version / "meta.json").write_text(json.dumps(m, indent=2, default=float))

    def load(self, version: str | None = None) -> Surrogate:
        v = version or self.latest()
        if v is None:
            raise FileNotFoundError(f"no model registered in {self.root}; run `reopt-surrogate train` first")
        return Surrogate.load(self.root / v / "model.joblib")

    def history(self) -> pd.DataFrame:
        rows = []
        for v in self.versions():
            m = self.meta(v)
            rows.append({"version": v, "kind": m.get("kind"), "n_train": m.get("n_train"),
                         "n_test": m.get("n_test"), "smape_pct": m.get("summary_smape_pct"),
                         "tau": m.get("tau"), "promoted": v == self.latest()})
        return pd.DataFrame(rows)
