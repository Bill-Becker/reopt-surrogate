"""Two-step surrogate: first whether PV / a battery is chosen, then how big. Trained on records from either source."""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from .schema import SCHEMA_VERSION, features, usable

ON = 0.01  # kW or kWh; smaller sizes count as "not built"
SIZES = {"pv_kw": "pv", "batt_kw": "batt", "batt_kwh": "batt"}


def project_key(df: pd.DataFrame) -> pd.Series:
    """Runs of the same site and load are one project."""
    return df["group_id"] + "_" + df["load_kwh"].map(lambda v: f"{v:.3g}")


def split(df: pd.DataFrame, test_frac: float = 0.15) -> pd.Series:
    """Fixed by site, so test sites stay out of every model's training data, now and after updates."""
    u = df["group_id"].map(lambda g: int(g[:8], 16) / 0xFFFFFFFF)
    return pd.Series(np.where(u < test_frac, "test", "train"), index=df.index)


def weights(df: pd.DataFrame, half_life_days: float | None = None, jl_weight: float = 1.0) -> np.ndarray:
    """Each project counts once. Optionally favor recent runs, or REopt.jl runs."""
    k = project_key(df)
    w = (1.0 / k.groupby(k).transform("size")).to_numpy(float)
    if half_life_days:
        t = pd.to_datetime(df["created"], utc=True)
        w = w * 0.5 ** ((t.max() - t).dt.total_seconds().to_numpy() / 86400 / half_life_days)
    return w * np.where(df["source"] == "reopt_jl", jl_weight, 1.0)


def can_choose(df: pd.DataFrame, tech: str) -> pd.Series:
    """REopt was free to pick the size (it was offered and not fixed)."""
    ok = df[f"{tech}_allowed"] == 1
    for u in (("kw",) if tech == "pv" else ("kw", "kwh")):
        ok &= df[f"{tech}_min_{u}"].fillna(0) < df[f"{tech}_max_{u}"].fillna(0) * 0.98
    return ok


@dataclass
class UnifiedSurrogate:
    n_members: int = 4
    seed: int = 0
    n_estimators: int = 500
    half_life_days: float | None = None
    jl_weight: float = 1.0
    schema_version: int = SCHEMA_VERSION
    members: list[dict] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> "UnifiedSurrogate":
        df = df[usable(df)].reset_index(drop=True)
        X = features(df)
        self.columns = list(X.columns)
        self.range = X.quantile([0.005, 0.995])
        w, sites = weights(df, self.half_life_days, self.jl_weight), df["group_id"].unique()
        rng, self.members = np.random.default_rng(self.seed), []
        kw = dict(n_estimators=self.n_estimators, max_depth=7, learning_rate=0.06, subsample=0.8, colsample_bytree=0.7,
                  min_child_weight=0.5, tree_method="hist", n_jobs=-1)
        for k in range(self.n_members):  # each member leaves out a random fifth of the sites
            keep = ~df["group_id"].isin(rng.choice(sites, len(sites) // 5, replace=False)).to_numpy()
            m: dict = {}
            for tech in ("pv", "batt"):
                i = np.flatnonzero(keep & can_choose(df, tech).to_numpy())
                on = (df[f"{tech}_kw"] > ON).to_numpy()
                if len(i) and 0 < on[i].mean() < 1:
                    m[f"{tech}_on"] = XGBClassifier(random_state=self.seed + k, **kw).fit(X.iloc[i], on[i], sample_weight=w[i])
                else:
                    m[f"{tech}_on"] = float(on[i].mean()) if len(i) else 0.0
            for size, tech in SIZES.items():
                i = np.flatnonzero(keep & can_choose(df, tech).to_numpy() & (df[size] > ON).to_numpy())
                if len(i) >= 10:
                    y = np.log((df[size] / df["load_peak_kw"]).clip(1e-4, 1e3)).to_numpy()
                    m[size] = XGBRegressor(random_state=self.seed + k, objective="reg:absoluteerror", **kw).fit(
                        X.iloc[i], y[i], sample_weight=w[i])
            i = np.flatnonzero(keep)
            m["lcc"] = XGBRegressor(random_state=self.seed + k, **kw).fit(
                X.iloc[i], (df["lcc"] / df["lcc_bau"]).clip(-1, 3).iloc[i], sample_weight=w[i])
            self.members.append(m)
        self.n_train, self.n_projects = len(df), int(project_key(df).nunique())
        self.trained_to = df["created"].max()
        self.trained_on = df["source"].value_counts().to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X, pk = features(df)[self.columns], df["load_peak_kw"].to_numpy(float)
        out, spread = pd.DataFrame(index=df.index), []
        for tech in ("pv", "batt"):
            ps = np.stack([np.full(len(X), m[f"{tech}_on"]) if isinstance(m[f"{tech}_on"], float)
                           else m[f"{tech}_on"].predict_proba(X)[:, 1] for m in self.members])
            free = can_choose(df, tech).to_numpy()
            p = np.where(df[f"{tech}_allowed"] == 1, ps.mean(0), 0.0)
            out[f"{tech}_chance"] = np.where(free, p, (df[f"{tech}_allowed"] == 1).astype(float))
            spread.append(np.where(free, 4 * p * (1 - p), 0))
        for size, tech in SIZES.items():
            ms = [m[size].predict(X) for m in self.members if size in m]
            lo, hi = (df[f"{tech}_{b}_{size.split('_')[1]}"].fillna(0).to_numpy(float) for b in ("min", "max"))
            on = out[f"{tech}_chance"].to_numpy() > 0.5
            logs = np.stack(ms) if ms else np.zeros((1, len(X)))
            kw = np.where(on, np.exp(logs.mean(0)) * pk if ms else 0.0, 0.0)
            out[size] = np.clip(kw, lo, np.maximum(lo, hi))
            spread.append(np.where(on & can_choose(df, tech).to_numpy(), np.minimum(1, logs.std(0) * 2), 0))
        ratio = np.mean([m["lcc"].predict(X) for m in self.members], axis=0)
        out["lcc"] = ratio * df["lcc_bau"].to_numpy(float)
        out["npv"] = df["lcc_bau"].to_numpy(float) - out["lcc"]
        lo, hi = self.range.iloc[0], self.range.iloc[1]
        pad = (hi - lo) * 0.05 + 1e-9
        out["outside_inputs"] = [", ".join(X.columns[(r < lo - pad) | (r > hi + pad)]) for _, r in X.iterrows()] \
            if len(X) <= 1000 else ""
        out["uncertainty"] = np.mean(spread, axis=0)  # 0 = sure, 1 = guessing
        return out

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "UnifiedSurrogate":
        return joblib.load(path)


def _wq(v: np.ndarray, w: np.ndarray, q: float) -> float:
    if not len(v):
        return float("nan")
    o = np.argsort(v)
    return float(v[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), q)])


def score(model: UnifiedSurrogate, df: pd.DataFrame) -> dict:
    """Accuracy on held-out runs, each project counted once. Size errors cover runs where REopt built something."""
    df = df[usable(df)].reset_index(drop=True)
    if df.empty:
        return {"projects": 0}
    pred, w = model.predict(df), weights(df)
    out: dict = {"runs": len(df), "projects": int(project_key(df).nunique()), "sites": int(df["group_id"].nunique())}
    for tech in ("pv", "batt"):
        c = can_choose(df, tech).to_numpy()
        if c.any():
            on = (df[f"{tech}_kw"] > ON).to_numpy()
            out[f"{tech}_choice_right"] = float(np.average(((pred[f"{tech}_chance"] > 0.5) == on)[c], weights=w[c]))
    for size, tech in SIZES.items():
        i = can_choose(df, tech).to_numpy() & (df[size] > ON).to_numpy()
        if i.any():
            e = (pred[size][i] / df[size][i] - 1).abs().to_numpy()
            out[f"{size}_median_error"], out[f"{size}_within_25pct"] = _wq(e, w[i], 0.5), float(np.average(e <= 0.25, weights=w[i]))
    e = ((pred["lcc"] - df["lcc"]).abs() / df["lcc_bau"]).to_numpy()
    out["lcc_median_error"] = _wq(e, w, 0.5)
    return out


def loss(s: dict) -> float:
    """One number for comparing models: wrong choices plus typical size errors (each capped at 100%)."""
    parts = [1 - v for k, v in s.items() if k.endswith("choice_right")]
    parts += [min(1.0, v) / 2 for k, v in s.items() if k.endswith("_median_error") and v == v and not k.startswith("lcc")]
    return float(np.mean(parts)) if parts else float("nan")
