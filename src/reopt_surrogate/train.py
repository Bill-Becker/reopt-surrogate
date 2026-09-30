"""Splits, metrics, surrogate wrapper (features + target scaling + model) and parity plots."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import build_features, scale_targets, unscale_targets
from .models.gbm import GBMEnsemble, QuantileGBM
from .space import OUTPUTS

NONNEG = {"pv_kw", "storage_kw", "storage_kwh", "capex"}


def assign_split(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15) -> pd.Series:
    """Stable hash-based split: a run keeps its split as the dataset grows (no train/test leakage across retrains)."""
    u = df["hash"].map(lambda h: int(h[:8], 16) / 0xFFFFFFFF)
    return pd.Series(np.where(u < test_frac, "test", np.where(u < test_frac + val_frac, "val", "train")),
                     index=df.index, name="split")


def metrics(y_true: pd.DataFrame, y_pred: pd.DataFrame, mape_floor_frac: float = 0.05) -> pd.DataFrame:
    """Per-output MAE, MAPE (rows with |y| > floor_frac * mean|y|), sMAPE, R2, count."""
    rows = {}
    for o in y_true.columns:
        t, p = y_true[o].to_numpy(float), y_pred[o].to_numpy(float)
        err = p - t
        floor = mape_floor_frac * max(np.mean(np.abs(t)), 1e-12)
        m = np.abs(t) > floor
        ss_tot = np.sum((t - t.mean()) ** 2)
        rows[o] = {
            "mae": float(np.mean(np.abs(err))),
            "mape_pct": float(np.mean(np.abs(err[m] / t[m])) * 100) if m.any() else float("nan"),
            "smape_pct": float(np.mean(2 * np.abs(err) / (np.abs(t) + np.abs(p) + 1e-12)) * 100),
            "r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
            "n": int(len(t)),
        }
    return pd.DataFrame(rows).T


class Surrogate:
    """features -> scaled targets -> ensemble; predicts original units plus uncertainty."""

    def __init__(self, kind: str = "gbm", outputs: list[str] | None = None, n_members: int = 5, seed: int = 0,
                 quantiles: bool = True, **model_kw):
        self.kind, self.outputs, self.seed = kind, outputs or list(OUTPUTS), seed
        self.n_members, self.quantiles, self.model_kw = n_members, quantiles, model_kw
        self.model = None
        self.qmodel = None

    def _new_model(self):
        if self.kind == "gbm":
            return GBMEnsemble(n_members=self.n_members, seed=self.seed, **self.model_kw)
        if self.kind == "nn":
            from .models.nn import NNEnsemble
            return NNEnsemble(n_members=self.n_members, seed=self.seed, **self.model_kw)
        raise ValueError(f"unknown model kind {self.kind!r}")

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> "Surrogate":
        X = build_features(train)
        self.columns = list(X.columns)
        Y = scale_targets(train, self.outputs)
        self.y_std = Y.std(ddof=0).to_numpy() + 1e-12
        Xv = Yv = None
        if val is not None and len(val):
            Xv, Yv = build_features(val)[self.columns].to_numpy(float), scale_targets(val, self.outputs).to_numpy(float)
        self.model = self._new_model().fit(X.to_numpy(float), Y.to_numpy(float), Xv, Yv)
        self.qmodel = None
        if self.quantiles and self.kind == "gbm" and len(train) >= 20:
            self.qmodel = QuantileGBM(seed=self.seed).fit(X.to_numpy(float), Y.to_numpy(float))
        self.n_train = len(train)
        return self

    def _predict_scaled(self, df: pd.DataFrame):
        X = build_features(df)[self.columns].to_numpy(float)
        mean, std = self.model.predict(X)
        return X, mean, std

    def predict(self, df: pd.DataFrame, with_uncertainty: bool = False):
        X, mean, std = self._predict_scaled(df)
        pred = unscale_targets(df, mean, self.outputs)
        for o in NONNEG & set(self.outputs):
            pred[o] = pred[o].clip(lower=0.0)
        if not with_uncertainty:
            return pred
        out = {"pred": pred, "std": unscale_targets(df, std, self.outputs), "score": self.uncertainty_score(std)}
        if self.qmodel is not None:
            lo, hi = self.qmodel.predict(X)
            out["lower"], out["upper"] = unscale_targets(df, lo, self.outputs), unscale_targets(df, hi, self.outputs)
        return out

    def uncertainty_score(self, std_scaled: np.ndarray) -> np.ndarray:
        """Mean over outputs of ensemble std relative to the training-target std (dimensionless, ~0 = confident)."""
        return (std_scaled / self.y_std).mean(axis=1)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.uncertainty_score(self._predict_scaled(df)[2])

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        return metrics(df[self.outputs], self.predict(df))

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Surrogate":
        return joblib.load(path)


def parity_plot(y_true: pd.DataFrame, y_pred: pd.DataFrame, path: str | Path, title: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = list(y_true.columns)
    n = len(cols)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow), squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        t, p = y_true[c].to_numpy(float), y_pred[c].to_numpy(float)
        ax.scatter(t, p, s=12, alpha=0.7)
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_title(c)
        ax.set_xlabel("REopt")
        ax.set_ylabel("surrogate")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
