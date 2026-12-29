"""Gradient-boosting surrogates: bootstrap ensemble (mean/std) and quantile interval models."""
from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor


class GBMEnsemble:
    """K bootstrap XGBoost members, one regressor per output. predict -> (mean, std) over members."""

    def __init__(self, n_members: int = 5, n_estimators: int = 300, max_depth: int = 5, learning_rate: float = 0.05,
                 subsample: float = 0.8, colsample_bytree: float = 0.8, seed: int = 0, n_jobs: int = 4):
        self.n_members, self.seed = n_members, seed
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                           subsample=subsample, colsample_bytree=colsample_bytree, n_jobs=n_jobs,
                           tree_method="hist", min_child_weight=1)
        self.members: list[list[XGBRegressor]] = []

    def fit(self, X: np.ndarray, Y: np.ndarray, X_val=None, Y_val=None) -> "GBMEnsemble":
        rng = np.random.default_rng(self.seed)
        n = len(X)
        self.members = []
        for k in range(self.n_members):
            idx = rng.integers(0, n, n) if self.n_members > 1 else np.arange(n)
            regs = []
            for j in range(Y.shape[1]):
                m = XGBRegressor(random_state=self.seed + 31 * k + j, **self.params)
                m.fit(X[idx], Y[idx, j])
                regs.append(m)
            self.members.append(regs)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = np.stack([np.column_stack([m.predict(X) for m in regs]) for regs in self.members])
        return preds.mean(0), preds.std(0)


class QuantileGBM:
    """Lower/upper quantile XGBoost models per output (prediction intervals)."""

    def __init__(self, quantiles=(0.1, 0.9), n_estimators: int = 200, max_depth: int = 4, learning_rate: float = 0.05,
                 seed: int = 0, n_jobs: int = 4):
        self.quantiles, self.seed = tuple(quantiles), seed
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                           n_jobs=n_jobs, tree_method="hist")
        self.models: dict[float, list[XGBRegressor]] = {}

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "QuantileGBM":
        for q in self.quantiles:
            self.models[q] = [
                XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, random_state=self.seed, **self.params)
                .fit(X, Y[:, j]) for j in range(Y.shape[1])
            ]
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = np.column_stack([m.predict(X) for m in self.models[self.quantiles[0]]])
        hi = np.column_stack([m.predict(X) for m in self.models[self.quantiles[-1]]])
        return np.minimum(lo, hi), np.maximum(lo, hi)
