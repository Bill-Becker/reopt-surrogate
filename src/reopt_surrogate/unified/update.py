"""Train on everything stored, compare with the model in use, and switch only if the new one is better."""
from __future__ import annotations

import time

import pandas as pd

from ..pipeline import Registry
from .model import UnifiedSurrogate, loss, project_key, score, split
from .schema import usable
from .store import RecordStore

MIN_PROJECTS = 40


def test_sets(df: pd.DataFrame, recent_days: int = 45) -> dict[str, pd.DataFrame]:
    """Held-out sites: all of them, the newest runs, and each source."""
    df = df[usable(df)]
    te = df[split(df) == "test"]
    t = pd.to_datetime(te["created"], utc=True)
    sets = {"all": te}
    api = te["source"] == "api"
    if api.any():
        sets["recent"] = te[api & (t >= t[api].max() - pd.Timedelta(days=recent_days))]
    sets.update({f"source_{s}": g for s, g in te.groupby("source")})
    return {k: v for k, v in sets.items() if len(v)}


def fit_and_compare(store: RecordStore, registry_dir: str = "models/unified", recent_days: int = 45,
                    tolerance: float = 0.01, force: bool = False, **model_kw) -> dict:
    df = store.load()
    use = df[usable(df)].reset_index(drop=True)
    if len(use) < 50:
        raise ValueError(f"only {len(use)} usable runs stored; import more first")
    new = UnifiedSurrogate(**model_kw).fit(use[split(use) == "train"])
    sets = test_sets(df, recent_days)
    scores = {k: score(new, v) for k, v in sets.items()}
    reg = Registry(registry_dir)
    old_scores, reason, promote = None, "first model", True
    if reg.latest():
        old = reg.load()
        if getattr(old, "schema_version", None) != new.schema_version:
            reason = "the record format changed"
        else:
            # Same held-out runs for both models. Newest runs decide; the full set guards against forgetting.
            old_scores = {k: score(old, v) for k, v in sets.items()}
            judge = "recent" if "recent" in sets and project_key(sets["recent"]).nunique() >= MIN_PROJECTS else "all"
            n, o = loss(scores[judge]), loss(old_scores[judge])
            na, oa = loss(scores["all"]), loss(old_scores["all"])
            promote = n <= o and na <= oa + tolerance
            reason = (f"error score on {judge} held-out runs {o:.3f} -> {n:.3f}; on all held-out runs {oa:.3f} -> {na:.3f}")
    promote = promote or force
    info = {"kind": "unified", "created_at": time.time(), "n_train": new.n_train, "n_projects": new.n_projects,
            "trained_on": new.trained_on, "trained_to": new.trained_to, "scores": scores, "previous_scores": old_scores,
            "promoted": promote, "reason": reason, "settings": model_kw}
    info["version"] = reg.register(new, info, promote=promote)
    return info
