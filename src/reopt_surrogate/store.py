"""SQLite run store (resumable, dedup by input hash) with Parquet export."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import pandas as pd

from .space import OUTPUTS, input_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    hash TEXT PRIMARY KEY,
    batch TEXT,
    source TEXT,
    status TEXT NOT NULL,
    solve_s REAL,
    created_at REAL,
    inputs TEXT NOT NULL,
    outputs TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
"""


class RunStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def known_hashes(self, retry_statuses: tuple[str, ...] = ()) -> set[str]:
        with self._lock:
            rows = self.conn.execute("SELECT hash, status FROM runs").fetchall()
        return {h for h, s in rows if s not in retry_statuses}

    def add(self, inputs: dict, status: str, outputs: dict | None = None, solve_s: float | None = None,
            batch: str = "", source: str = "sample", error: str | None = None) -> str:
        h = input_hash(inputs)
        row = (h, batch, source, status, solve_s, time.time(),
               json.dumps(_plain(inputs), sort_keys=True), json.dumps(outputs or {}), (error or "")[:1000])
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?)", row)
            self.conn.commit()
        return h

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self.conn.execute("SELECT status, COUNT(*) FROM runs GROUP BY status").fetchall()
        return dict(rows)

    def load(self, status: str | None = "ok", source: str | None = None) -> pd.DataFrame:
        """Flat frame: hash, batch, source, status, solve_s, <inputs>, <outputs>."""
        q, args = "SELECT hash,batch,source,status,solve_s,created_at,inputs,outputs FROM runs", []
        cond = []
        if status:
            cond.append("status=?"); args.append(status)
        if source:
            cond.append("source=?"); args.append(source)
        if cond:
            q += " WHERE " + " AND ".join(cond)
        q += " ORDER BY created_at"
        with self._lock:
            rows = self.conn.execute(q, args).fetchall()
        recs = []
        for h, b, s, st, t, c, i, o in rows:
            rec = {"hash": h, "batch": b, "source": s, "status": st, "solve_s": t, "created_at": c}
            rec.update(json.loads(i))
            out = json.loads(o) if o else {}
            for k in OUTPUTS:
                rec[k] = out.get(k)
            recs.append(rec)
        return pd.DataFrame(recs)

    def export_parquet(self, path: str | Path, status: str | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.load(status=status).to_parquet(path, index=False)
        return path


def _plain(d: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}
