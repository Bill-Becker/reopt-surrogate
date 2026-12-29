"""SQLite table of shared records. Re-importing a run replaces it, so imports can overlap safely."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from .schema import FIELDS, SCHEMA_VERSION, TEXT, conform


class RecordStore:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        cols = ", ".join(f'"{c}" {"TEXT" if c in TEXT else "REAL"}' for c in FIELDS)
        self.conn.execute("create table if not exists meta (key text primary key, value text)")
        row = self.conn.execute("select value from meta where key = 'schema_version'").fetchone()
        if row and int(row[0]) != SCHEMA_VERSION:
            raise RuntimeError(f"{path} uses record format {row[0]}, this code uses {SCHEMA_VERSION}. "
                               "Move the file aside and import again.")
        self.conn.execute("insert or ignore into meta values ('schema_version', ?)", (str(SCHEMA_VERSION),))
        self.conn.execute(f"create table if not exists records ({cols}, primary key (run_id))")
        # The scenario that produced a REopt.jl run, so it can be solved again with a newer REopt version.
        self.conn.execute("create table if not exists scenarios (run_id text primary key, scenario text)")
        self.conn.commit()

    def upsert(self, df: pd.DataFrame) -> dict[str, int]:
        df = conform(df)
        before = self.count()
        rows = df.astype(object).where(df.notna(), None).values.tolist()
        self.conn.executemany(f"insert or replace into records values ({','.join('?' * len(FIELDS))})", rows)
        self.conn.commit()
        added = self.count() - before
        return {"read": len(df), "added": added, "updated": len(df) - added}

    def save_scenario(self, run_id: str, scenario_json: str) -> None:
        self.conn.execute("insert or replace into scenarios values (?, ?)", (run_id, scenario_json))
        self.conn.commit()

    def has(self, run_id: str) -> bool:
        return self.conn.execute("select 1 from records where run_id = ? and status = 'ok'", (run_id,)).fetchone() is not None

    def count(self) -> int:
        return self.conn.execute("select count(*) from records").fetchone()[0]

    def newest(self, source: str) -> str | None:
        return self.conn.execute("select max(created) from records where source = ?", (source,)).fetchone()[0]

    def load(self) -> pd.DataFrame:
        return pd.read_sql("select * from records", self.conn)

    def summary(self) -> pd.DataFrame:
        return pd.read_sql("select source, reopt_version, status, count(*) as runs, min(created) as first, "
                           "max(created) as last from records group by 1, 2, 3 order by 1, 6", self.conn)

    def close(self) -> None:
        self.conn.close()
