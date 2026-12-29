"""Import runs from a PostgreSQL copy of the REopt API database (see the reopt-analysis-db project)."""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from .schema import conform
from .store import RecordStore

SQL = Path(__file__).with_name("api_export.sql")
LOCAL_DSN = "host=localhost port=5433 dbname=reopt_analysis user=analyst password=analyst"  # local read-only copy


def query(since: str) -> str:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
        raise ValueError("since must look like 2026-01-31")
    return SQL.read_text(encoding="utf-8").replace("'{since}'", f"'{since}'")


def read_database(dsn: str, since: str) -> pd.DataFrame:
    import psycopg

    buf = io.BytesIO()
    with psycopg.connect(dsn) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute("set local jit = off")
            with cur.copy(f"copy ({query(since)}) to stdout with (format csv, header)") as copy:
                for chunk in copy:
                    buf.write(chunk)
    buf.seek(0)
    return pd.read_csv(buf, low_memory=False)


def import_api(store: RecordStore, dsn: str = LOCAL_DSN, since: str | None = None, csv: str | None = None) -> dict:
    """Add new API runs. Without `since`, starts 3 days before the newest API run already stored."""
    if csv:
        df = pd.read_csv(csv, low_memory=False)
    else:
        newest = store.newest("api")
        since = since or ((pd.Timestamp(newest) - pd.Timedelta(days=3)).strftime("%Y-%m-%d") if newest else "2000-01-01")
        df = read_database(dsn, since)
    df = conform(df)
    return store.upsert(df[df["status"] != "unfinished"])
