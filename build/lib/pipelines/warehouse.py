"""DuckDB warehouse helpers: connect, load raw files, write DataFrames, run SQL files."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd

from common.config import path

log = logging.getLogger(__name__)


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the project warehouse file."""
    db = path("warehouse")
    db.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db), read_only=read_only)


def _sql_literal(text: str) -> str:
    """Escape a string for use inside single quotes in SQL."""
    return text.replace("'", "''")


def load_raw(con: duckdb.DuckDBPyConnection, table: str, file: Path) -> int:
    """Copy a raw CSV into ``raw.<table>`` (all columns VARCHAR). Returns row count."""
    template = (path("sql_dir") / "01_raw.sql").read_text(encoding="utf-8")
    sql = template.format(table=table, file=_sql_literal(file.as_posix()), file_name=_sql_literal(file.name))
    con.execute(sql)
    rows = con.execute(f"SELECT COUNT(*) FROM raw.{table}").fetchone()[0]
    log.info("raw.%s loaded: %d rows", table, rows)
    return rows


def write_table(con: duckdb.DuckDBPyConnection, schema: str, table: str, frame: pd.DataFrame) -> None:
    """Create or replace ``schema.table`` from a DataFrame."""
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    con.register("_frame", frame)
    con.execute(f"CREATE OR REPLACE TABLE {schema}.{table} AS SELECT * FROM _frame")
    con.unregister("_frame")
    log.info("%s.%s written: %d rows", schema, table, len(frame))


def run_sql_file(con: duckdb.DuckDBPyConnection, name: str) -> None:
    """Execute every statement in ``sql/<name>``."""
    con.execute((path("sql_dir") / name).read_text(encoding="utf-8"))
    log.info("Executed sql/%s", name)
