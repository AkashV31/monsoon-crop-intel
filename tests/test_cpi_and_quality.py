"""CPI cleaning and data-quality check tests. All inputs are SYNTHETIC."""

import duckdb
import numpy as np
import pandas as pd

from pipelines.cleaning.cpi import clean_cpi
from pipelines.quality import checks


def _cpi(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["baseyear", "year", "month", "state", "sector", "group",
                                       "subgroup", "index", "inflation", "status"])


def test_duplicate_versions_keep_series_consistent_row(clog) -> None:
    raw = _cpi([
        (2012, 2013, "January", "Kerala", "Combined", "General", "G", 104.6, None, "F"),
        (2012, 2013, "January", "Kerala", "Combined", "General", "G", 105.1, 10.5, "F"),
        (2012, 2014, "January", "Kerala", "Combined", "General", "G", 113.6, 8.60, "F"),  # implies 104.6
    ])
    out, _ = clean_cpi(raw, clog)
    jan13 = out[out["year"] == 2013]
    assert len(jan13) == 1 and np.isclose(jan13["cpi_index"].iloc[0], 104.6)


def test_zero_index_set_null_and_yoy_recomputed(clog) -> None:
    raw = _cpi([
        (2012, 2014, "March", "Goa", "Rural", "General", "G", 100.0, None, "F"),
        (2012, 2015, "March", "Goa", "Rural", "General", "G", 110.0, None, "F*"),
        (2012, 2015, "April", "Goa", "Rural", "General", "G", 0.0, 3.0, "F"),
    ])
    out, _ = clean_cpi(raw, clog)
    mar15 = out[(out["year"] == 2015) & (out["month_num"] == 3)].iloc[0]
    assert np.isclose(mar15["inflation_pct"], 10.0) and mar15["is_provisional"]
    assert np.isnan(out[out["month_num"] == 4]["cpi_index"].iloc[0])


def test_quality_checks_detect_problems() -> None:
    con = duckdb.connect()
    con.execute("CREATE SCHEMA clean")
    con.execute("CREATE TABLE clean.t AS SELECT * FROM (VALUES (1, 5.0), (1, NULL), (2, 99.0)) v(k, x)")
    assert not checks.check_unique(con, "clean.t", ["k"]).passed
    assert not checks.check_range(con, "clean.t", "x", 0, 10).passed
    assert checks.check_range(con, "clean.t", "x", 0, 10, where="k = 1").passed
    assert not checks.check_null_fraction(con, "clean.t", "x", 0.1).passed
    assert checks.check_min_rows(con, "clean.t", 3).passed
