import numpy as np
import pandas as pd

from pipelines.cleaning.crops import clean_crops, parse_crop_year, robust_z


def test_parse_crop_year_uses_start_year() -> None:
    assert parse_crop_year(pd.Series(["1997-1998", "2022-2023", "bad"])).tolist() == [1997, 2022, pd.NA]


def test_robust_z_flags_extreme_value() -> None:
    z = robust_z(pd.Series([1.0, 1.1, 0.9, 1.0, 1.05, 50.0]))
    assert abs(z.iloc[-1]) > 3.5
    assert (z.iloc[:-1].abs() < 3.5).all()


def test_robust_z_constant_series_is_zero() -> None:
    assert (robust_z(pd.Series([2.0, 2.0, 2.0])) == 0).all()


def _row(df: pd.DataFrame, crop: str, season: str = "Kharif") -> pd.Series:
    return df[(df["crop"] == crop) & (df["season"] == season)].iloc[0]


def test_clean_crops_rules(synthetic_crop_raw, clog) -> None:
    out, _ = clean_crops(synthetic_crop_raw, clog)

    assert "Total" not in set(out["season"])                       # aggregate rows dropped
    assert set(out["state"]) == {"Odisha"}                         # renamed; unknown state dropped
    assert out["crop_year"].unique().tolist() == [2001]
    assert np.isclose(_row(out, "Rice")["yield_t_ha"], 2.0)
    assert np.isclose(_row(out, "Cotton(Lint)")["production_t"], 200 * 170 / 1000)   # bales -> tonnes
    assert np.isnan(_row(out, "Maize")["yield_t_ha"])              # missing production -> NULL yield
    jowar = _row(out, "Jowar")
    assert jowar["zero_production"] and np.isnan(jowar["yield_t_ha"])
    assert np.isnan(_row(out, "Bajra")["yield_t_ha"])              # 900 t/ha is impossible -> NULL
    assert _row(out, "Rice")["is_monsoon_season"] and not _row(out, "Rice", "Rabi")["is_monsoon_season"]
    rules = {e.rule_id for e in clog.entries}
    assert {"DROP_TOTAL_SEASON", "BALES_TO_TONNES", "IMPOSSIBLE_YIELD", "FLAG_ZERO_PRODUCTION"} <= rules
