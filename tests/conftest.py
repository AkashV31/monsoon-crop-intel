"""Shared fixtures. All data frames below are SYNTHETIC, hand-written test inputs
that only mimic the layout of the real sources; they are not real observations."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipelines.cleaning.cleaning_log import CleaningLog  # noqa: E402


@pytest.fixture
def clog() -> CleaningLog:
    return CleaningLog(run_id="test")


@pytest.fixture
def synthetic_crop_raw() -> pd.DataFrame:
    """SYNTHETIC rows in the DES crop file layout."""
    base = dict(state_code=1, district_code=10, district_name="Alpha", crop_code=1.0, crop_type="Cereals",
                area_unit="Hectare", production_unit="Tonnes", yield_unit="Tonnes/Hectare", id=0)
    rows = [
        dict(year="2001-2002", state_name="Orissa", crop_name="Rice", season="Kharif", area=100.0, production=200.0, **base),
        dict(year="2001-2002", state_name="Orissa", crop_name="Rice", season="Rabi", area=50.0, production=150.0, **base),
        dict(year="2001-2002", state_name="Orissa", crop_name="Rice", season="Total", area=150.0, production=350.0, **base),
        dict(year="2001-2002", state_name="Orissa", crop_name="Cotton(Lint)", season="Kharif",
             area=100.0, production=200.0, **base),
        dict(year="2001-2002", state_name="Orissa", crop_name="Maize", season="Kharif", area=10.0, production=None, **base),
        dict(year="2001-2002", state_name="Orissa", crop_name="Jowar", season="Kharif", area=10.0, production=0.0, **base),
        dict(year="2001-2002", state_name="Orissa", crop_name="Bajra", season="Kharif", area=1.0, production=900.0, **base),
        dict(year="2001-2002", state_name="Atlantis", crop_name="Rice", season="Kharif", area=10.0, production=20.0, **base),
    ]
    df = pd.DataFrame(rows)
    df["yield"] = (df["production"] / df["area"]).fillna(0)
    return df
