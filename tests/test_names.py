import pandas as pd
import pytest

from pipelines.cleaning.names import (
    match_key,
    resolve,
    standardise_column,
    state_lookup,
    subdivision_lookup,
)


@pytest.mark.parametrize(
    ("raw", "key"),
    [("Jammu & Kashmir", "jammu and kashmir"), ("  Tamil   Nadu ", "tamil nadu"),
     ("S.A.S Nagar", "sas nagar"), ("ANDAMAN & NICOBAR ISLANDS", "andaman and nicobar islands")],
)
def test_match_key(raw: str, key: str) -> None:
    assert match_key(raw) == key


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [("Jammu And Kashmir", "Jammu and Kashmir"), ("Orissa", "Odisha"), ("Pondicherry", "Puducherry"),
     ("Daman & Diu", "Dadra and Nagar Haveli and Daman and Diu"),
     ("The Dadra And Nagar Haveli And Daman And Diu", "Dadra and Nagar Haveli and Daman and Diu"),
     ("Andaman & Nicobar Islands", "Andaman and Nicobar Islands")],
)
def test_state_aliases_resolve(raw: str, canonical: str) -> None:
    assert resolve(pd.Series([raw]), state_lookup()).iloc[0] == canonical


def test_subdivision_typo_resolves() -> None:
    out = resolve(pd.Series(["MATATHWADA", "Orissa", "Tamil Nadu & Pondicherry"]), subdivision_lookup())
    assert out.tolist() == ["Marathwada", "Odisha", "Tamil Nadu"]


def test_unknown_state_is_dropped_and_logged(clog) -> None:
    df = pd.DataFrame({"state": ["Kerala", "Atlantis"]})
    out, audit = standardise_column(df, "state", state_lookup(), "t", clog)
    assert out["state"].tolist() == ["Kerala"]
    assert any(e.rule_id == "STATE_NAME_UNMAPPED" and e.rows_affected == 1 for e in clog.entries)
    assert set(audit["raw_name"]) == {"Kerala", "Atlantis"}
