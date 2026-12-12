"""State, district and IMD-subdivision name standardisation.

Strategy (same for every name type):
1. Build a *match key*: lower-case, '&' -> 'and', punctuation removed, whitespace collapsed.
   This alone fixes most mismatches ("Jammu And Kashmir" vs "Jammu & Kashmir").
2. Look the key up in a curated alias table (``pipelines/mappings/*_aliases.csv``) for
   renames, merges and typos that a key can't fix ("Orissa" -> "Odisha").
3. Otherwise match the key against the canonical list.
Anything still unmatched is returned as missing so the caller can log and drop it.
"""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from common.config import path
from pipelines.cleaning.cleaning_log import CleaningLog

_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")


def match_key(name: str) -> str:
    """Return a normalised key used only for matching names.

    >>> match_key("  Jammu & Kashmir ")
    'jammu and kashmir'
    >>> match_key("S.A.S Nagar")
    'sas nagar'
    """
    text = str(name).lower().replace("&", " and ")
    text = _NON_ALNUM.sub("", text)
    return _SPACES.sub(" ", text).strip()


def tidy_display_name(name: str) -> str:
    """Trim and collapse whitespace without changing spelling (for district names)."""
    return _SPACES.sub(" ", str(name)).strip()


def _mapping(file: str) -> pd.DataFrame:
    return pd.read_csv(path("mappings_dir") / file)


@lru_cache(maxsize=1)
def state_lookup() -> dict[str, str]:
    """Map match keys to canonical state names (canonical list + alias table)."""
    lookup = {match_key(s): s for s in _mapping("states.csv")["state"]}
    aliases = _mapping("state_aliases.csv")
    lookup.update({match_key(a): c for a, c in zip(aliases.alias_key, aliases.canonical, strict=True)})
    return lookup


@lru_cache(maxsize=1)
def subdivision_lookup() -> dict[str, str]:
    """Map match keys to canonical IMD subdivision names."""
    members = _mapping("subdivision_to_state.csv")
    lookup = {match_key(s): s for s in members["subdivision"].unique()}
    aliases = _mapping("subdivision_aliases.csv")
    lookup.update({match_key(a): c for a, c in zip(aliases.alias_key, aliases.canonical, strict=True)})
    return lookup


def resolve(names: pd.Series, lookup: dict[str, str]) -> pd.Series:
    """Resolve raw names to canonical names; unmatched names become NA."""
    return names.map(lambda n: lookup.get(match_key(n)) if pd.notna(n) else None)


def standardise_column(
    df: pd.DataFrame,
    column: str,
    lookup: dict[str, str],
    dataset: str,
    clog: CleaningLog,
    kind: str = "state",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace ``column`` with canonical names, dropping rows that can't be mapped.

    Returns the cleaned frame and a mapping-audit frame (raw -> canonical, row counts)
    that is stored in the warehouse as documentation of every mismatch resolved.
    """
    canonical = resolve(df[column], lookup)
    audit = (
        pd.DataFrame({"dataset": dataset, "kind": kind, "raw_name": df[column], "canonical": canonical})
        .value_counts(dropna=False)
        .rename("rows")
        .reset_index()
    )
    audit["changed"] = audit["raw_name"] != audit["canonical"]

    renamed = int((canonical.notna() & (canonical != df[column])).sum())
    clog.record(dataset, f"{kind.upper()}_NAME_STANDARDISE", "rename",
                f"Mapped raw {kind} names to canonical names via match key + alias table", renamed)
    unmapped = canonical.isna()
    if unmapped.any():
        missing = sorted(df.loc[unmapped, column].astype(str).unique())
        clog.record(dataset, f"{kind.upper()}_NAME_UNMAPPED", "drop",
                    f"Dropped rows whose {kind} could not be mapped: {missing}", int(unmapped.sum()))
    out = df.loc[~unmapped].copy()
    out[column] = canonical[~unmapped]
    return out, audit
