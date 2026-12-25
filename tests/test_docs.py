"""Keep the documentation true: links resolve, and every route, table and column is described.

The code guides (``CONTEXT.md``, ``docs/guide``) are personal notes outside git, so checks on them skip elsewhere."""

from __future__ import annotations

import re

import pytest

from common.config import PROJECT_ROOT, path

GUIDE = PROJECT_ROOT / "docs" / "guide"
PRIVATE = [PROJECT_ROOT / "CONTEXT.md", PROJECT_ROOT / "docs" / "ROADMAP.md",
           PROJECT_ROOT / "docs" / "RESUME_BULLETS.md", *GUIDE.glob("*.md")]   # listed in .gitignore
PUBLIC = [d for d in [PROJECT_ROOT / "README.md", *sorted((PROJECT_ROOT / "docs").glob("*.md"))] if d not in PRIVATE]
DOCS = PUBLIC + [d for d in PRIVATE if d.exists()]


def _guide(name: str) -> str:
    if not (GUIDE / name).exists():
        pytest.skip("personal code guides are not in the repository")
    return (GUIDE / name).read_text(encoding="utf-8")


def _anchors(text: str) -> set[str]:
    """Heading anchors as GitHub builds them: lower case, punctuation removed, spaces to hyphens."""
    heads = re.findall(r"^#+ (.+)$", re.sub(r"```.*?```", "", text, flags=re.S), flags=re.M)
    heads = [re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", h) for h in heads]
    return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in heads}


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.name)
def test_links_resolve(doc):
    text = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.S)
    broken = []
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", link):   # http:, mailto:
            continue
        file, _, anchor = link.partition("#")
        target = (doc.parent / file).resolve() if file else doc
        if not target.exists() or (doc in PUBLIC and target in PRIVATE):   # private files are missing on GitHub
            broken.append(link)
        elif anchor and target.suffix == ".md" and anchor not in _anchors(target.read_text(encoding="utf-8")):
            broken.append(link)
    assert not broken


def test_every_route_is_documented():
    pytest.importorskip("fastapi")
    from app.api import app

    guide = _guide("05_API.md")
    missing = [f"{m.upper()} {route}" for route, methods in app.openapi()["paths"].items() for m in methods
               if f"`{m.upper()} {route}`" not in guide]
    assert not missing


def test_every_table_and_column_is_documented():
    if not path("warehouse").exists():
        pytest.skip("warehouse not built")
    import duckdb

    guide = _guide("03_DATABASE_SCHEMA.md")
    con = duckdb.connect(str(path("warehouse")), read_only=True)
    try:
        columns = con.execute("SELECT table_schema, table_name, column_name FROM information_schema.columns "
                              "WHERE table_schema <> 'information_schema'").fetchall()
    finally:
        con.close()
    missing = []
    for schema, table, column in columns:
        name = f"{schema}.{table}"
        # The text about a table: its own section, or its row in a summary table.
        about = "\n".join(p for p in re.split(r"\n(?=#{2,3} )", guide) if name in p.splitlines()[0]) or \
                "\n".join(line for line in guide.splitlines() if f"`{name}`" in line)
        if f"`{column}`" not in about and not (schema == "raw" and column.startswith("_")):
            missing.append(f"{name}.{column}")
    assert columns and not missing
