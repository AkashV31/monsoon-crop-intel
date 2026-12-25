"""SQL safety validator. The LLM's SQL is untrusted input: it only runs if it passes every check.

Checks (all must pass):
  1. Exactly one statement, parseable as DuckDB SQL.
  2. The statement is a read-only query (SELECT / WITH ... SELECT / set operations).
  3. No write, DDL, transaction, settings, file or extension node anywhere in the tree
     (INSERT, UPDATE, DELETE, MERGE, CREATE, DROP, ALTER, COPY, ATTACH, PRAGMA, SET, INSTALL, ...).
  4. Every table referenced is schema-qualified and on the allow-list (CTE names excepted).
  5. No table function or function whose name starts with a denied prefix (read_csv, glob, ...).
This is layer one. Layer two is the database itself: queries run on a read-only DuckDB
connection with external access disabled and configuration locked (see ``service.execute``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in (
        "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "TruncateTable", "Copy",
        "Command", "Set", "Pragma", "Attach", "Detach", "Use", "Transaction", "Commit", "Rollback",
        "Grant", "Revoke", "Into", "LoadData", "Install", "Describe", "Analyze", "Kill",
    ) if hasattr(exp, name))
QUERY_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)


class SQLValidationError(ValueError):
    """Raised when generated SQL is not safe to run. The message is safe to show the user."""


@dataclass
class ValidationResult:
    """Normalised SQL plus what it touches."""

    sql: str
    tables: list[str] = field(default_factory=list)


def _func_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return (node.sql_name() if hasattr(node, "sql_name") else type(node).__name__).lower()


def validate_sql(sql: str, allowed_tables: set[str], denied_prefixes: list[str]) -> ValidationResult:
    """Return the normalised SQL if it is a safe, allow-listed, read-only query; raise otherwise."""
    if not sql or not sql.strip():
        raise SQLValidationError("Empty SQL.")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except ParseError as e:
        raise SQLValidationError(f"SQL could not be parsed: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise SQLValidationError(f"Exactly one statement is allowed (got {len(statements)}).")
    tree = statements[0]

    if not isinstance(tree, QUERY_ROOTS):
        raise SQLValidationError(f"Only SELECT queries are allowed (got {type(tree).__name__.upper()}).")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SQLValidationError(f"Forbidden operation: {type(node).__name__.upper()}.")

    allowed = {t.lower() for t in allowed_tables}
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    used = set()
    for table in tree.find_all(exp.Table):
        if isinstance(table.this, exp.Func):        # FROM read_csv(...) and friends
            raise SQLValidationError(f"Table functions are not allowed: {_func_name(table.this)}.")
        name, schema, catalog = table.name.lower(), table.db.lower(), table.catalog.lower()
        if any(ch in name for ch in "/\\:") or name.endswith((".csv", ".parquet", ".json", ".db", ".duckdb")):
            raise SQLValidationError("Reading files directly is not allowed.")
        if not schema and not catalog and name in cte_names:
            continue
        if catalog:
            raise SQLValidationError(f"Cross-database references are not allowed: {table.sql()}.")
        if not schema:
            raise SQLValidationError(f"Table '{name}' must be schema-qualified, e.g. analytics.{name}.")
        full = f"{schema}.{name}"
        if full not in allowed:
            raise SQLValidationError(f"Table '{full}' is not on the allow-list.")
        used.add(full)

    prefixes = tuple(p.lower() for p in denied_prefixes)
    for func in tree.find_all(exp.Func):
        fname = _func_name(func)
        if fname.startswith(prefixes):
            raise SQLValidationError(f"Function '{fname}' is not allowed.")
    if not used:
        raise SQLValidationError("The query must read from at least one allowed table.")
    return ValidationResult(sql=tree.sql(dialect="duckdb"), tables=sorted(used))
