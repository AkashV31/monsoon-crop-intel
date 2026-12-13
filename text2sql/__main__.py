"""Command line: ``python -m text2sql "Which state had the worst 2023 monsoon?"`` (add --json for raw output)."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from common.logging_setup import setup_logging
from text2sql.llm import LLMError, get_llm
from text2sql.service import ask

log = logging.getLogger("text2sql.cli")


def main() -> int:
    """CLI: answer one question and print the SQL, rows and summary. Exit 2 if no LLM is configured."""
    parser = argparse.ArgumentParser(description="Ask the warehouse a question in plain English.")
    parser.add_argument("question", nargs="+", help="the question, in quotes")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()
    setup_logging()
    try:
        llm = get_llm()
    except LLMError as e:
        log.error("LLM not configured: %s", e)   # e.g. no LLM_API_KEY in .env
        return 2
    res = ask(" ".join(args.question), llm)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0 if res.status == "ok" else 1
    print(f"\nQuestion : {res.question}\nStatus   : {res.status}")
    for w in res.warnings:
        print(f"Warning  : {w}")
    if res.sql:
        print(f"\nSQL that ran:\n{res.sql}\n")
    if res.rows:
        import pandas as pd
        print(pd.DataFrame(res.rows, columns=res.columns).head(15).to_string(index=False))
        if res.row_count > 15 or res.truncated:
            print(f"... {res.row_count} rows{' (truncated)' if res.truncated else ''}")
    print(f"\nAnswer   : {res.answer}")
    return 0 if res.status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
