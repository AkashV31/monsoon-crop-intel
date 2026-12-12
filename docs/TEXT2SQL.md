# Phase 5 — text-to-SQL ("ask your data")

Code: [`text2sql/`](../text2sql) · Config: `text_to_sql` in [`config/settings.yaml`](../config/settings.yaml) ·
Tests: [`tests/test_text2sql.py`](../tests/test_text2sql.py)

## Flow
```mermaid
flowchart LR
    Q[Question] --> L{length / injection-phrase check}
    L --> G[Claude: question in &lt;question&gt; tags + schema -> JSON sql / cannot_answer]
    G -->|cannot_answer| R[Refusal shown]
    G --> V[validator.py: sqlglot parse]
    V -->|rejected| F[error fed back once] --> G
    V --> X[DuckDB read-only, external access off, config locked, LIMIT, timeout]
    X -->|DB error| F
    X --> S[Claude: rows in &lt;results&gt; tags -> 2-4 sentence answer]
    S --> A[Answer + SQL + rows]
```

## Safeguards (defence in depth)
| Layer | What it stops |
|---|---|
| Question length cap (500 chars), flags phrases like "ignore previous" | Oversized prompts; flags (does not trust) obvious injection |
| Question passed as data in `<question>` tags; rules in the system prompt; `cannot_answer` output | Model asked to do things outside the data |
| Structured JSON output (`output_config.format` JSON schema) | Free-text replies that smuggle extra statements |
| **Validator**: one statement, SELECT/WITH/UNION only, no DDL/DML/COPY/ATTACH/PRAGMA/SET/INSTALL/`SELECT INTO` anywhere in the tree, every table schema-qualified and on the 9-table allow-list, no table functions, no `read_*`/`glob`/`getenv`/`current_setting`/`duckdb_*` functions, no file paths | Destructive SQL, reading `raw.*`, model internals, catalogs, files (`.env`), env vars |
| **DuckDB connection**: `read_only=True`, `enable_external_access=false`, `lock_configuration=true` | Anything the validator misses: writes, file / network reads and `SET` all fail in the engine itself (tested) |
| Row cap (200 returned, 50 sent to summary) + 15 s timeout via `interrupt()` | Huge result sets, runaway queries |
| Summary model gets rows inside `<results>` marked as data and has no tools | Injection stored in data can at most produce a wrong sentence, never an action |
| SQL always returned with the answer | User can check what actually ran |

## LLM provider
`LLM_PROVIDER` / `LLM_MODEL` / `LLM_API_KEY` in `.env` (never in code). Implemented: `anthropic` via the official SDK,
default model `claude-opus-5-5`, effort `medium`, server-side refusal fallbacks enabled (`fallbacks="default"`).
A new provider = one class with `generate_json` and `generate_text` registered in `PROVIDERS`.

## Evaluation (`python -m text2sql.evaluate`)
12 questions with hand-written gold SQL over every allow-listed table (rankings, averages with the `unit_suspect`
filter, sub-queries, counts) plus 3 that must be refused (delete request, `.env` request, off-topic). A question is
correct if every gold row's values (rounded to 0.1, case-insensitive) appear in one returned row. The run also checks
that every table's row count is unchanged afterwards.

**Status: not run yet — no API credentials on this machine.** Results will be written to
`docs/results/phase5_text2sql_eval_summary.json` and reported here as measured, including failures.

## Limitations
- The validator is allow-list based; a new DuckDB function that reads files under an unlisted name would still be
  stopped by `enable_external_access=false`, but not by the validator.
- The injection-phrase list is a signal only; the real protection is that nothing the model writes can modify data.
- Accuracy depends on the schema text; ambiguous questions ("worst monsoon") are resolved by the model's choice of
  column, which is why the SQL is always shown.
- Each question costs two LLM calls (three if the first query fails).
