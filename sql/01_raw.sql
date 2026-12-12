-- RAW layer: an untouched, all-text copy of each source file plus load metadata.
-- Loading as VARCHAR means nothing is silently coerced; typing happens in the clean layer.
-- Placeholders {table} and {file} are filled in by pipelines/warehouse.py.
CREATE SCHEMA IF NOT EXISTS raw;

CREATE OR REPLACE TABLE raw.{table} AS
SELECT
    *,
    '{file_name}'        AS _source_file,
    current_timestamp    AS _loaded_at
FROM read_csv('{file}', all_varchar = true, header = true);
