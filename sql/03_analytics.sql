-- ANALYTICS layer: modelling- and dashboard-ready tables built only from the clean layer.
CREATE SCHEMA IF NOT EXISTS analytics;

-- 1. Monsoon (June-September) rainfall per state-year, with departure from normal.
--    A season total is only produced when all four months are present.
CREATE OR REPLACE TABLE analytics.state_monsoon_rain AS
WITH monthly AS (
    SELECT r.*
    FROM clean.rain_state_monthly r
    WHERE r.month IN (SELECT month FROM clean.ref_monsoon_months)
),
season AS (
    SELECT
        state,
        year,
        MAX(rain_mm) FILTER (WHERE month = 6) AS jun_rain_mm,
        MAX(rain_mm) FILTER (WHERE month = 7) AS jul_rain_mm,
        MAX(rain_mm) FILTER (WHERE month = 8) AS aug_rain_mm,
        MAX(rain_mm) FILTER (WHERE month = 9) AS sep_rain_mm,
        COUNT(rain_mm)                         AS months_observed,
        CASE WHEN COUNT(rain_mm) = (SELECT COUNT(*) FROM clean.ref_monsoon_months)
             THEN SUM(rain_mm) END             AS monsoon_rain_mm,
        SUM(normal_mm)                         AS monsoon_normal_mm,
        ANY_VALUE(source)                      AS source,
        BOOL_OR(low_confidence)                AS rain_low_confidence
    FROM monthly
    GROUP BY state, year
)
SELECT
    s.*,
    ROUND(100.0 * (s.monsoon_rain_mm / NULLIF(s.monsoon_normal_mm, 0) - 1), 2) AS monsoon_departure_pct,
    c.category AS imd_category
FROM season s
LEFT JOIN clean.ref_rain_category c
  ON 100.0 * (s.monsoon_rain_mm / NULLIF(s.monsoon_normal_mm, 0) - 1) >= c.min_pct
 AND 100.0 * (s.monsoon_rain_mm / NULLIF(s.monsoon_normal_mm, 0) - 1) <  c.max_pct;

-- 2. Annual rainfall per state-year (only complete years).
CREATE OR REPLACE TABLE analytics.state_annual_rain AS
SELECT
    state,
    year,
    CASE WHEN COUNT(rain_mm) = 12 THEN SUM(rain_mm) END AS annual_rain_mm,
    SUM(normal_mm)                                      AS annual_normal_mm,
    COUNT(rain_mm)                                      AS months_observed
FROM clean.rain_state_monthly
GROUP BY state, year;

-- 3. State x kharif crop x year: area-weighted yield joined to that year's monsoon.
--    Yield = sum(production) / sum(area) over districts with a valid yield, so large
--    districts count more (a plain mean of district yields would overweight tiny districts).
CREATE OR REPLACE TABLE analytics.state_crop_year AS
WITH crop AS (
    SELECT
        state,
        crop,
        crop_year,
        SUM(area_ha)                                                   AS area_ha,
        SUM(production_t)                                              AS production_t,
        SUM(production_t) FILTER (WHERE yield_t_ha IS NOT NULL)
          / NULLIF(SUM(area_ha) FILTER (WHERE yield_t_ha IS NOT NULL), 0) AS yield_t_ha,
        SUM(area_ha) FILTER (WHERE yield_t_ha IS NOT NULL) / NULLIF(SUM(area_ha), 0) AS valid_area_share,
        COUNT(DISTINCT district_code)                                  AS n_districts,
        COUNT(*) FILTER (WHERE yield_outlier)                          AS n_outlier_rows
    FROM clean.crop_production
    WHERE is_monsoon_season AND is_kharif_focus_crop
    GROUP BY state, crop, crop_year
)
, flagged AS (
    -- Order-of-magnitude check of yield against the state-crop series median: catches unit
    -- slips in production OR area (both distort yield), not weather shocks. Area alone is
    -- not tested: minor crops genuinely expand/contract by 10x over 25 years.
    SELECT
        *,
        COALESCE(ABS(LOG10(yield_t_ha / NULLIF(MEDIAN(yield_t_ha) OVER w, 0))), 0)
          >= (SELECT value FROM clean.ref_params WHERE key = 'unit_error_log10_ratio')
          AS unit_suspect
    FROM crop
    WINDOW w AS (PARTITION BY state, crop)
)
SELECT
    c.*,
    r.monsoon_rain_mm,
    r.monsoon_normal_mm,
    r.monsoon_departure_pct,
    r.imd_category,
    r.jun_rain_mm, r.jul_rain_mm, r.aug_rain_mm, r.sep_rain_mm,
    r.source AS rain_source,
    r.rain_low_confidence
FROM flagged c
LEFT JOIN analytics.state_monsoon_rain r
  ON r.state = c.state AND r.year = c.crop_year;

-- 4. Annual CPI inflation by state and sector, plus the rural-urban gap.
CREATE OR REPLACE TABLE analytics.state_cpi_annual AS
WITH annual AS (
    SELECT state, year, sector,
           AVG(inflation_pct) AS inflation_pct,
           AVG(cpi_index)     AS cpi_index,
           COUNT(inflation_pct) AS months_with_inflation
    FROM clean.cpi_state_monthly
    GROUP BY state, year, sector
)
SELECT
    state,
    year,
    MAX(inflation_pct) FILTER (WHERE sector = 'rural')    AS rural_inflation_pct,
    MAX(inflation_pct) FILTER (WHERE sector = 'urban')    AS urban_inflation_pct,
    MAX(inflation_pct) FILTER (WHERE sector = 'combined') AS combined_inflation_pct,
    MAX(inflation_pct) FILTER (WHERE sector = 'rural')
      - MAX(inflation_pct) FILTER (WHERE sector = 'urban') AS rural_minus_urban_pp,
    MIN(months_with_inflation)                             AS min_months_observed
FROM annual
GROUP BY state, year;

-- 5. National production totals per crop-year (for reconciliation with published figures).
CREATE OR REPLACE TABLE analytics.national_crop_totals AS
SELECT crop, crop_year,
       SUM(area_ha)      AS area_ha,
       SUM(production_t) AS production_t,
       SUM(production_t) / NULLIF(SUM(area_ha), 0) AS yield_t_ha
FROM clean.crop_production
GROUP BY crop, crop_year;
