-- models/staging/stg_raw_events.sql
--
-- Staging model on top of dbt.raw_events (BigQuery).
-- Keep the same grain (one row per raw event),
-- but cast dates, timestamps, and numeric fields to the correct SQL types.

WITH raw AS (
    SELECT
        unique_id,
        -- 20240701 (integer) → DATE '2024-07-01'
        PARSE_DATE('%Y%m%d', CAST(event_date AS STRING)) AS event_date,
        -- Assume event_ts is either STRING or already TIMESTAMP-compatible
        TIMESTAMP(event_ts) AS event_ts,
        event_name,
        user_id,
        platform,
        country,
        continent,
        sub_continent,
        key,
        string_value,
        int_value,
        double_value
    FROM {{ source('dbt', 'raw_events') }}
)

SELECT
    *
FROM raw

