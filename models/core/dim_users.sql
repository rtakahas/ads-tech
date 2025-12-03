-- models/core/dim_users.sql
-- Simple user dimension.
-- One row per user_id, using the latest
-- seen attributes (platform, country, etc.).

WITH user_rows AS (
    SELECT
        user_id,
        platform,
        country,
        continent,
        sub_continent,
        event_ts,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY event_ts DESC
        ) AS rn
    FROM {{ ref('stg_raw_events') }}
)

SELECT
    user_id,
    platform,
    country,
    continent,
    sub_continent
FROM user_rows
WHERE rn = 1

