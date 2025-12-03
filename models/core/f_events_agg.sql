-- models/core/f_events_agg.sql
--
-- Daily event aggregation fact.

SELECT
    event_date,
    user_id,
    event_name,
    COUNT(*) AS event_count
FROM {{ ref('stg_raw_events') }}
GROUP BY
    event_date,
    user_id,
    event_name
