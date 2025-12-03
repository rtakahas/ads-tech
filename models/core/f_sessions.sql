-- models/core/f_sessions.sql
--
-- Session-level fact table for BigQuery.
-- One row per (user_id, session_number), using a 30-minute inactivity rule.

WITH events_with_session_number AS (
    {{ sessionize_events(ref('stg_raw_events'), gap_minutes=30) }}
)

SELECT
    -- Surrogate key for the session: hex-encoded MD5 hash
    TO_HEX(
      MD5(CONCAT(user_id, '-', CAST(session_number AS STRING)))
    ) AS session_id,
    user_id,

    -- Session start / end and duration in seconds.
    MIN(event_ts) AS session_start_ts,
    MAX(event_ts) AS session_end_ts,
    TIMESTAMP_DIFF(MAX(event_ts), MIN(event_ts), SECOND) AS session_duration_seconds,

    -- Simple counts of events inside the session.
    COUNT(*) AS event_count,
    COUNTIF(event_name = 'ad_show_attempt') AS ad_show_attempts,
    COUNTIF(event_name = 'ad_impression')   AS ad_impressions,
    COUNTIF(event_name = 'level_start')     AS level_start_count,
    COUNTIF(event_name = 'level_end')       AS level_end_count

FROM events_with_session_number
GROUP BY
    user_id,
    session_number

