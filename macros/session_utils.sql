-- macros/session_utils.sql
--
-- Helper macro to "sessionize" events using a gap-in-minutes rule.
-- BigQuery-compatible implementation.

{% macro sessionize_events(stg_relation, gap_minutes=30) %}

    WITH events AS (
        -- Start from the cleaned staging table.
        SELECT
            user_id,
            event_ts,
            event_date,
            event_name,
            platform,
            country,
            continent,
            sub_continent,
            unique_id
        FROM {{ stg_relation }}
    ),

    events_with_lag AS (
        -- For each event, look at the previous event timestamp for the same user.
        SELECT
            *,
            LAG(event_ts) OVER (
                PARTITION BY user_id
                ORDER BY event_ts
            ) AS prev_event_ts
        FROM events
    ),

    events_with_flags AS (
        -- Mark the start of a new session when:
        --   * prev_event_ts IS NULL (first event for that user), OR
        --   * the gap to the previous event is > gap_minutes.
        SELECT
            *,
            CASE
                WHEN prev_event_ts IS NULL
                  OR TIMESTAMP_DIFF(event_ts, prev_event_ts, MINUTE) > {{ gap_minutes }}
                THEN 1
                ELSE 0
            END AS new_session_flag
        FROM events_with_lag
    ),

    events_with_session_number AS (
        -- Turn new_session_flag into a running session_number per user.
        SELECT
            *,
            SUM(new_session_flag) OVER (
                PARTITION BY user_id
                ORDER BY event_ts
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS session_number
        FROM events_with_flags
    )

    SELECT *
    FROM events_with_session_number

{% endmacro %}

