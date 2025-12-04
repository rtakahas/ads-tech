# include/gnn_ads/feature_extraction.py

from __future__ import annotations

from typing import Tuple

import pandas as pd

from .bq_client import run_query
from .config import (
    TABLE_F_SESSIONS,
    TABLE_DIM_USERS,
    TABLE_STG_EVENTS,
    MAX_EDGES,
)


def load_player_df() -> pd.DataFrame:
    """
    Build player-level features from f_sessions + dim_users.

    We do NOT assume any session_id column.
    We only use columns that are definitely present:
      - user_id
      - session_duration_seconds
      - event_count
      - ad_impressions
      - ad_show_attempts
      - level_start_count
      - level_end_count
    plus platform/continent from dim_users.
    """

    sql = f"""
    WITH sessions AS (
      SELECT
        user_id,
        AVG(session_duration_seconds) AS mean_session_duration,
        AVG(event_count)              AS mean_event_count,
        AVG(ad_impressions)           AS mean_ad_impressions,
        AVG(ad_show_attempts)         AS mean_ad_show_attempts,
        COUNT(*)                      AS n_sessions,
        SAFE_DIVIDE(
          SUM(ad_impressions),
          NULLIF(SUM(ad_show_attempts), 0)
        ) AS user_ctr
      FROM `{TABLE_F_SESSIONS}`
      GROUP BY user_id
    ),
    users AS (
      SELECT
        user_id,
        ANY_VALUE(platform)  AS platform,
        ANY_VALUE(country)   AS country,
        ANY_VALUE(continent) AS continent,
        ANY_VALUE(sub_continent) AS sub_continent
      FROM `{TABLE_DIM_USERS}`
      GROUP BY user_id
    )
    SELECT
      s.user_id AS player_id,
      s.mean_session_duration,
      s.mean_event_count,
      s.mean_ad_impressions,
      s.mean_ad_show_attempts,
      s.n_sessions,
      s.user_ctr,
      u.platform,
      u.country,
      u.continent,
      u.sub_continent
    FROM sessions s
    LEFT JOIN users u
      ON s.user_id = u.user_id
    """

    print("[FE] Running player-level aggregation query...")
    df = run_query(sql)
    print(f"[FE] Loaded player_df with shape {df.shape}")
    return df


def load_creative_and_edge_df(
    max_edges: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build:
      - creative_df: one row per creative_id
      - edge_df: one row per (player_id, creative_id) interaction

    IMPORTANT:
      * No use of session_id.
      * Only relies on stg_raw_events + f_sessions columns that we know exist.

    Design:
      - Use stg_raw_events to extract ad_impression events and their creative_id.
      - Aggregate over those events to get creative-level stats.
      - Use f_sessions to compute player-level CTR and average session stats.
      - Attach those player-level stats as edge features and the label.

    Labels:
      label = user_ctr  (average session CTR for that player across sessions)

    Edge features:
      feat_edge_session_duration  = player's mean_session_duration
      feat_edge_ad_show_attempts  = player's mean_session_ad_show_attempts
    """

    # --- 1) Creative-level features ---
    creative_sql = f"""
    WITH ad_impressions AS (
      SELECT
        user_id,
        SAFE_CAST(string_value AS STRING) AS creative_id
      FROM `{TABLE_STG_EVENTS}`
      WHERE event_name = 'ad_impression'
        AND string_value IS NOT NULL
    ),
    player_stats AS (
      SELECT
        user_id,
        AVG(session_duration_seconds) AS mean_session_duration,
        SAFE_DIVIDE(
          SUM(ad_impressions),
          NULLIF(SUM(ad_show_attempts), 0)
        ) AS user_ctr
      FROM `{TABLE_F_SESSIONS}`
      GROUP BY user_id
    )
    SELECT
      ai.creative_id,
      COUNT(*) AS total_impressions,
      COUNT(DISTINCT ai.user_id) AS num_players,
      AVG(ps.user_ctr) AS mean_session_ctr,
      AVG(ps.mean_session_duration) AS mean_session_duration
    FROM ad_impressions ai
    LEFT JOIN player_stats ps
      ON ai.user_id = ps.user_id
    GROUP BY creative_id
    """

    print("[FE] Running creative-level aggregation query...")
    creative_df = run_query(creative_sql)
    print(f"[FE] Loaded creative_df with shape {creative_df.shape}")

    # --- 2) Edge-level features + labels ---
    edges_sql = f"""
    WITH ad_impressions AS (
      SELECT
        user_id,
        SAFE_CAST(string_value AS STRING) AS creative_id
      FROM `{TABLE_STG_EVENTS}`
      WHERE event_name = 'ad_impression'
        AND string_value IS NOT NULL
    ),
    player_stats AS (
      SELECT
        user_id,
        AVG(session_duration_seconds) AS mean_session_duration,
        SAFE_DIVIDE(
          SUM(ad_impressions),
          NULLIF(SUM(ad_show_attempts), 0)
        ) AS user_ctr,
        AVG(ad_show_attempts) AS mean_session_ad_show_attempts
      FROM `{TABLE_F_SESSIONS}`
      GROUP BY user_id
    )
    SELECT
      ai.user_id AS player_id,
      ai.creative_id,
      ps.user_ctr AS label,
      ps.mean_session_duration       AS feat_edge_session_duration,
      ps.mean_session_ad_show_attempts AS feat_edge_ad_show_attempts
    FROM ad_impressions ai
    LEFT JOIN player_stats ps
      ON ai.user_id = ps.user_id
    WHERE ai.creative_id IS NOT NULL
    """

    if max_edges is None:
        max_edges = MAX_EDGES

    if max_edges is not None:
        edges_sql += f"\nLIMIT {int(max_edges)}"

    print("[FE] Running edge-level query...")
    edge_df = run_query(edges_sql)
    print(f"[FE] Loaded edge_df with shape {edge_df.shape}")

    return creative_df, edge_df


def load_player_creative_edge_frames(
    max_edges: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience wrapper used by train_gnn.py:

      player_df, creative_df, edge_df = load_player_creative_edge_frames()
    """
    player_df = load_player_df()
    creative_df, edge_df = load_creative_and_edge_df(max_edges=max_edges)

    # Optional sanity logs
    print("[FE] DataFrames ready:")
    print("    player_df:", player_df.shape)
    print("    creative_df:", creative_df.shape)
    print("    edge_df:", edge_df.shape)

    return player_df, creative_df, edge_df

