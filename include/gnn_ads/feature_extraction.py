# include/gnn_ads/feature_extraction.py

import pandas as pd
from .bq_client import run_query
from .config import TABLE_STG_EVENTS, TABLE_F_SESSIONS, TABLE_DIM_USERS

def fetch_sessions() -> pd.DataFrame:
    sql = f"""
    SELECT *
    FROM {TABLE_F_SESSIONS}
    """
    return run_query(sql)

def fetch_users() -> pd.DataFrame:
    sql = f"""
    SELECT *
    FROM {TABLE_DIM_USERS}
    """
    return run_query(sql)

def fetch_ad_impressions() -> pd.DataFrame:
    sql = f"""
    SELECT
        user_id,
        event_ts,
        event_date,
        key,
        string_value,
        int_value,
        double_value,
        -- you can add more parsed fields:
        -- e.g. level_id, ad_network, ad_unit_id, etc.
    FROM {TABLE_STG_EVENTS}
    WHERE event_name = 'ad_impression'
    """
    return run_query(sql)

def build_player_features(sessions_df, users_df) -> pd.DataFrame:
    # Group by user_id, build aggregated session stats and join with dim_users
    # returns df with one row per player and numerical features
    ...

def build_creative_features(ad_df) -> pd.DataFrame:
    # Derive creative_id from key/string_value and compute stats per creative
    ...

def build_level_features(events_df) -> pd.DataFrame:
    # Parse level_id and aggregate performance by level
    ...

def build_edge_table(ad_df, sessions_df) -> pd.DataFrame:
    # For each ad impression, attach:
    # - player_id
    # - creative_id
    # - level_id (if available)
    # - label: e.g. revenue or 1 (click) / 0 (no click)
    ...

