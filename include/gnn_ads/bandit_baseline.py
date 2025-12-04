# include/gnn_ads/bandit_baseline.py

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


def compute_creative_ctr(edge_df: pd.DataFrame) -> pd.DataFrame:
    """
    Non-contextual bandit baseline: estimate global CTR per creative.
    """
    df = (
        edge_df.groupby("creative_id")
        .agg(
            total_impressions=("session_ctr", "count"),
            mean_session_ctr=("session_ctr", "mean"),
        )
        .reset_index()
    )
    return df


def evaluate_ctr_regression(
    edge_df: pd.DataFrame,
    creative_stats: pd.DataFrame,
) -> Tuple[float, float]:
    """
    Offline evaluation: treat global CTR as prediction for each edge,
    and compute MSE / R² vs session_ctr labels.
    """
    stats_map = dict(
        zip(creative_stats["creative_id"], creative_stats["mean_session_ctr"])
    )
    y_true = edge_df["session_ctr"].to_numpy(dtype="float32")
    y_pred = np.array(
        [stats_map.get(cid, np.mean(y_true)) for cid in edge_df["creative_id"]],
        dtype="float32",
    )

    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, r2

