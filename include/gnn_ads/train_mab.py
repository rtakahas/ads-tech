# include/gnn_ads/train_mab.py

from __future__ import annotations

import json
import os
import pickle
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .config import MODEL_DIR_MAB, TEST_SIZE, RANDOM_STATE, MAX_EDGES
from .feature_extraction import load_player_creative_edge_frames


def _compute_creative_stats(edge_df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """Aggregate edge_df into creative-level stats and a global mean."""
    df = edge_df.copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["label"])
    dropped = before - len(df)
    print(f"[MAB] Dropped {dropped} edges with NaN label for stats.")

    creative_stats = (
        df.groupby("creative_id")["label"]
        .agg(total_impressions="size", mean_session_ctr="mean")
        .reset_index()
    )
    global_mean = float(df["label"].mean())

    print(
        f"[MAB] Computed stats for {len(creative_stats)} creatives, "
        f"global_mean={global_mean:.6f}"
    )
    return creative_stats, global_mean


def main():
    print("[MAB] ==== Start train_mab.main() ====")
    print(f"[MAB] TEST_SIZE={TEST_SIZE}, RANDOM_STATE={RANDOM_STATE}, MAX_EDGES={MAX_EDGES}")

    # Only need edges for the MAB baseline
    _, _, edge_df = load_player_creative_edge_frames(max_edges=MAX_EDGES)
    print(f"[MAB] Loaded edge_df with shape {edge_df.shape}")

    creative_stats, global_mean = _compute_creative_stats(edge_df)

    # Evaluation on a simple hold-out split (edge-level)
    df = edge_df.copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])

    train_df, val_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
    )

    ctr_map = dict(
        zip(creative_stats["creative_id"], creative_stats["mean_session_ctr"])
    )

    def _predict(df_part: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, row in df_part.iterrows():
            cid = row["creative_id"]
            preds.append(ctr_map.get(cid, global_mean))
        return np.asarray(preds, dtype=float)

    y_train = train_df["label"].to_numpy(dtype=float)
    y_train_pred = _predict(train_df)

    y_val = val_df["label"].to_numpy(dtype=float)
    y_val_pred = _predict(val_df)

    train_mse = mean_squared_error(y_train, y_train_pred)
    train_rmse = float(np.sqrt(train_mse))
    train_r2 = r2_score(y_train, y_train_pred)

    val_mse = mean_squared_error(y_val, y_val_pred)
    val_rmse = float(np.sqrt(val_mse))
    val_r2 = r2_score(y_val, y_val_pred)

    print(f"[MAB] Train RMSE={train_rmse:.6f}  R^2={train_r2:.6f}")
    print(f"[MAB] Val   RMSE={val_rmse:.6f}  R^2={val_r2:.6f}")

    os.makedirs(MODEL_DIR_MAB, exist_ok=True)

    model_path = os.path.join(MODEL_DIR_MAB, "ads_mab.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "creative_stats": creative_stats,
                "global_mean": global_mean,
            },
            f,
        )
    print(f"[MAB] Saved MAB model to {model_path}")

    metrics = {
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "global_mean": global_mean,
        "num_creatives": int(len(creative_stats)),
        "num_edges": int(len(df)),
    }
    metrics_path = os.path.join(MODEL_DIR_MAB, "ads_mab_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[MAB] Saved MAB metrics to {metrics_path}")

    print("[MAB] ==== End train_mab.main() ====")


if __name__ == "__main__":
    main()
