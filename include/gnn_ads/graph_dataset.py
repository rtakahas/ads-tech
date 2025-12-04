# include/gnn_ads/graph_dataset.py

from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from sklearn.model_selection import train_test_split


def _make_numeric_features(
    df: pd.DataFrame,
    id_col: str,
    id_list: list[str],
) -> np.ndarray:
    """
    Helper:
      - drops duplicate IDs
      - sets index to id_col
      - one-hot encodes non-numeric columns
      - reindexes to id_list
      - returns a numeric numpy array (float32)
    """
    feat_cols = [c for c in df.columns if c != id_col]

    # One row per ID
    feats = (
        df[[id_col] + feat_cols]
        .drop_duplicates(id_col)
        .set_index(id_col)
    )

    # One-hot encode any non-numeric columns
    non_numeric = [
        c for c in feats.columns
        if not pd.api.types.is_numeric_dtype(feats[c])
    ]
    if non_numeric:
        feats = pd.get_dummies(feats, columns=non_numeric, dummy_na=False)

    # Reindex so rows are aligned with id_list
    feats = feats.reindex(id_list)

    # Fill NaNs (e.g., IDs that had no row in df) and convert to float32
    arr = feats.fillna(0.0).to_numpy(dtype=np.float32)
    return arr


def build_hetero_graph(
    player_df: pd.DataFrame,
    creative_df: pd.DataFrame,
    edge_df: pd.DataFrame,
) -> Tuple[HeteroData, Dict[str, Any]]:
    """
    Build a heterogeneous graph:

      Node types:
        - 'player'
        - 'creative'

      Edge type:
        - ('player', 'viewed', 'creative')

    Expected columns:

      player_df:
        - player_id
        - numeric or categorical feature columns

      creative_df:
        - creative_id
        - numeric or categorical feature columns

      edge_df:
        - player_id
        - creative_id
        - label
        - feat_edge_session_duration
        - feat_edge_ad_show_attempts
    """

    print(
        f"[GRAPH] Building hetero graph with "
        f"{player_df.shape[0]} players, {creative_df.shape[0]} creatives, {edge_df.shape[0]} edges"
    )

    # --- Copy & normalise IDs to string ---------------------------------------
    player_df = player_df.copy()
    creative_df = creative_df.copy()
    edge_df = edge_df.copy()

    player_df["player_id"] = player_df["player_id"].astype(str)
    creative_df["creative_id"] = creative_df["creative_id"].astype(str)
    edge_df["player_id"] = edge_df["player_id"].astype(str)
    edge_df["creative_id"] = edge_df["creative_id"].astype(str)

    # Ensure label is numeric
    edge_df["label"] = pd.to_numeric(edge_df["label"], errors="coerce")

    # --- Unique IDs and ID -> index maps --------------------------------------
    player_ids = sorted(player_df["player_id"].unique().tolist())
    creative_ids = sorted(creative_df["creative_id"].unique().tolist())

    player_id_to_idx = {pid: i for i, pid in enumerate(player_ids)}
    creative_id_to_idx = {cid: i for i, cid in enumerate(creative_ids)}

    # Also store reverse maps for hybrid & recommenders
    idx2player_id = {i: pid for i, pid in enumerate(player_ids)}
    idx2creative_id = {i: cid for i, cid in enumerate(creative_ids)}

    num_players = len(player_ids)
    num_creatives = len(creative_ids)

    # --- Player feature matrix (one row per player in player_ids order) -------
    player_arr = _make_numeric_features(
        df=player_df,
        id_col="player_id",
        id_list=player_ids,
    )
    player_x = torch.tensor(player_arr, dtype=torch.float32)

    # --- Creative feature matrix ----------------------------------------------
    creative_arr = _make_numeric_features(
        df=creative_df,
        id_col="creative_id",
        id_list=creative_ids,
    )
    creative_x = torch.tensor(creative_arr, dtype=torch.float32)

    # --- Edges -----------------------------------------------------------------
    edge_df = edge_df[
        [
            "player_id",
            "creative_id",
            "label",
            "feat_edge_session_duration",
            "feat_edge_ad_show_attempts",
        ]
    ].copy()

    src_idx = edge_df["player_id"].map(player_id_to_idx)
    dst_idx = edge_df["creative_id"].map(creative_id_to_idx)
    labels = edge_df["label"]

    # keep only edges where IDs exist and label is not NaN
    mask = src_idx.notna() & dst_idx.notna() & labels.notna()
    if not mask.any():
        raise ValueError("[GRAPH] No valid edges after filtering for IDs + non-NaN labels.")

    edge_df = edge_df[mask].reset_index(drop=True)
    src_idx = src_idx[mask].astype(int)
    dst_idx = dst_idx[mask].astype(int)
    labels = labels[mask]

    edge_index = torch.tensor(
        np.vstack([src_idx.to_numpy(), dst_idx.to_numpy()]),
        dtype=torch.long,
    )

    edge_feat = edge_df[
        ["feat_edge_session_duration", "feat_edge_ad_show_attempts"]
    ].fillna(0.0).to_numpy(dtype=np.float32)
    edge_attr = torch.tensor(edge_feat, dtype=torch.float32)

    # Edge labels (session_ctr) as 1D float tensor
    y = torch.tensor(labels.to_numpy(dtype=np.float32), dtype=torch.float32)

    num_edges = edge_index.shape[1]

    # --- Train / val split on edges -------------------------------------------
    all_indices = np.arange(num_edges)
    # Keep in sync with TEST_SIZE=0.2, RANDOM_STATE=42 in config.py
    train_idx, val_idx = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )

    print(
        f"[GRAPH] Graph ready: player_x={player_x.shape}, "
        f"creative_x={creative_x.shape}, edges={num_edges}"
    )
    print(f"[GRAPH] Train edges={len(train_idx)}, Val edges={len(val_idx)}")

    # --- Build HeteroData -----------------------------------------------------
    data = HeteroData()
    data["player"].x = player_x
    data["creative"].x = creative_x
    data["player", "viewed", "creative"].edge_index = edge_index
    data["player", "viewed", "creative"].edge_attr = edge_attr
    data["player", "viewed", "creative"].y = y

    metadata: Dict[str, Any] = {
        "num_players": num_players,
        "num_creatives": num_creatives,
        "num_edges": num_edges,
        "player_ids": player_ids,
        "creative_ids": creative_ids,
        "player_id_to_idx": player_id_to_idx,
        "creative_id_to_idx": creative_id_to_idx,
        "idx2player_id": idx2player_id,
        "idx2creative_id": idx2creative_id,
        # edge train/val split as numpy arrays
        "train_idx": train_idx,
        "val_idx": val_idx,
    }

    return data, metadata
