# include/gnn_ads/recommend_ads.py

import argparse
import json
import os
import pickle
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import torch

from .config import MODEL_DIR_GNN, MODEL_DIR_MAB, MODEL_DIR_HYBRID
from .feature_extraction import load_player_creative_edge_frames
from .graph_dataset import build_hetero_graph
from .models import GNNRecommender


# ---------------------------------------------------------------------
# Helpers: load GNN model
# ---------------------------------------------------------------------


def _load_gnn_model(data) -> torch.nn.Module:
    """
    Load GNNRecommender with the correct input dimensions
    given the current graph 'data' and hyperparameters in hparams.json.
    """
    hparam_path = os.path.join(MODEL_DIR_GNN, "hparams.json")
    with open(hparam_path, "r") as f:
        hparams = json.load(f)

    in_channels_dict = {
        "player": data["player"].x.shape[1],
        "creative": data["creative"].x.shape[1],
    }
    edge_feat_dim = data["player", "viewed", "creative"].edge_attr.shape[1]

    model = GNNRecommender(
        in_channels_dict=in_channels_dict,
        edge_feat_dim=edge_feat_dim,
        hidden_dim=hparams["hidden_dim"],
        num_layers=hparams["num_layers"],
    )

    model_path = os.path.join(MODEL_DIR_GNN, "ads_gnn.pt")
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


# ---------------------------------------------------------------------
# Helpers: load MAB stats
# ---------------------------------------------------------------------


def _load_mab_stats() -> Tuple[pd.DataFrame, float]:
    """
    Load MAB creative CTR statistics from ads_mab.pkl.

    The pickle is expected to be:
      {
        "creative_stats": <pd.DataFrame>,
        "global_mean": <float>
      }
    or directly a DataFrame.
    """
    mab_path = os.path.join(MODEL_DIR_MAB, "ads_mab.pkl")
    if not os.path.exists(mab_path):
        raise FileNotFoundError(f"MAB pickle not found at {mab_path}")

    with open(mab_path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, dict) and "creative_stats" in obj:
        creative_stats = obj["creative_stats"]
        if not isinstance(creative_stats, pd.DataFrame):
            creative_stats = pd.DataFrame(creative_stats)
        global_mean = float(
            obj.get(
                "global_mean",
                creative_stats["mean_session_ctr"].mean(),
            )
        )
    elif isinstance(obj, pd.DataFrame):
        creative_stats = obj
        global_mean = float(creative_stats["mean_session_ctr"].mean())
    else:
        raise ValueError(
            f"Unrecognised MAB pickle format in {mab_path}. "
            f"Expected dict with 'creative_stats' or a DataFrame."
        )

    return creative_stats, global_mean


def _load_best_alpha() -> float:
    """
    Load best alpha (weight for GNN in hybrid score = alpha*GNN + (1-alpha)*MAB)
    from hybrid_models/ads_hybrid_summary.json.

    Falls back to 0.5 if the file or key is missing.
    """
    summary_path = os.path.join(MODEL_DIR_HYBRID, "ads_hybrid_summary.json")
    if not os.path.exists(summary_path):
        print(
            "[REC][HYBRID] WARNING: hybrid summary not found. "
            "Falling back to alpha=0.5."
        )
        return 0.5

    with open(summary_path, "r") as f:
        summary = json.load(f)

    alpha = summary.get("best_alpha", summary.get("best_lambda", None))
    if alpha is None:
        print(
            "[REC][HYBRID] WARNING: No 'best_alpha'/'best_lambda' "
            "in hybrid summary. Falling back to alpha=0.5."
        )
        return 0.5

    alpha = float(alpha)
    print(f"[REC][HYBRID] Using alpha={alpha:.3f} (GNN weight).")
    return alpha


# ---------------------------------------------------------------------
# GNN recommendation
# ---------------------------------------------------------------------


def recommend_gnn(player_id: str, top_k: int = 10) -> pd.DataFrame:
    """
    Personalised recommendation using only the GNN.
    """
    print("[REC][GNN] Loading data & building graph...")
    player_df, creative_df, edge_df = load_player_creative_edge_frames()
    data, metadata = build_hetero_graph(player_df, creative_df, edge_df)
    model = _load_gnn_model(data)

    pid2idx: Dict[str, int] = metadata["player_id_to_idx"]
    cid2idx: Dict[str, int] = metadata["creative_id_to_idx"]
    creative_ids = metadata["creative_ids"]

    if player_id not in pid2idx:
        raise ValueError(f"Player {player_id} not found in training graph.")

    player_idx = pid2idx[player_id]

    device = "cpu"
    data = data.to(device)

    with torch.no_grad():
        x_dict = data.x_dict
        edge_index_dict = data.edge_index_dict
        out_dict = model(x_dict, edge_index_dict)

        edge_index = data["player", "viewed", "creative"].edge_index
        edge_attr = data["player", "viewed", "creative"].edge_attr

        preds_all = (
            model.decode(
                out_dict["player"],
                out_dict["creative"],
                edge_index,
                edge_attr,
            )
            .detach()
            .cpu()
            .numpy()
        )

    edge_player_idx = edge_index[0].cpu().numpy()
    edge_creative_idx = edge_index[1].cpu().numpy()

    mask = edge_player_idx == player_idx
    if not np.any(mask):
        raise ValueError(
            f"No edges for player {player_id} in sampled data; "
            f"try increasing MAX_EDGES or use MAB/hybrid."
        )

    preds = preds_all[mask]
    creatives_idx = edge_creative_idx[mask]

    # Aggregate prediction per creative
    score_sum: Dict[int, float] = {}
    count: Dict[int, int] = {}

    for c_idx, p in zip(creatives_idx, preds):
        c_idx = int(c_idx)
        score_sum[c_idx] = score_sum.get(c_idx, 0.0) + float(p)
        count[c_idx] = count.get(c_idx, 0) + 1

    rows = []
    for c_idx, s in score_sum.items():
        avg = s / count[c_idx]
        cid = creative_ids[c_idx]
        rows.append({"creative_idx": c_idx, "creative_id": cid, "score": avg})

    df = pd.DataFrame(rows).sort_values("score", ascending=False).head(top_k)
    print(df[["creative_id", "score"]])
    return df


# ---------------------------------------------------------------------
# MAB-only recommendation
# ---------------------------------------------------------------------


def recommend_mab(top_k: int = 10) -> pd.DataFrame:
    """
    Non-personalised recommendation using only the MAB creative CTR stats.
    """
    creative_stats, global_mean = _load_mab_stats()
    _ = global_mean  # not used directly here, but returned for completeness

    df = (
        creative_stats.sort_values("mean_session_ctr", ascending=False)
        .head(top_k)
        .copy()
    )
    df = df.rename(columns={"mean_session_ctr": "score"})
    print(df[["creative_id", "score", "total_impressions"]])
    return df[["creative_id", "score", "total_impressions"]]


# ---------------------------------------------------------------------
# Hybrid recommendation: alpha * GNN + (1 - alpha) * MAB
# ---------------------------------------------------------------------


def recommend_hybrid(player_id: str, top_k: int = 10) -> pd.DataFrame:
    """
    Personalised hybrid recommender:
      score = alpha * GNN_score(player, creative) + (1 - alpha) * MAB_ctr(creative)
    """
    alpha = _load_best_alpha()

    print("[REC][Hybrid] Loading data & building graph...")
    player_df, creative_df, edge_df = load_player_creative_edge_frames()
    data, metadata = build_hetero_graph(player_df, creative_df, edge_df)
    model = _load_gnn_model(data)

    pid2idx: Dict[str, int] = metadata["player_id_to_idx"]
    creative_ids = metadata["creative_ids"]

    if player_id not in pid2idx:
        raise ValueError(f"Player {player_id} not found in graph.")

    player_idx = pid2idx[player_id]

    # Load MAB stats
    creative_stats, global_mean = _load_mab_stats()
    ctr_map = dict(
        zip(creative_stats["creative_id"], creative_stats["mean_session_ctr"])
    )

    device = "cpu"
    data = data.to(device)

    with torch.no_grad():
        x_dict = data.x_dict
        edge_index_dict = data.edge_index_dict
        out_dict = model(x_dict, edge_index_dict)

        edge_index = data["player", "viewed", "creative"].edge_index
        edge_attr = data["player", "viewed", "creative"].edge_attr

        preds_all = (
            model.decode(
                out_dict["player"],
                out_dict["creative"],
                edge_index,
                edge_attr,
            )
            .detach()
            .cpu()
            .numpy()
        )

    edge_player_idx = edge_index[0].cpu().numpy()
    edge_creative_idx = edge_index[1].cpu().numpy()

    mask = edge_player_idx == player_idx
    if not np.any(mask):
        raise ValueError(
            f"No edges for player {player_id} in sampled data; "
            f"try increasing MAX_EDGES or fall back to MAB-only."
        )

    preds_gnn = preds_all[mask]
    creatives_idx = edge_creative_idx[mask]

    score_sum: Dict[int, float] = {}
    count: Dict[int, int] = {}

    for c_idx, gnn_score in zip(creatives_idx, preds_gnn):
        c_idx = int(c_idx)
        cid = creative_ids[c_idx]
        ctr = float(ctr_map.get(cid, global_mean))

        hybrid_score = alpha * float(gnn_score) + (1.0 - alpha) * ctr

        score_sum[c_idx] = score_sum.get(c_idx, 0.0) + hybrid_score
        count[c_idx] = count.get(c_idx, 0) + 1

    rows = []
    for c_idx, s in score_sum.items():
        avg = s / count[c_idx]
        cid = creative_ids[c_idx]
        rows.append({"creative_idx": c_idx, "creative_id": cid, "score": avg})

    df = pd.DataFrame(rows).sort_values("score", ascending=False).head(top_k)
    print(df[["creative_id", "score"]])
    return df[["creative_id", "score"]]


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--player_id", type=str, help="Player ID for personalised modes")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["gnn", "mab", "hybrid"],
        default="gnn",
        help="Which model to use",
    )
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "gnn":
        if not args.player_id:
            raise ValueError("player_id is required for mode='gnn'")
        recommend_gnn(args.player_id, top_k=args.top_k)

    elif args.mode == "mab":
        recommend_mab(top_k=args.top_k)

    elif args.mode == "hybrid":
        if not args.player_id:
            raise ValueError("player_id is required for mode='hybrid'")
        recommend_hybrid(args.player_id, top_k=args.top_k)


if __name__ == "__main__":
    main()
