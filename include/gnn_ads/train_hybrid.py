# include/gnn_ads/train_hybrid.py

from __future__ import annotations

import json
import os
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import mean_squared_error, r2_score

from .feature_extraction import load_player_creative_edge_frames
from .graph_dataset import build_hetero_graph
from .models import GNNRecommender
from .config import MAX_EDGES, TEST_SIZE, RANDOM_STATE

# Where to save hybrid metrics / config locally
HYBRID_DIR = os.getenv("ADS_HYBRID_MODEL_DIR", "hybrid_models")
os.makedirs(HYBRID_DIR, exist_ok=True)


def _train_simple_gnn(
    data,
    metadata: Dict[str, Any],
    hidden_dim: int = 32,
    num_layers: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 20,
) -> Tuple[torch.nn.Module, np.ndarray, np.ndarray]:
    """
    Simple GNN training loop (actually a two-tower MLP over player/creative nodes
    + edge-level MLP; see models.py) using the train/val edge split from metadata.

    Returns:
      model, y_gnn_val (np.ndarray), y_true_val (np.ndarray)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[HYBRID][GNN] Using device: {device}")

    x_player = data["player"].x.to(device)
    x_creative = data["creative"].x.to(device)

    edge_index = data["player", "viewed", "creative"].edge_index.to(device)
    edge_attr = data["player", "viewed", "creative"].edge_attr.to(device)
    y_all = data["player", "viewed", "creative"].y.to(device)

    train_idx = torch.from_numpy(metadata["train_idx"]).long().to(device)
    val_idx = torch.from_numpy(metadata["val_idx"]).long().to(device)

    in_channels_dict = {
        "player": x_player.size(1),
        "creative": x_creative.size(1),
    }
    edge_feat_dim = edge_attr.size(1)

    print(f"[HYBRID][GNN] in_channels_dict={in_channels_dict}, edge_feat_dim={edge_feat_dim}")
    print(f"[HYBRID][GNN] num_edges={edge_index.size(1)} train={train_idx.numel()} val={val_idx.numel()}")

    model = GNNRecommender(
        in_channels_dict=in_channels_dict,
        edge_feat_dim=edge_feat_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    x_dict = {"player": x_player, "creative": x_creative}
    edge_index_dict = {("player", "viewed", "creative"): edge_index}

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()

        emb_dict = model(x_dict, edge_index_dict)
        y_pred_train = model.decode(
            emb_dict["player"],
            emb_dict["creative"],
            edge_index[:, train_idx],
            edge_attr[train_idx],
        )
        y_train = y_all[train_idx]

        loss = loss_fn(y_pred_train, y_train)
        loss.backward()
        opt.step()

        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                emb_dict = model(x_dict, edge_index_dict)
                y_pred_val = model.decode(
                    emb_dict["player"],
                    emb_dict["creative"],
                    edge_index[:, val_idx],
                    edge_attr[val_idx],
                )
                y_val = y_all[val_idx]

                mse = mean_squared_error(
                    y_val.detach().cpu().numpy(),
                    y_pred_val.detach().cpu().numpy(),
                )
                rmse = np.sqrt(mse)
                r2 = r2_score(
                    y_val.detach().cpu().numpy(),
                    y_pred_val.detach().cpu().numpy(),
                )

            print(
                f"[HYBRID][GNN] epoch={epoch:03d} "
                f"train_loss={loss.item():.6f} "
                f"val_rmse={rmse:.6f} val_r2={r2:.6f}"
            )

    # Final val predictions
    model.eval()
    with torch.no_grad():
        emb_dict = model(x_dict, edge_index_dict)
        y_pred_val = model.decode(
            emb_dict["player"],
            emb_dict["creative"],
            edge_index[:, val_idx],
            edge_attr[val_idx],
        )
        y_val = y_all[val_idx]

    y_gnn_val = y_pred_val.detach().cpu().numpy()
    y_true_val = y_val.detach().cpu().numpy()

    return model, y_gnn_val, y_true_val


def _compute_mab_predictions_for_val(
    edge_df,
    metadata: Dict[str, Any],
    data,
) -> np.ndarray:
    """
    Build a non-contextual MAB baseline (mean label per creative),
    then generate predictions for the validation edges.

    We robustly handle NaNs in labels:
      - Drop NaN labels for computing per-creative means.
      - Use global_mean as a fallback for creatives with no valid labels.
      - Final guard: replace any remaining NaNs in y_mab_val with global_mean.
    """
    from collections import defaultdict

    # 1) Clean labels: coerce to float, drop NaNs for stats
    labels_series = pd.to_numeric(edge_df["label"], errors="coerce")
    n_total = len(labels_series)
    mask = labels_series.notna()

    if mask.sum() < n_total:
        print(
            f"[HYBRID][MAB] Dropping {n_total - mask.sum()} edges with NaN label "
            "for MAB stats."
        )

    if mask.sum() == 0:
        raise ValueError("[HYBRID][MAB] All labels are NaN; cannot build baseline.")

    labels = labels_series[mask].to_numpy(dtype=float)
    creatives = edge_df.loc[mask, "creative_id"].astype(str).to_numpy()

    # 2) Per-creative sums / counts
    sums = defaultdict(float)
    counts = defaultdict(int)
    for cid, y in zip(creatives, labels):
        if np.isnan(y):
            continue
        sums[cid] += y
        counts[cid] += 1

    # Global mean over all valid labels
    global_mean = float(np.nanmean(labels))
    print(f"[HYBRID][MAB] global_mean (over valid labels) = {global_mean:.6f}")

    # creative_id -> mean_label (fallback to global_mean if no valid samples)
    creative_mean: Dict[str, float] = {}
    for cid in sums:
        if counts[cid] > 0:
            creative_mean[cid] = sums[cid] / counts[cid]
        else:
            creative_mean[cid] = global_mean

    # 3) Map graph edges -> creative_id
    edge_index = data["player", "viewed", "creative"].edge_index.cpu().numpy()
    dst_idx = edge_index[1]  # creative indices in [0, num_creatives)

    idx2creative_id = metadata["idx2creative_id"]  # index -> creative_id string

    all_creative_ids_for_edges = np.array(
        [idx2creative_id[int(j)] for j in dst_idx],
        dtype=object,
    )

    # 4) Select only validation edges and map to predictions
    val_idx = metadata["val_idx"]
    creative_ids_val = all_creative_ids_for_edges[val_idx]

    y_mab_val = np.array(
        [creative_mean.get(cid, global_mean) for cid in creative_ids_val],
        dtype=np.float32,
    )

    # 5) Final guard: replace any remaining NaNs with global_mean
    if np.isnan(y_mab_val).any():
        print(
            "[HYBRID][MAB] WARNING: NaNs found in y_mab_val after mapping; "
            "replacing them with global_mean."
        )
        y_mab_val = np.nan_to_num(y_mab_val, nan=global_mean)

    return y_mab_val



def main() -> None:
    print("[HYBRID] ==== Start train_hybrid.main() ====")
    print(f"[HYBRID] MAX_EDGES={MAX_EDGES}, TEST_SIZE={TEST_SIZE}, RANDOM_STATE={RANDOM_STATE}")

    # 1) Load data frames (BQ → pandas)
    print("[HYBRID] Loading data from BigQuery...")
    player_df, creative_df, edge_df = load_player_creative_edge_frames(max_edges=MAX_EDGES)
    print(f"[HYBRID] player_df:   {player_df.shape}")
    print(f"[HYBRID] creative_df: {creative_df.shape}")
    print(f"[HYBRID] edge_df:     {edge_df.shape}")

    # 2) Build graph
    print("[HYBRID] Building heterogeneous graph...")
    data, metadata = build_hetero_graph(player_df, creative_df, edge_df)
    print("[HYBRID] Graph built.")

    # 3) Train simple GNN (two-tower)
    gnn_hparams = {
        "hidden_dim": 32,
        "num_layers": 2,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 20,
    }
    print(f"[HYBRID] Training GNN with hparams: {gnn_hparams}")
    gnn_model, y_gnn_val, y_true_val = _train_simple_gnn(
        data,
        metadata,
        hidden_dim=gnn_hparams["hidden_dim"],
        num_layers=gnn_hparams["num_layers"],
        lr=gnn_hparams["lr"],
        weight_decay=gnn_hparams["weight_decay"],
        epochs=gnn_hparams["epochs"],
    )

    # 4) MAB predictions on val edges
    print("[HYBRID] Computing MAB baseline predictions on validation edges...")
    y_mab_val = _compute_mab_predictions_for_val(edge_df, metadata, data)

    # Ensure same length
    assert y_gnn_val.shape == y_mab_val.shape == y_true_val.shape

    # 5) Evaluate GNN-only and MAB-only
    def _metrics(name: str, y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        mse = mean_squared_error(y_true, y_pred)
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_pred))
        print(f"[HYBRID][{name}] RMSE={rmse:.6f}  R^2={r2:.6f}")
        return {"mse": float(mse), "rmse": rmse, "r2": r2}

    print("[HYBRID] --- Validation metrics ---")
    gnn_metrics = _metrics("GNN", y_gnn_val, y_true_val)
    mab_metrics = _metrics("MAB", y_mab_val, y_true_val)

    # 6) Search alpha in [0,1] for best hybrid
    alphas = np.linspace(0.0, 1.0, 21)
    best_alpha = None
    best_rmse = float("inf")
    best_stats: Dict[str, float] = {}

    print("[HYBRID] Searching best alpha for hybrid = alpha * GNN + (1-alpha) * MAB")
    for alpha in alphas:
        y_h = alpha * y_gnn_val + (1.0 - alpha) * y_mab_val
        mse = mean_squared_error(y_true_val, y_h)
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true_val, y_h))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = float(alpha)
            best_stats = {"mse": float(mse), "rmse": rmse, "r2": r2}

    print(
        f"[HYBRID] Best hybrid alpha={best_alpha:.2f} "
        f"RMSE={best_stats['rmse']:.6f}  R^2={best_stats['r2']:.6f}"
    )

    # 7) Save hybrid summary locally
    summary = {
        "gnn_hparams": gnn_hparams,
        "gnn_metrics_val": gnn_metrics,
        "mab_metrics_val": mab_metrics,
        "hybrid_alpha": best_alpha,
        "hybrid_metrics_val": best_stats,
    }

    summary_path = os.path.join(HYBRID_DIR, "ads_hybrid_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[HYBRID] Saved hybrid summary to {summary_path}")

    # OPTIONAL: if you later want to upload this to GCS, you can uncomment:
    # from google.cloud import storage
    # client = storage.Client()
    # bucket = client.bucket("your-bucket-name")
    # blob = bucket.blob("models/ads_hybrid_summary.json")
    # blob.upload_from_filename(summary_path)
    # print("[HYBRID] Uploaded hybrid summary to gs://your-bucket-name/models/ads_hybrid_summary.json")

    print("[HYBRID] ==== End train_hybrid.main() ====")


if __name__ == "__main__":
    main()

