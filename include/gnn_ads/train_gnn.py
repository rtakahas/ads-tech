# include/gnn_ads/train_gnn.py

import json
import os
import pickle
from typing import Dict, Any

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, r2_score
from tqdm.auto import tqdm  # progress bar

from .config import MODEL_DIR_GNN, GNN_HPARAM_GRID
from .feature_extraction import load_player_creative_edge_frames
from .graph_dataset import build_hetero_graph
from .models import GNNRecommender


def _train_single(
    data,
    metadata: Dict[str, Any],
    hidden_dim: int,
    num_layers: int,
    lr: float,
    weight_decay: float,
    max_epochs: int = 50,
    device: str | None = None,
):
    """
    Train a single GNN model with given hyperparameters.
    Uses tqdm to show epoch progress and prints validation metrics.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GNN] Using device: {device}")

    data = data.to(device)

    in_channels_dict = {
        "player": data["player"].x.shape[1],
        "creative": data["creative"].x.shape[1],
    }
    edge_feat_dim = data["player", "viewed", "creative"].edge_attr.shape[1]

    print("[GNN] in_channels_dict:", in_channels_dict)
    print("[GNN] edge_feat_dim:", edge_feat_dim)

    model = GNNRecommender(
        in_channels_dict=in_channels_dict,
        edge_feat_dim=edge_feat_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()

    edge_index = data["player", "viewed", "creative"].edge_index
    edge_attr = data["player", "viewed", "creative"].edge_attr
    y = data["player", "viewed", "creative"].y

    train_idx = metadata["train_idx"]
    val_idx = metadata["val_idx"]

    print(f"[GNN] num_edges={edge_index.shape[1]}  train={len(train_idx)}  val={len(val_idx)}")

    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)

    best_val_rmse = float("inf")
    best_state = None

    # tqdm progress bar over epochs
    for epoch in tqdm(range(1, max_epochs + 1), desc="Training GNN epochs"):
        model.train()
        optimizer.zero_grad()

        x_dict = {k: v for k, v in data.x_dict.items()}
        edge_index_dict = {
            k: v for k, v in data.edge_index_dict.items()
        }

        y_pred_all = model.decode(
            model(x_dict, edge_index_dict)["player"],
            model(x_dict, edge_index_dict)["creative"],
            edge_index,
            edge_attr,
        )
        # The above double model(...) is a bit wasteful; to be clearer we do:
        # out_dict = model(x_dict, edge_index_dict)
        # y_pred_all = model.decode(out_dict["player"], out_dict["creative"], edge_index, edge_attr)

        loss = loss_fn(y_pred_all[train_idx_t], y[train_idx_t])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            y_pred_val = y_pred_all[val_idx_t].detach().cpu().numpy()
            y_val = y[val_idx_t].detach().cpu().numpy()
            val_mse = mean_squared_error(y_val, y_pred_val)
            val_rmse = float(np.sqrt(val_mse))
            val_r2 = float(r2_score(y_val, y_pred_val))

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {
                "model_state": model.state_dict(),
                "val_rmse": val_rmse,
                "val_r2": val_r2,
            }

        # Print every few epochs for extra verbosity
        if epoch % 5 == 0 or epoch == 1:
            print(
                f"[GNN] epoch={epoch:03d} "
                f"train_loss={loss.item():.4f} "
                f"val_rmse={val_rmse:.4f} "
                f"val_r2={val_r2:.4f}"
            )

    return best_state


def main():
    print("[GNN] ==== Start train_gnn.main() ====")

    print("[GNN] Loading data from BigQuery...")
    player_df, creative_df, edge_df = load_player_creative_edge_frames()
    print(
        f"[GNN] Players: {len(player_df)}, "
        f"Creatives: {len(creative_df)}, "
        f"Edges: {len(edge_df)}"
    )

    print("[GNN] Building heterogeneous graph...")
    data, metadata = build_hetero_graph(player_df, creative_df, edge_df)
    print("[GNN] Graph built.")
    print(
        f"[GNN] Player nodes: {data['player'].x.shape[0]}, "
        f"Creative nodes: {data['creative'].x.shape[0]}"
    )

    best_overall = None
    best_hparams = None

    # Hyperparameter sweep with tqdm over configs
    for hp in tqdm(GNN_HPARAM_GRID, desc="GNN hyperparam configs"):
        print(f"[GNN] === Training with hparams: {hp} ===")
        state = _train_single(
            data,
            metadata,
            hidden_dim=hp["hidden_dim"],
            num_layers=hp["num_layers"],
            lr=hp["lr"],
            weight_decay=hp["weight_decay"],
            max_epochs=20,  # shorter for Mac; adjust if you want
        )
        print(
            f"[GNN] Finished config {hp}, "
            f"val_rmse={state['val_rmse']:.4f}, "
            f"val_r2={state['val_r2']:.4f}"
        )

        if best_overall is None or state["val_rmse"] < best_overall["val_rmse"]:
            best_overall = state
            best_hparams = hp

    print("[GNN] === Hyperparam search done ===")
    print("[GNN] Best GNN hyperparams:", best_hparams)
    print("[GNN] Best val RMSE:", best_overall["val_rmse"])
    print("[GNN] Best val R2:", best_overall["val_r2"])

    # Save model + metadata
    model_path = os.path.join(MODEL_DIR_GNN, "ads_gnn.pt")
    meta_path = os.path.join(MODEL_DIR_GNN, "metadata.pkl")
    hparam_path = os.path.join(MODEL_DIR_GNN, "hparams.json")

    # Rebuild model with best hparams for saving
    device = "cpu"
    data = data.to(device)
    in_channels_dict = {
        "player": data["player"].x.shape[1],
        "creative": data["creative"].x.shape[1],
    }
    edge_feat_dim = data["player", "viewed", "creative"].edge_attr.shape[1]
    model = GNNRecommender(
        in_channels_dict=in_channels_dict,
        edge_feat_dim=edge_feat_dim,
        hidden_dim=best_hparams["hidden_dim"],
        num_layers=best_hparams["num_layers"],
    )
    model.load_state_dict(best_overall["model_state"])
    torch.save(model.state_dict(), model_path)
    print(f"[GNN] Saved GNN weights to {model_path}")

    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"[GNN] Saved metadata to {meta_path}")

    with open(hparam_path, "w") as f:
        json.dump(best_hparams, f, indent=2)
    print(f"[GNN] Saved hparams to {hparam_path}")

    # OPTIONAL: upload to GCS (commented out)
    # from google.cloud import storage
    # client = storage.Client()
    # bucket = client.bucket("your-bucket-name")
    # blob = bucket.blob("models/ads_gnn.pt")
    # blob.upload_from_filename(model_path)
    # print("[GNN] Uploaded GNN model to gs://your-bucket-name/models/ads_gnn.pt")

    print("[GNN] ==== End train_gnn.main() ====")


if __name__ == "__main__":
    main()
