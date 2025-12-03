# include/gnn_ads/train_gnn.py

import os
from typing import Dict, Tuple

import torch
from sklearn.model_selection import train_test_split

from .config import GNN_CONFIG
from .feature_extraction import (
    fetch_sessions,
    fetch_users,
    fetch_ad_impressions,
    build_player_features,
    build_creative_features,
    build_level_features,
    build_edge_table,
)
from .graph_dataset import build_hetero_graph
from .models import AdsHeteroGNN

# Where to store model artefacts (can override via env var)
DEFAULT_MODEL_DIR = os.getenv("GNN_MODEL_DIR", "/opt/airflow/models/gnn_ads")
MODEL_FILE_NAME = "ads_gnn.pt"


def _encode_id_column(df, col_name: str) -> Tuple[object, Dict[str, int]]:
    """
    Map a categorical ID column to consecutive integers [0..N-1].

    df[col_name]     : original string IDs (e.g. player_id, creative_id)
    df[col_name_idx] : new integer IDs

    Returns:
        df, mapping (dict: original_id -> idx)
    """
    unique_vals = df[col_name].dropna().unique()
    mapping = {v: i for i, v in enumerate(unique_vals)}
    df[col_name + "_idx"] = df[col_name].map(mapping)
    return df, mapping


def prepare_graph():
    """
    Fetch data from BigQuery, build features & edges, and construct a hetero graph.

    Expects feature_extraction module to provide:
      - build_player_features(sessions_df, users_df) -> df with player_id + feat_*
      - build_creative_features(ad_df) -> df with creative_id + feat_*
      - build_level_features(ad_df) -> df with level_id + feat_*  (optional)
      - build_edge_table(ad_df, sessions_df) -> df with
            player_id, creative_id, label, [feat_edge_*]
    """
    sessions_df = fetch_sessions()
    users_df = fetch_users()
    ad_df = fetch_ad_impressions()

    # Node features
    player_df = build_player_features(sessions_df, users_df)
    creative_df = build_creative_features(ad_df)

    try:
        level_df = build_level_features(ad_df)
    except NotImplementedError:
        level_df = None

    # Edge table: one row per ad impression with a numeric label
    edge_df = build_edge_table(ad_df, sessions_df)

    # Encode IDs -> integer indices
    player_df, player_id_map = _encode_id_column(player_df, "player_id")
    creative_df, creative_id_map = _encode_id_column(creative_df, "creative_id")

    edge_df["player_id_idx"] = edge_df["player_id"].map(player_id_map)
    edge_df["creative_id_idx"] = edge_df["creative_id"].map(creative_id_map)

    # Drop edges where mapping failed (e.g. unseen IDs) or label missing
    edge_df = edge_df.dropna(subset=["player_id_idx", "creative_id_idx", "label"])
    edge_df["player_id_idx"] = edge_df["player_id_idx"].astype(int)
    edge_df["creative_id_idx"] = edge_df["creative_id_idx"].astype(int)

    # Build hetero graph
    data = build_hetero_graph(player_df, creative_df, level_df, edge_df)

    # Metadata we may want later for serving
    metadata = {
        "player_id_map": player_id_map,
        "creative_id_map": creative_id_map,
        # level_id_map would go here if you use levels
    }

    return data, metadata


def _add_edge_splits(
    data,
    train_size: float = 0.6,
    val_size: float = 0.2,
    random_state: int = 42,
):
    """
    Create train/val/test splits on the ('player', 'viewed', 'creative') edges.
    Adds:
        .train_idx, .val_idx, .test_idx
    on data['player', 'viewed', 'creative'].
    """
    pc_edge = data["player", "viewed", "creative"]
    num_edges = pc_edge.y.shape[0]

    all_idx = torch.arange(num_edges).numpy()
    # First split: train vs remaining
    train_idx, temp_idx = train_test_split(
        all_idx,
        test_size=(1.0 - train_size),
        random_state=random_state,
        shuffle=True,
    )

    # Remaining portion is val + test
    remaining = 1.0 - train_size
    # Fraction of remaining that should become test
    test_total = 1.0 - train_size - val_size
    test_rel = test_total / remaining if remaining > 0 else 0.5

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_rel,
        random_state=random_state,
        shuffle=True,
    )

    pc_edge.train_idx = torch.tensor(train_idx, dtype=torch.long)
    pc_edge.val_idx = torch.tensor(val_idx, dtype=torch.long)
    pc_edge.test_idx = torch.tensor(test_idx, dtype=torch.long)

    return data


def train_and_save_model(model_dir: str | None = None) -> str:
    """
    Main training entrypoint. Can be called from Airflow.

    Args:
        model_dir: directory to save the checkpoint into. If None, use DEFAULT_MODEL_DIR.

    Returns:
        Full path to the saved model file.
    """
    if model_dir is None:
        model_dir = DEFAULT_MODEL_DIR
    os.makedirs(model_dir, exist_ok=True)

    print("[GNN] Preparing graph from BigQuery...")
    data, metadata = prepare_graph()
    data = _add_edge_splits(data)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)

    # Infer feature sizes per node type
    in_channels_dict = {
        "player": data["player"].x.shape[1],
        "creative": data["creative"].x.shape[1],
    }
    if "level" in data.node_types:
        in_channels_dict["level"] = data["level"].x.shape[1]

    print(f"[GNN] Node feature sizes: {in_channels_dict}")

    model = AdsHeteroGNN(
        in_channels_dict=in_channels_dict,
        hidden_dim=GNN_CONFIG["hidden_dim"],
        out_dim=1,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=GNN_CONFIG["lr"])
    loss_fn = torch.nn.MSELoss()

    pc_edge = data["player", "viewed", "creative"]
    edge_index = pc_edge.edge_index
    y = pc_edge.y.to(device)
    train_idx = pc_edge.train_idx.to(device)
    val_idx = pc_edge.val_idx.to(device)

    print("[GNN] Starting training loop...")
    for epoch in range(GNN_CONFIG["epochs"]):
        model.train()
        optimizer.zero_grad()

        # Forward pass on full graph
        x_dict = {k: v.to(device) for k, v in data.x_dict.items()}
        x_dict = model(x_dict, data.edge_index_dict)

        # Predict on training edges only
        train_preds = model.predict_player_creative_edges(
            x_dict, edge_index[:, train_idx]
        )
        train_loss = loss_fn(train_preds, y[train_idx])
        train_loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            x_dict_val = model(
                {k: v.to(device) for k, v in data.x_dict.items()},
                data.edge_index_dict,
            )
            val_preds = model.predict_player_creative_edges(
                x_dict_val, edge_index[:, val_idx]
            )
            val_loss = loss_fn(val_preds, y[val_idx])

        print(
            f"[GNN] Epoch {epoch + 1}/{GNN_CONFIG['epochs']} "
            f"- train_loss={train_loss.item():.4f} "
            f"- val_loss={val_loss.item():.4f}"
        )

    # Save checkpoint
    ckpt = {
        "model_state_dict": model.state_dict(),
        "in_channels_dict": in_channels_dict,
        "gnn_config": GNN_CONFIG,
        "metadata": metadata,
    }
    model_path = os.path.join(model_dir, MODEL_FILE_NAME)
    torch.save(ckpt, model_path)
    print(f"[GNN] Saved model checkpoint to {model_path}")

    return model_path


if __name__ == "__main__":
    train_and_save_model()

