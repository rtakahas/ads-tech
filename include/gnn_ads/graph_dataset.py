# include/gnn_ads/graph_dataset.py

import torch
from torch_geometric.data import HeteroData

def encode_ids(df, col_name):
    """Map string ids to consecutive integers, return mapping + encoded column."""
    unique_vals = df[col_name].unique()
    mapping = {v: i for i, v in enumerate(unique_vals)}
    df[col_name + "_idx"] = df[col_name].map(mapping)
    return df, mapping

def build_hetero_graph(
    player_df,
    creative_df,
    level_df,
    edge_df,
):
    """
    Inputs:
      player_df: features, row per player (player_id_idx)
      creative_df: features, row per creative (creative_id_idx)
      level_df: features, row per level (level_id_idx)
      edge_df: one row per ad impression (player_id_idx, creative_id_idx, ...)

    Output:
      PyG HeteroData object with:
        - node features
        - edge_index for each relation
        - labels per edge for training
    """
    data = HeteroData()

    # Player nodes
    data["player"].x = torch.tensor(
        player_df.sort_values("player_id_idx").filter(regex="^feat_").values,
        dtype=torch.float,
    )

    # Creative nodes
    data["creative"].x = torch.tensor(
        creative_df.sort_values("creative_id_idx").filter(regex="^feat_").values,
        dtype=torch.float,
    )

    # Level nodes (optional in first iteration)
    ...

    # Edges: player -> creative (ad impressions)
    src = torch.tensor(edge_df["player_id_idx"].values, dtype=torch.long)
    dst = torch.tensor(edge_df["creative_id_idx"].values, dtype=torch.long)
    data["player", "viewed", "creative"].edge_index = torch.stack([src, dst])

    # Labels for each edge (e.g. revenue or click)
    data["player", "viewed", "creative"].y = torch.tensor(
        edge_df["label"].values,
        dtype=torch.float,
    )

    # Optional edge features (context)
    edge_feat_cols = [c for c in edge_df.columns if c.startswith("feat_edge_")]
    if edge_feat_cols:
        data["player", "viewed", "creative"].edge_attr = torch.tensor(
            edge_df[edge_feat_cols].values,
            dtype=torch.float,
        )

    return data

