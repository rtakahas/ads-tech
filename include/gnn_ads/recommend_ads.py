# include/gnn_ads/recommend_ads.py

import os
from typing import List, Dict

import torch

from .config import GNN_CONFIG
from .models import AdsHeteroGNN
from .train_gnn import (
    prepare_graph,
    DEFAULT_MODEL_DIR,
    MODEL_FILE_NAME,
)


def _load_model_and_graph(model_dir: str | None = None):
    """
    Load the trained GNN model and recreate the graph from BigQuery.

    Returns:
        model   : AdsHeteroGNN instance in eval mode
        data    : HeteroData graph (on device)
        metadata: dict with id maps etc.
        device  : torch.device
    """
    if model_dir is None:
        model_dir = DEFAULT_MODEL_DIR

    model_path = os.path.join(model_dir, MODEL_FILE_NAME)
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"GNN model checkpoint not found at {model_path}. "
            "Have you run train_and_save_model()?"
        )

    print("[GNN-REC] Building graph from latest BigQuery tables...")
    data, metadata = prepare_graph()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)

    ckpt = torch.load(model_path, map_location=device)
    in_channels_dict = ckpt["in_channels_dict"]

    model = AdsHeteroGNN(
        in_channels_dict=in_channels_dict,
        hidden_dim=GNN_CONFIG["hidden_dim"],
        out_dim=1,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, data, metadata, device


def recommend_for_player(
    player_id: str,
    top_k: int = 10,
    model_dir: str | None = None,
) -> List[Dict[str, float]]:
    """
    Recommend top-K creatives for a given player_id, based on the trained GNN.

    Returns:
        List of dicts with keys:
          - creative_id
          - score   (higher = better, e.g. expected revenue / engagement)
    """
    model, data, metadata, device = _load_model_and_graph(model_dir=model_dir)

    player_id_map = metadata["player_id_map"]
    creative_id_map = metadata["creative_id_map"]

    if player_id not in player_id_map:
        raise ValueError(f"Unknown player_id: {player_id}")

    player_idx = player_id_map[player_id]

    # Build candidate edges: (player_idx, all_creatives)
    num_creatives = len(creative_id_map)
    creative_indices = torch.arange(num_creatives, dtype=torch.long, device=device)
    player_indices = torch.full_like(creative_indices, fill_value=player_idx)

    candidate_edge_index = torch.stack([player_indices, creative_indices], dim=0)

    with torch.no_grad():
        x_dict = model(data.x_dict, data.edge_index_dict)
        scores = model.predict_player_creative_edges(
            x_dict, candidate_edge_index
        )

    scores_cpu = scores.detach().cpu()
    # Sort creatives by score (descending)
    top_k = min(top_k, num_creatives)
    top_indices = torch.argsort(scores_cpu, descending=True)[:top_k]

    # Build inverse mapping: idx -> creative_id
    idx_to_creative = {idx: cid for cid, idx in creative_id_map.items()}

    recommendations = []
    for idx in top_indices:
        idx_int = int(idx.item())
        creative_id = idx_to_creative.get(idx_int, f"<unknown_{idx_int}>")
        score = float(scores_cpu[idx].item())
        recommendations.append(
            {"creative_id": creative_id, "score": score}
        )

    return recommendations


if __name__ == "__main__":
    # Tiny CLI for quick local tests:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--player_id", required=True)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    recs = recommend_for_player(args.player_id, top_k=args.top_k)
    print(f"Top-{args.top_k} creatives for player {args.player_id}:")
    for r in recs:
        print(f"  {r['creative_id']}  ->  score={r['score']:.4f}")

