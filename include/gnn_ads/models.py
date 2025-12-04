# include/gnn_ads/models.py

from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch_geometric.data import HeteroData


class GNNRecommender(nn.Module):
    """
    Simple two-tower model:

      - One MLP encoder for player nodes.
      - One MLP encoder for creative nodes.
      - Edge-level MLP on [player_emb, creative_emb, edge_features].

    This avoids fragile HeteroConv wiring but keeps the same external API:

      forward(x_dict, edge_index_dict) -> {"player": emb_player, "creative": emb_creative}
      decode(player_emb, creative_emb, edge_index, edge_attr) -> predictions
    """

    def __init__(
        self,
        in_channels_dict: Dict[str, int],
        edge_feat_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()

        in_player = in_channels_dict["player"]
        in_creative = in_channels_dict["creative"]

        # --- Player encoder ---
        player_layers = []
        last_dim = in_player
        for _ in range(num_layers):
            player_layers.append(nn.Linear(last_dim, hidden_dim))
            player_layers.append(nn.ReLU())
            last_dim = hidden_dim
        self.player_mlp = nn.Sequential(*player_layers)

        # --- Creative encoder ---
        creative_layers = []
        last_dim = in_creative
        for _ in range(num_layers):
            creative_layers.append(nn.Linear(last_dim, hidden_dim))
            creative_layers.append(nn.ReLU())
            last_dim = hidden_dim
        self.creative_mlp = nn.Sequential(*creative_layers)

        # --- Edge scoring MLP ---
        edge_in_dim = hidden_dim * 2 + edge_feat_dim
        edge_layers = [
            nn.Linear(edge_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        ]
        self.edge_mlp = nn.Sequential(*edge_layers)

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict) -> Dict[str, torch.Tensor]:
        """
        Compute node embeddings.
        We ignore edge_index_dict here (no message passing), but keep the signature
        to be compatible with train_gnn.py.
        """
        player_x = x_dict["player"]
        creative_x = x_dict["creative"]

        player_h = self.player_mlp(player_x)
        creative_h = self.creative_mlp(creative_x)

        return {"player": player_h, "creative": creative_h}

    def decode(
        self,
        player_emb: torch.Tensor,
        creative_emb: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """
        Given node embeddings and edge indices + edge features, predict a scalar label per edge.

        edge_index: [2, num_edges]
        edge_attr:  [num_edges, edge_feat_dim]
        """
        # edge_index[0] -> player indices, edge_index[1] -> creative indices
        src, dst = edge_index  # each [num_edges]

        h_player = player_emb[src]     # [num_edges, hidden_dim]
        h_creative = creative_emb[dst] # [num_edges, hidden_dim]

        # Concatenate node embeddings with edge features
        x = torch.cat([h_player, h_creative, edge_attr], dim=-1)  # [num_edges, 2*hidden_dim + edge_feat_dim]

        out = self.edge_mlp(x).squeeze(-1)  # [num_edges]
        return out

