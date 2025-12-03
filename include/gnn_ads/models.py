# include/gnn_ads/models.py

import torch
from torch import nn
from torch_geometric.nn import HeteroConv, SAGEConv

class AdsHeteroGNN(nn.Module):
    def __init__(self, in_channels_dict, hidden_dim, out_dim=1):
        super().__init__()

        self.conv1 = HeteroConv(
            {
                ("player", "viewed", "creative"): SAGEConv(
                    (in_channels_dict["player"], in_channels_dict["creative"]),
                    hidden_dim
                ),
                # you can add more relations here
            }
        )

        self.conv2 = HeteroConv(
            {
                ("player", "viewed", "creative"): SAGEConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim
                ),
            }
        )

        # Edge-level predictor (player–creative pair)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x_dict, edge_index_dict):
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {k: v.relu() for k, v in x_dict.items()}
        x_dict = self.conv2(x_dict, edge_index_dict)

        return x_dict

    def predict_player_creative_edges(self, x_dict, edge_index):
        """
        edge_index: [2, num_edges] for ("player", "viewed", "creative").
        """
        player_x = x_dict["player"]
        creative_x = x_dict["creative"]

        src, dst = edge_index
        h_player = player_x[src]
        h_creative = creative_x[dst]

        h = torch.cat([h_player, h_creative], dim=-1)
        out = self.edge_mlp(h).squeeze(-1)
        return out

