# include/gnn_ads/config.py

"""
Central configuration for the ads-tech GNN + MAB demo.

Everything that other modules import from here:
- BigQuery project / dataset / table names
- Training / split parameters
- Model directories
- GNN hyperparameter grid
"""

import os

# ---------------------------------------------------------------------
# BigQuery config
# ---------------------------------------------------------------------

# GCP project: we prefer the env var if set, otherwise default to your sandbox.
PROJECT_ID: str = os.getenv("GCP_PROJECT", "able-balm-454718-n8")

# Warehouse dataset where dbt created the tables.
DATASET: str = "ryoji_wh_demos"

# Fully-qualified table names
TABLE_STG_EVENTS: str = f"{PROJECT_ID}.{DATASET}.stg_raw_events"
TABLE_F_SESSIONS: str = f"{PROJECT_ID}.{DATASET}.f_sessions"
TABLE_DIM_USERS: str = f"{PROJECT_ID}.{DATASET}.dim_users"

# ---------------------------------------------------------------------
# Training / split / sampling config
# ---------------------------------------------------------------------

# Maximum number of edges to pull from BigQuery (to keep it light on Mac M3 8GB)
MAX_EDGES: int = int(os.getenv("MAX_EDGES", "200000"))

# Train/validation split for edges
TEST_SIZE: float = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_STATE: int = int(os.getenv("RANDOM_STATE", "42"))

# ---------------------------------------------------------------------
# Model directories
# ---------------------------------------------------------------------

# Where to save model artifacts (relative to repo root)
MODEL_DIR_GNN: str = os.path.join("gnn_models")
MODEL_DIR_MAB: str = os.path.join("mab_models")
MODEL_DIR_HYBRID: str = os.path.join("hybrid_models")

# Ensure directories exist
for _d in (MODEL_DIR_GNN, MODEL_DIR_MAB, MODEL_DIR_HYBRID):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------
# GNN hyperparameter grid
# ---------------------------------------------------------------------

# Small grid so it trains fast on MacBook Air M3
# train_gnn.py and train_hybrid.py both iterate over this.
GNN_HPARAM_GRID = [
    {
        "hidden_dim": 32,
        "num_layers": 2,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 20,
    },
    {
        "hidden_dim": 64,
        "num_layers": 2,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 20,
    },
    {
        "hidden_dim": 64,
        "num_layers": 3,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "epochs": 20,
    },
]

