# include/gnn_ads/config.py

BQ_PROJECT = "able-balm-454718-n8"
BQ_DATASET = "ryoji_wh_demos"

TABLE_STG_EVENTS = f"`{BQ_PROJECT}.{BQ_DATASET}.stg_raw_events`"
TABLE_F_SESSIONS = f"`{BQ_PROJECT}.{BQ_DATASET}.f_sessions`"
TABLE_DIM_USERS  = f"`{BQ_PROJECT}.{BQ_DATASET}.dim_users`"

# GNN training params
GNN_CONFIG = {
    "hidden_dim": 64,
    "num_layers": 3,
    "lr": 1e-3,
    "batch_size": 1024,
    "epochs": 10,
}

