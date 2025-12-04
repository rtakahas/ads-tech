# dags/gnn_training_dag.py

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
# If you want to run dbt inside this DAG, uncomment the next line and the dbt_run task
# from airflow.operators.bash import BashOperator


# --- 0. Ensure project root is on sys.path -----------------------------------

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


# --- 1. Defaults & GCP env helpers -------------------------------------------

default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

# Adjust these if needed
GCP_PROJECT_DEFAULT = "able-balm-454718-n8"
GOOGLE_APPLICATION_CREDENTIALS_DEFAULT = (
    "/usr/local/airflow/include/gcp-dbt-sa.json"
)


def _set_gcp_env() -> None:
    """
    Ensure GCP env vars are set inside each task.

    This is important because the Airflow container may not inherit your
    local shell environment.
    """
    os.environ.setdefault("GCP_PROJECT", GCP_PROJECT_DEFAULT)
    os.environ.setdefault(
        "GOOGLE_APPLICATION_CREDENTIALS", GOOGLE_APPLICATION_CREDENTIALS_DEFAULT
    )


# --- 2. Lazy wrappers so imports happen at task runtime ----------------------


def _train_gnn_callable():
    _set_gcp_env()
    from include.gnn_ads.train_gnn import main as train_gnn_main

    train_gnn_main()


def _train_mab_callable():
    _set_gcp_env()
    from include.gnn_ads.train_mab import main as train_mab_main

    train_mab_main()


def _train_hybrid_callable():
    _set_gcp_env()
    from include.gnn_ads.train_hybrid import main as train_hybrid_main

    train_hybrid_main()


def _recommend_gnn_callable(player_id: str, top_k: int = 5):
    _set_gcp_env()
    from include.gnn_ads.recommend_ads import recommend_gnn

    recommend_gnn(player_id=player_id, top_k=top_k)


def _recommend_mab_callable(top_k: int = 5):
    _set_gcp_env()
    from include.gnn_ads.recommend_ads import recommend_mab

    recommend_mab(top_k=top_k)


def _recommend_hybrid_callable(player_id: str, top_k: int = 5):
    _set_gcp_env()
    from include.gnn_ads.recommend_ads import recommend_hybrid

    recommend_hybrid(player_id=player_id, top_k=top_k)


# --- 3. Define DAG -----------------------------------------------------------

with DAG(
    dag_id="ads_tech_gnn_training_and_reco",
    description="Train GNN, MAB, Hybrid and run offline recommendations",
    start_date=datetime(2025, 1, 1),
    schedule_interval=None,  # manual trigger; change to "@daily" if you like
    catchup=False,
    default_args=default_args,
    tags=["ads_tech", "gnn", "mab", "hybrid"],
) as dag:

    # OPTIONAL: run dbt first inside the same DAG (commented out)
    #
    # dbt_run = BashOperator(
    #     task_id="dbt_run",
    #     bash_command=(
    #         "cd /usr/local/airflow && "
    #         "dbt run --profiles-dir include"
    #     ),
    #     env={
    #         "GCP_PROJECT": GCP_PROJECT_DEFAULT,
    #         "GOOGLE_APPLICATION_CREDENTIALS": GOOGLE_APPLICATION_CREDENTIALS_DEFAULT,
    #     },
    # )

    train_gnn = PythonOperator(
        task_id="train_gnn",
        python_callable=_train_gnn_callable,
    )

    train_mab = PythonOperator(
        task_id="train_mab",
        python_callable=_train_mab_callable,
    )

    train_hybrid = PythonOperator(
        task_id="train_hybrid",
        python_callable=_train_hybrid_callable,
    )

    # For demo, we hard-code one known player_id from your data.
    # If you prefer Airflow Variables, you can revert to:
    # "player_id": "{{ var.value.sample_player_id }}"
    SAMPLE_PLAYER_ID = "wV4KCPwqXKutwF1Io9wxlw=="

    recommend_gnn_task = PythonOperator(
        task_id="recommend_gnn",
        python_callable=_recommend_gnn_callable,
        op_kwargs={
            "player_id": SAMPLE_PLAYER_ID,
            "top_k": 5,
        },
    )

    recommend_mab_task = PythonOperator(
        task_id="recommend_mab",
        python_callable=_recommend_mab_callable,
        op_kwargs={
            "top_k": 5,
        },
    )

    recommend_hybrid_task = PythonOperator(
        task_id="recommend_hybrid",
        python_callable=_recommend_hybrid_callable,
        op_kwargs={
            "player_id": SAMPLE_PLAYER_ID,
            "top_k": 5,
        },
    )

    # If you use dbt_run in this DAG, the full chain would be:
    # dbt_run >> [train_gnn, train_mab] >> train_hybrid >> [...]
    #
    # Here we assume dbt runs in its own DAG, so we start from training.

    [train_gnn, train_mab] >> train_hybrid >> [
        recommend_gnn_task,
        recommend_mab_task,
        recommend_hybrid_task,
    ]
