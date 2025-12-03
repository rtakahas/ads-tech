# dags/gnn_training_dag.py

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

from include.gnn_ads.train_gnn import train_and_save_model

# Adjust to your actual path inside the Airflow/MW container
DBT_PROJECT_DIR = "/opt/airflow"  # e.g. project root where dbt_project.yml lives
DBT_PROFILES_DIR = "include"      # using include/profiles.yml for Airflow


with DAG(
    dag_id="gnn_ads_training",
    description="Run dbt pipeline then train GNN for ad revenue optimisation.",
    start_date=datetime(2025, 1, 1),
    schedule_interval="@daily",   # or @weekly, or None for manual
    catchup=False,
    tags=["ads-tech", "gnn", "dbt"],
) as dag:

    run_dbt_models = BashOperator(
        task_id="run_dbt_models",
        bash_command=(
            f"cd {DBT_PROJECT_DIR} && "
            f"dbt run --profiles-dir {DBT_PROFILES_DIR}"
        ),
    )

    train_gnn_task = PythonOperator(
        task_id="train_gnn_model",
        python_callable=train_and_save_model,
    )

    # Ensure GNN trains only after dbt tables are updated
    run_dbt_models >> train_gnn_task

