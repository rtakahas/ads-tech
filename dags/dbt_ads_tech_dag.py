from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

# Where the dbt project lives INSIDE the container
DBT_PROJECT_DIR = "/usr/local/airflow/dags/ads_tech_dbt"

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
}

with DAG(
    dag_id="dbt_ads_tech",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,  # run manually
    catchup=False,
    default_args=default_args,
    tags=["dbt", "ads-tech"],
) as dag:

    dbt_debug = BashOperator(
        task_id="dbt_debug",
        bash_command=(
            f"cd {DBT_PROJECT_DIR} && "
            "/usr/local/airflow/dbt_venv/bin/dbt debug "
            "--profile analytics --target airflow"
        ),
        env={"DBT_PROFILES_DIR": "/usr/local/airflow/include"},
    )

    dbt_run = BashOperator(
        task_id="dbt_run",
        bash_command=(
            f"cd {DBT_PROJECT_DIR} && "
            "/usr/local/airflow/dbt_venv/bin/dbt run "
            "--profile analytics --target airflow"
        ),
        env={"DBT_PROFILES_DIR": "/usr/local/airflow/include"},
    )

    dbt_test = BashOperator(
        task_id="dbt_test",
        bash_command=(
            f"cd {DBT_PROJECT_DIR} && "
            "/usr/local/airflow/dbt_venv/bin/dbt test "
            "--profile analytics --target airflow"
        ),
        env={"DBT_PROFILES_DIR": "/usr/local/airflow/include"},
    )

    dbt_debug >> dbt_run >> dbt_test

