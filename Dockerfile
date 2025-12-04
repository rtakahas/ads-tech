FROM quay.io/astronomer/astro-runtime:10.3.0

# Use root to install system packages and set permissions
USER root

# 1) Install git (dbt checks that git exists)
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# 2) Create a dedicated virtualenv for dbt and install dbt-bigquery
RUN python -m venv /usr/local/airflow/dbt_venv \
    && /usr/local/airflow/dbt_venv/bin/pip install --no-cache-dir "dbt-bigquery==1.10.3"

# 3) Install ML dependencies for the main Python env
#    (requirements-ml.txt must be in your project root)
COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN pip install --no-cache-dir -r /tmp/requirements-ml.txt

# 4) Make sure dbt can write its target artifacts here:
#    /usr/local/airflow/target
RUN mkdir -p /usr/local/airflow/target \
    && chown -R astro:astro /usr/local/airflow/target

# Go back to the astro user for running Airflow & tasks
USER astro
