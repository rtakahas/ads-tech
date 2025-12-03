# include/gnn_ads/bq_client.py

from google.cloud import bigquery
import pandas as pd

from .config import BQ_PROJECT

def get_bq_client() -> bigquery.Client:
    return bigquery.Client(project=BQ_PROJECT)

def run_query(sql: str) -> pd.DataFrame:
    client = get_bq_client()
    job = client.query(sql)
    return job.result().to_dataframe()

