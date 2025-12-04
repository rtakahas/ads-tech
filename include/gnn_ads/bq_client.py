# include/gnn_ads/bq_client.py

from google.cloud import bigquery
import pandas as pd
from .config import PROJECT_ID

_client = None


def get_client() -> bigquery.Client:
    global _client
    if _client is None:
        _client = bigquery.Client(project=PROJECT_ID)
    return _client


def run_query(sql: str) -> pd.DataFrame:
    client = get_client()
    job = client.query(sql)
    return job.result().to_dataframe()
