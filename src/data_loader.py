"""
data_loader.py - STEP 1: load the raw data.

The CSV export of the `service_data` table uses ';' as separator and every row is
wrapped in one extra pair of quotes, so a plain `pd.read_csv` reads each row as a
single column. We read the file as text, remove the outer quotes, turn doubled
quotes ("") back into normal quotes and only then let pandas parse it.

The raw table is returned UNCHANGED; all cleaning happens later on a copy.
"""

import io
import os

import pandas as pd

from src.utils import file_md5


def load_raw_data(data_path):
    """Read the raw CSV and return (raw_df, md5_checksum)."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {data_path}\n"
            "Put inventory_forecasting.csv in data/raw/ (see README) or change paths.raw_data in config.yaml."
        )

    raw_lines = data_path.read_text(encoding="utf-8").splitlines()

    # Remove the extra outer quotes of every line: "a;""b"";""c""" -> a;"b";"c"
    clean_lines = [
        line[1:-1].replace('""', '"') if line.startswith('"') and line.endswith('"') else line
        for line in raw_lines
    ]
    raw_df = pd.read_csv(io.StringIO("\n".join(clean_lines)), sep=";")
    return raw_df, file_md5(data_path)


def raw_fingerprint(raw_df):
    """A hash of the whole table. Compared at the end of the pipeline to prove raw data was never changed."""
    return int(pd.util.hash_pandas_object(raw_df, index=True).sum())


def database_cross_check(raw_df, config):
    """
    Optional: compare the CSV with the client's MySQL table.

    Runs only if NEWX_DB_HOST, NEWX_DB_USER and NEWX_DB_PASSWORD are set as environment
    variables - the password is never written in the code. Returns a short text result.
    """
    host, user, password = (os.environ.get(name) for name in ["NEWX_DB_HOST", "NEWX_DB_USER", "NEWX_DB_PASSWORD"])
    if not (host and user and password):
        return "Database cross-check skipped (connection details not set as environment variables)."

    import pymysql  # imported only when needed

    connection = pymysql.connect(host=host, port=int(os.environ.get("NEWX_DB_PORT", 3306)),
                                 user=user, password=password, database=config["database"]["name"])
    db_df = pd.read_sql(f"SELECT * FROM {config['database']['table']}", connection)
    connection.close()

    same_counts = all(
        db_df[column].value_counts().sort_index().equals(raw_df[column].value_counts().sort_index())
        for column in ["invoice_line_text", "vehicle_model"]
    )
    return f"Rows in database: {len(db_df)} | rows in CSV: {len(raw_df)} | part and model counts identical: {same_counts}"
