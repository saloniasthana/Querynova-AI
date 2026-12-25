"""One-time loader: Olist CSVs (data/raw) -> Neon PostgreSQL (schema `olist`).

Run from the project root:
    python data/load_olist.py
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# ---------------------------------------------------------------
# 1. Paths and environment
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # .../data
PROJECT_ROOT = BASE_DIR.parent
RAW_DIR = BASE_DIR / "raw"
SCHEMA = "olist"

load_dotenv(PROJECT_ROOT / ".env")
DATABASE_URL = os.getenv("LOAD_DATABASE_URL")
if not DATABASE_URL:
    sys.exit("ERROR: LOAD_DATABASE_URL is missing in .env")

# ---------------------------------------------------------------
# 2. CSV file -> (table name, columns to parse as timestamps)
# ---------------------------------------------------------------
TABLES = {
    "olist_customers_dataset.csv": ("customers", []),
    "olist_orders_dataset.csv": ("orders", [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]),
    "olist_order_items_dataset.csv": ("order_items", ["shipping_limit_date"]),
    "olist_products_dataset.csv": ("products", []),
    "olist_sellers_dataset.csv": ("sellers", []),
    "olist_order_payments_dataset.csv": ("order_payments", []),
    "olist_order_reviews_dataset.csv": ("order_reviews", [
        "review_creation_date",
        "review_answer_timestamp",
    ]),
    "product_category_name_translation.csv": ("product_category_translation", []),
}

# ---------------------------------------------------------------
# 3. Database engine
# ---------------------------------------------------------------
engine = create_engine(DATABASE_URL, pool_pre_ping=True)


def check_files() -> None:
    missing = [f for f in TABLES if not (RAW_DIR / f).exists()]
    if missing:
        sys.exit("ERROR: missing CSV files in data/raw:\n  " + "\n  ".join(missing))


def test_connection() -> None:
    with engine.connect() as conn:
        version = conn.execute(text("SELECT version()")).scalar()
    print(f"Database connection successful!\n  {version[:60]}...")


def create_schema() -> None:
    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}"))
    print(f"Schema '{SCHEMA}' ready.\n")


def load_table(csv_name: str, table: str, date_cols: list[str]) -> int:
    start = time.time()
    print(f"Loading {csv_name} ...")

    # utf-8-sig strips the BOM some Kaggle CSVs have in their first header
    df = pd.read_csv(RAW_DIR / csv_name, encoding="utf-8-sig")

    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    df.to_sql(
        name=table,
        con=engine,
        schema=SCHEMA,
        if_exists="replace",   # fine for a one-time import; never on live data
        index=False,
        chunksize=5000,
        method="multi",
    )
    print(f"  -> {len(df):,} rows into {SCHEMA}.{table} ({time.time() - start:.1f}s)")
    return len(df)


def verify() -> None:
    print("\nVerification (row counts in database):")
    with engine.connect() as conn:
        for table, _ in TABLES.values():
            n = conn.execute(text(f"SELECT COUNT(*) FROM {SCHEMA}.{table}")).scalar()
            print(f"  {SCHEMA}.{table:<30} {n:>8,}")


def main() -> None:
    check_files()
    test_connection()
    create_schema()
    for csv_name, (table, date_cols) in TABLES.items():
        load_table(csv_name, table, date_cols)
    verify()
    print("\nAll CSV files loaded successfully!")


if __name__ == "__main__":
    main()
