from sqlalchemy import create_engine, text
import pandas as pd

from src.config import RAW_DATA_PATH, DB_PATH, LOAN_STATUS_MAP, TARGET_COLUMN


def load_csv_to_sqlite(csv_path=None, db_path=None, table_name="loans", chunksize=50000):
    csv_path = csv_path or RAW_DATA_PATH
    db_path = db_path or DB_PATH

    print(f"Reading CSV: {csv_path}")
    engine = create_engine(f"sqlite:///{db_path}")

    first_chunk = True
    for chunk in pd.read_csv(csv_path, low_memory=False, chunksize=chunksize):
        if TARGET_COLUMN not in chunk.columns and "loan_status" in chunk.columns:
            chunk[TARGET_COLUMN] = chunk["loan_status"].map(LOAN_STATUS_MAP).fillna(0).astype(int)

        chunk.to_sql(table_name, engine, if_exists="append" if not first_chunk else "replace", index=False)
        print(f"  Inserted {len(chunk)} rows...")
        first_chunk = False

    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
        total = result.scalar()
        result = conn.execute(text(f"SELECT AVG({TARGET_COLUMN}) FROM {table_name}"))
        default_rate = result.scalar()

    print(f"\nSQLite DB created at: {db_path}")
    print(f"Table: {table_name}")
    print(f"Total rows: {total}")
    print(f"Default rate: {default_rate:.2%}")
    return engine


def run_sql_query(query, engine=None, db_path=None):
    if engine is None:
        engine = create_engine(f"sqlite:///{db_path or DB_PATH}")
    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn)


if __name__ == "__main__":
    load_csv_to_sqlite()
