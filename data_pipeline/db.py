import psycopg2
import psycopg2.extras
from data_pipeline.config import DB_CONFIG

def get_connection():
    """Establishes a connection to the PostgreSQL database."""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        return conn
    except Exception as e:
        print(f"Error connecting to database: {e}")
        raise

def execute_values(conn, sql, data, page_size=1000):
    """Bluk insert using execute_values for efficieny."""
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            sql,
            data,
            page_size=page_size
        )

def log_ingestion(mode, tickers, inserted, skipped, duration , error=None):
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO ingestion_log (mode, tickers_processed, rows_inserted, rows_skipped, duration_seconds, error_message)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (mode, tickers, inserted, skipped, duration, error))
    conn.commit()
    conn.close()

