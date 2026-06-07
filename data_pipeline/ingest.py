import time 
import pandas as pd 
import numpy as np 
import yfinance as yf
from datetime import datetime, timedelta
from db import get_connection, execute_values, log_ingestion
from config import TICKERS, LOOKBACK_YEARS

def fetch_historical_data(tickers, start_date, end_date):
    """Fectch historical data for a given ticker and date range."""
    print("Downloading data...")
    df = yf.download(tickers, start=start_date, end=end_date, group_by='ticker', auto_adjust=False)
    return df

def process_and_upsert(df):
    conn = get_connection()
    cursor = conn.cursor()
    start_time = datetime.now()
    rows_inserted = 0
    rows_skipped = 0
    error_message = None

    try:
        for ticker in TICKERS:
            try:
                data = df[ticker].copy()
            except KeyError:
                print(f"Warning:No data for {ticker}")
                continue
            if 'Close' not in data.columns:
                continue
            adj_col = 'Adj Close' if 'Adj Close' in data.columns else 'Close'
            data['adj_close'] = data[adj_col]

            ohlcv_rows = []
            for idx, row in data.iterrows():
                if pd.isna(row['adj_close']):
                    continue
                ohlcv_rows.append((
                ticker,
                idx.date(),
                float(row['Open']) if pd.notna(row['Open']) else None,
                float(row['High']) if pd.notna(row['High']) else None,
                float(row['Low']) if pd.notna(row['Low']) else None,
                float(row['Close']) if pd.notna(row['Close']) else None,
                float(row[adj_col]) if pd.notna(row[adj_col]) else None,
                int(row['Volume']) if pd.notna(row['Volume']) else 0
            ))

            sql_ohlcv = """
                INSERT INTO ohlcv (ticker, price_date, open, high, low, close, adj_close, volume)
                VALUES %s
                ON CONFLICT (ticker, price_date) DO NOTHING
                """
            
            if ohlcv_rows:
                execute_values(conn, sql_ohlcv, ohlcv_rows)
                rows_inserted += len(ohlcv_rows)

            adj_close_series = data['adj_close'].dropna()
            log_returns = np.log(adj_close_series / adj_close_series.shift(1))
            return_rows = []
            for dt , ret in log_returns.items():
                if pd.notna(ret) and np.isfinite(ret):
                    return_rows.append((ticker, dt.date(), float(ret)))

            sql_returns = """
                INSERT INTO daily_returns (ticker, price_date, log_return)
                VALUES %s
                ON CONFLICT (ticker, price_date) DO NOTHING
            """
            if return_rows:
                execute_values(conn, sql_returns, return_rows)
                rows_inserted += len(return_rows)

        conn.commit()
        duration = (datetime.now() - start_time).total_seconds()
        log_ingestion(
            mode='full', 
            tickers = TICKERS, 
            inserted=rows_inserted,
            skipped=rows_skipped,
            duration=duration,
        )
        print(f"Ingestion complete. Inserted ~{rows_inserted} rows in {duration:.2f} sec.")
    except Exception as e:
        conn.rollback()
        error_message = str(e)
        duration = (datetime.now() - start_time).total_seconds()
        log_ingestion(
            mode='full', 
            tickers = TICKERS, 
            inserted=rows_inserted,
            skipped=rows_skipped,
            duration=duration,
            error=error_message
        )
        print(f"Ingestion failed. Error: {error_message}")
    finally:
        conn.close()

def seed_asset_universe():
    """Insert static ticker metadata. We'll use a simple mapping."""

    sector_map ={
        "RELIANCE.NS": ("Reliance Industries", "Energy"),
        "TCS.NS": ("Tata Consultancy Services", "IT"),
        "HDFCBANK.NS": ("HDFC Bank", "Financial Services"),
        "INFY.NS": ("Infosys", "IT"),
        "ICICIBANK.NS": ("ICICI Bank", "Financial Services"),
        "KOTAKBANK.NS": ("Kotak Mahindra Bank", "Financial Services"),
        "LT.NS": ("Larsen & Toubro", "Construction"),
        "SBIN.NS": ("State Bank of India", "Financial Services"),
        "BHARTIARTL.NS": ("Bharti Airtel", "Telecom"),
        "ITC.NS": ("ITC Limited", "FMCG"),
        "HINDUNILVR.NS": ("Hindustan Unilever", "FMCG"),
        "AXISBANK.NS": ("Axis Bank", "Financial Services"),
        "BAJFINANCE.NS": ("Bajaj Finance", "Financial Services"),
        "WIPRO.NS": ("Wipro", "IT"),
        "TITAN.NS": ("Titan Company", "Consumer Discretionary"),
        "MARUTI.NS": ("Maruti Suzuki", "Automobile"),
        "SUNPHARMA.NS": ("Sun Pharmaceutical", "Healthcare"),
        "ULTRACEMCO.NS": ("Ultratech Cement", "Cement"),
        "ASIANPAINT.NS": ("Asian Paints", "Consumer Discretionary"),
        "HCLTECH.NS": ("HCL Technologies", "IT")
    }

    conn = get_connection()
    with conn.cursor() as cur:
        for ticker, (name, sector) in sector_map.items():
            cur.execute("""
                INSERT INTO asset_universe (ticker, company_name, sector, industry, active)
                VALUES (%s, %s, %s, %s, TRUE)
                ON CONFLICT (ticker) DO NOTHING
            """, (ticker, name, sector, sector))
    conn.commit()
    conn.close()
    print("Asset universe seeded.")

if __name__ == "__main__":
    seed_asset_universe()
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=LOOKBACK_YEARS*365)
    df = fetch_historical_data(TICKERS, start_date, end_date)
    process_and_upsert(df)