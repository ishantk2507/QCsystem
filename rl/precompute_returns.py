import pandas as pd 
import numpy as np
from data_pipeline.db import get_connection

def precompute_next_returns():

    dates_df = pd.read_csv('data/state_dates.csv', parse_dates=['signal_date'])
    dates = dates_df['signal_date'].tolist()

    from data_pipeline.config import TICKERS
    tickers_sorted = sorted(TICKERS)

    conn = get_connection()

    all_returns = pd.read_sql("""
        SELECT ticker, price_date, log_return
        FROM daily_returns
        WHERE price_date IN %(dates)s
        ORDER BY price_date, ticker;
    """, conn, params={'dates': tuple(dates)})

    conn.close()

    pivot = all_returns.pivot(index='price_date', columns='ticker', values='log_return')
    pivot = pivot[tickers_sorted]
    pivot = pivot.reindex(dates)

    next_returns = pivot.shift(-1).iloc[:-1].values

    np.save('data/precomputed_next_returns.npy', next_returns)
    print(f"Saved next_returns.npy with shape {next_returns.shape}")

if __name__ == "__main__":
    precompute_next_returns()
