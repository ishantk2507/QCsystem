import pandas as pd 
import numpy as np 
from datetime import datetime
from arch import arch_model
from data_pipeline.db import get_connection
from psycopg2.extras import execute_values

def fetch_returns(conn):
    """Load daily_returns ordered by ticker, date."""
    query = """SELECT ticker, price_date, log_return
               FROM daily_returns
               ORDER BY ticker, price_date;
        """
    return pd.read_sql(query, conn, parse_dates=['price_date'])

def fit_garch__for_ticker(returns_series, window=252,refit_interval=21):
    volas = {}
    for i in range(window, len(returns_series), refit_interval):
        train = returns_series[i-window:i]*100
        if len(train) < window:
            continue
        try:
            model = arch_model(train, vol='Garch', p=1, q=1, dist='normal')
            res = model.fit(disp='off')
            forecast = res.forecast(horizon=1, reindex=False)
            cond_vol = float(np.sqrt(forecast.variance.values[-1, 0])*np.sqrt(252)) 
            end_idx = min(i + refit_interval, len(returns_series))
            for j in range(i, end_idx):
                volas[returns_series.index[j]] = float(cond_vol)
        except Exception as e:
            print(f"GARCH failed at index {i}: {e}")
            volas[returns_series.index[i]] = np.nan
    return pd.Series(volas, name="cond_volatility").dropna()

def build_garch_signals():
    conn = get_connection()
    df = fetch_returns(conn)

    signals = []
    for ticker, group in df.groupby('ticker'):
        ts = group.set_index('price_date')['log_return'].sort_index()
        if len(ts)<252:
            print(f"Skipping {ticker} due to insufficient data")
            continue
        print(f"Processing {ticker}....")
        volas = fit_garch__for_ticker(ts)
        for date, vol in volas.items():
            signals.append((ticker, date.date(), vol))
    
    if signals:
        with conn.cursor() as cur:
            sql = """
                INSERT INTO garch_signals (
                    ticker,
                    signal_date,
                    cond_volatility
                )
                VALUES %s
                ON CONFLICT (ticker, signal_date)
                DO UPDATE SET
                    cond_volatility = EXCLUDED.cond_volatility
                """
            execute_values(cur, sql, signals)
            conn.commit()
        print(f"Inserted/updated {len(signals)} volatility records.")
    else:
        print("No signals generated.")
    
    conn.close()

if __name__ == "__main__":
    build_garch_signals()
    