import pandas as pd
import numpy as np
from datetime import datetime
import statsmodels.api as sm
from data_pipeline.db import get_connection
from psycopg2.extras import execute_values

def fetch_market_returns(conn):
    """
    Aggregate daily market returns into one portfolio-level series.
    Uses an equal-weighted average of all available tickers per day.
    """

    query ="""
        SELECT price_date, AVG(log_return) as market_returns
        FROM daily_returns
        WHERE log_return IS NOT NULL
        GROUP BY price_date
        ORDER BY price_date;  
    """
    df = pd.read_sql(query, conn, parse_dates=['price_date'])
    df.set_index('price_date', inplace=True)
    return df['market_returns'].dropna()

def fit_markov_switching(series, k_regimes=2):
    """
    Fit a Markov Switching model on the market return series.
    Returns a DataFrame with regime (0=Bear, 1=Bull) and probabilities.
    """
    series_std = (
        series - series.mean()
        )/ series.std()

    model = sm.tsa.MarkovRegression(series_std, k_regimes=k_regimes, trend='c', switching_variance=True)

    res = model.fit(search_reps=10, maxiter=1000, disp=False)
    print(res.summary())
    prob_regimes = res.smoothed_marginal_probabilities
    try:
        means = res.regime_means
    except AttributeError:
        params = res.params
        means = np.array([params.get(f"const_{r}", 0) for r in range(k_regimes)])

    bull_regime = np.argmax(means)
    most_likely = np.argmax(prob_regimes.values, axis=1)
    regime = (
        most_likely == bull_regime
    ).astype(int)

    result = pd.DataFrame({
        'state_date':series.index,
        'regime': regime,
        'prob_bear': prob_regimes.iloc[:, 1 - bull_regime].values,
        'prob_bull': prob_regimes.iloc[:, bull_regime].values
    })
    return result


def build_regime_signals():
    conn = get_connection()
    market_ret = fetch_market_returns(conn)

    if len(market_ret) < 500:
        print("Warning: less than 500 data points. Markov model may be unstable.")

    print("Fitting Markov Switching model...")
    regime_df = fit_markov_switching(market_ret)

    print("\nFirst 5 rows of regime detection:")
    print(regime_df.head())
    print("\nRegime counts:")
    print(regime_df['regime'].value_counts())

    rows = [
        (
            row.state_date.date(),
            int(row.regime),
            float(row.prob_bear),
            float(row.prob_bull)
        )
        for _, row in regime_df.iterrows()
    ]

    with conn.cursor() as cur:
        sql = """
            INSERT INTO regime_states (state_date, regime, prob_bear, prob_bull)
            VALUES %s
            ON CONFLICT (state_date) DO UPDATE
            SET regime = EXCLUDED.regime,
                prob_bear = EXCLUDED.prob_bear,
                prob_bull = EXCLUDED.prob_bull
        """
        execute_values(cur, sql, rows)
    conn.commit()
    conn.close()
    print(f"\nInserted/updated {len(rows)} regime records.")

if __name__ == "__main__":
    build_regime_signals()