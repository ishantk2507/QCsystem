import pandas as pd 
import numpy as np
from data_pipeline.db import get_connection
from data_pipeline.config import TICKERS

def load_observation(price_date, current_weights):
    """
    Given a date and current portfolio weights (dict ticker->float),
    return the 61-dim numpy array observation vector.
    """

    conn = get_connection()
    date_str = price_date.isoformat() if hasattr(price_date, 'isoformat') else str(price_date)

    garch_query = """
        SELECT ticker, cond_volatility
        FROM garch_signals
        WHERE signal_date = %s;  
    """
    garch_df = pd.read_sql(garch_query, conn, params=(date_str,))
    if garch_df.empty:
        conn.close()
        raise ValueError(f"No GARCH signals for {date_str}")
    garch_vols = garch_df.set_index('ticker')['cond_volatility'].to_dict()

    regime_query = """
        SELECT regime FROM regime_states WHERE state_date = %s;
    """
    regime_df = pd.read_sql(regime_query, conn, params=(date_str,))
    if regime_df.empty:
        conn.close()
        raise ValueError(f"No regime signal for {date_str}")
    regime_state = int(regime_df['regime'].iloc[0])

    returns_query = """
        SELECT ticker, price_date, log_return
        FROM daily_returns
        WHERE price_date <= %s
          AND price_date >= %s::date - INTERVAL '30 days'
        ORDER BY ticker, price_date DESC;
    """

    returns_df = pd.read_sql(returns_query, conn, params=(date_str, date_str))
    conn.close()

    returns_df['price_date'] = pd.to_datetime(returns_df['price_date'])
    momentum = {}
    for ticker in current_weights.keys():
        ticker_ret = returns_df[returns_df['ticker'] == ticker].sort_values('price_date', ascending=False)
        if len(ticker_ret) >=5:
            momentum[ticker] = ticker_ret['log_return'].head(5).sum()
        else:
            momentum[ticker] = 0.0
    
    # tickers_sorted = sorted(current_weights.keys())
    weights = np.array([current_weights[t] for t in TICKERS])
    garch = np.array([garch_vols.get(t, 0.0) for t in TICKERS])/100
    mom = np.array([momentum.get(t, 0.0) for t in TICKERS])
    regime = np.array([regime_state])

    obs = np.concatenate([weights, garch, regime, mom])
    assert len(obs) == 61, f"Observation vector should be 61-dim, got {len(obs)}"
    return obs

if __name__ == "__main__":
    import warnings

    warnings.filterwarnings(
        "ignore",
        message="pandas only supports SQLAlchemy"
    )

    weights = {
        ticker: 1/20
        for ticker in TICKERS
    }

    conn = get_connection()

    dates = pd.read_sql(
        """
        SELECT DISTINCT signal_date
        FROM garch_signals
        ORDER BY signal_date
        """,
        conn
    )

    conn.close()

    states = []

    for d in dates["signal_date"]:
        states.append(
            load_observation(d, weights)
        )

    state_matrix = np.array(states)

    print(state_matrix.shape)
    print(np.isnan(state_matrix).sum())

    np.save(
        "data/state_matrix.npy",
        state_matrix
    )
    dates["signal_date"].to_csv(
        "data/state_dates.csv",
        index=False
    )