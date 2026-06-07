-- Asset universe (static reference)
CREATE TABLE IF NOT EXISTS asset_universe (
    ticker VARCHAR(20) PRIMARY KEY,
    company_name VARCHAR(100),
    sector VARCHAR(50),
    industry VARCHAR(50),
    active BOOLEAN DEFAULT TRUE
);

-- Daily price data
CREATE TABLE IF NOT EXISTS ohlcv (
    ticker VARCHAR(20) NOT NULL,
    price_date DATE NOT NULL,
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION,
    adj_close DOUBLE PRECISION,
    volume BIGINT,
    PRIMARY KEY (ticker, price_date)
);

-- Derived log returns
CREATE TABLE IF NOT EXISTS daily_returns (
    ticker VARCHAR(20) NOT NULL,
    price_date DATE NOT NULL,
    log_return DOUBLE PRECISION,
    PRIMARY KEY (ticker, price_date)
);

-- Ingestion audit trail
CREATE TABLE IF NOT EXISTS ingestion_log (
    id BIGSERIAL PRIMARY KEY,
    run_timestamp TIMESTAMPTZ DEFAULT NOW(),
    mode VARCHAR(10) NOT NULL,  -- 'full' or 'incremental'
    tickers_processed TEXT[],
    rows_inserted INTEGER DEFAULT 0,
    rows_skipped INTEGER DEFAULT 0,
    duration_seconds DOUBLE PRECISION,
    error_message TEXT
);

-- For later: garch_signals, regime_states, etc.
CREATE TABLE IF NOT EXISTS garch_signals (
    ticker VARCHAR(20) NOT NULL,
    signal_date DATE NOT NULL,
    cond_volatility DOUBLE PRECISION,
    PRIMARY KEY (ticker, signal_date)
);

CREATE TABLE IF NOT EXISTS regime_states (
    state_date DATE PRIMARY KEY,
    regime INTEGER,
    prob_bear DOUBLE PRECISION,
    prob_bull DOUBLE PRECISION
);