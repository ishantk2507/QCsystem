import os
import numpy as np
import pandas as pd
import mlflow
import quantstats as qs
from stable_baselines3 import PPO
from rl.portfolio_env import PortfolioEnv
from data_pipeline.config import TICKERS

# ----------------------------------------------------------------------
# File paths – adjust these to match your actual filenames
# ----------------------------------------------------------------------
MODEL_PATH = "models/ppo_portfolio"
STATE_DATES_PATH = "data/state_dates.csv"                   # ✅ correct
RETURNS_MATRIX_PATH = "data/precomputed_next_returns.npy"   # ✅ from your precompute script
TEST_START_IDX = 630                                        # adjust to 2025 start
OUTPUT_DIR = "reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------
print("Loading PPO model...")
model = PPO.load(MODEL_PATH)

# ----------------------------------------------------------------------
# Load data & set up indices
# ----------------------------------------------------------------------
dates = pd.read_csv(STATE_DATES_PATH)["signal_date"]
returns_matrix = np.load(RETURNS_MATRIX_PATH)   # shape (T-1, 20)

# The returns_matrix[i] is the next-day return after state[i].
# The total number of steps we can take = returns_matrix.shape[0].
max_step_idx = returns_matrix.shape[0]           # last step index we can use
test_end_idx = max_step_idx                      # run to the very end of available returns

print(f"Total available return rows: {max_step_idx}")
print(f"Test period: state index {TEST_START_IDX} → {test_end_idx}")
print(f"Date range: {dates.iloc[TEST_START_IDX]} → {dates.iloc[test_end_idx-1] if test_end_idx < len(dates) else dates.iloc[-1]}")

# ----------------------------------------------------------------------
# Run PPO deterministic backtest
# ----------------------------------------------------------------------
test_env = PortfolioEnv(
    start_idx=TEST_START_IDX,
    end_idx=test_end_idx,
    train_mode=False,
    clip_reward=False,
    gamma=0.0,
)

obs, _ = test_env.reset()
done = False
ppo_rewards = []   # daily portfolio returns
ppo_weights = []   # weight vectors

while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, info = test_env.step(action)
    ppo_rewards.append(info["portfolio_return"])
    ppo_weights.append(info["weights"])

ppo_returns = pd.Series(ppo_rewards, name="PPO")
print(f"PPO days: {len(ppo_returns)}")

# ----------------------------------------------------------------------
# Equal‑weight benchmark (same dates, same assets)
# ----------------------------------------------------------------------
test_asset_returns = returns_matrix[TEST_START_IDX:test_end_idx]   # shape (N, 20)
equal_weight_rets = test_asset_returns.mean(axis=1)
equal_weight_returns = pd.Series(equal_weight_rets, name="EqualWeight")
print(f"Benchmark days: {len(equal_weight_returns)}")

# ----------------------------------------------------------------------
# Alignment & safety checks
# ----------------------------------------------------------------------
assert len(ppo_returns) == len(equal_weight_returns), "Length mismatch"
assert len(ppo_returns) > 0, "No PPO returns"

# Build date index – ensure it matches the length of the return series
date_index = pd.to_datetime(
    dates.iloc[TEST_START_IDX : TEST_START_IDX + len(ppo_returns)].values
)
ppo_returns.index = date_index
equal_weight_returns.index = date_index

# ----------------------------------------------------------------------
# Key diagnostics
# ----------------------------------------------------------------------
ppo_cum = (1 + ppo_returns).prod() - 1
ew_cum = (1 + equal_weight_returns).prod() - 1
print(f"\nPPO cumulative return: {ppo_cum:.4%}")
print(f"Equal‑Weight cumulative return: {ew_cum:.4%}")

# Average turnover
weights_df = pd.DataFrame(ppo_weights, columns=sorted(TICKERS))
print("\nTop 10 average weights:")
print(
    weights_df.mean()
    .sort_values(ascending=False)
    .head(10)
)

print("\nLargest position ever:")
print(weights_df.max().max())

print("\nSmallest position ever:")
print(weights_df.min().min())
avg_turnover = np.mean(np.abs(weights_df.diff()).sum(axis=1))
print(f"Average daily turnover: {avg_turnover:.4f}")

# ----------------------------------------------------------------------
# QuantStats analysis (use return series directly – no to_returns!)
# ----------------------------------------------------------------------
print("\nQuantStats metrics:")
sharpe = qs.stats.sharpe(ppo_returns, periods=252)
benchmark_sharpe = qs.stats.sharpe(equal_weight_returns, periods=252)
sortino = qs.stats.sortino(ppo_returns)
calmar = qs.stats.calmar(ppo_returns)
max_dd = qs.stats.max_drawdown(ppo_returns)
cagr = qs.stats.cagr(ppo_returns)
vol = qs.stats.volatility(ppo_returns)
benchmark_cagr = qs.stats.cagr(equal_weight_returns)


print(f"PPO Sharpe        : {sharpe:.4f}")
print(f"Benchmark Sharpe  : {benchmark_sharpe:.4f}")
print(f"Sortino           : {sortino:.4f}")
print(f"Calmar            : {calmar:.4f}")
print(f"Max Drawdown      : {max_dd:.4%}")
print(f"CAGR              : {cagr:.4%}")
print(f"Volatility        : {vol:.4%}")
print(
    f"Benchmark CAGR    : {benchmark_cagr:.4%}"
)

# Generate HTML report
report_path = os.path.join(OUTPUT_DIR, "backtest_report.html")
qs.reports.html(ppo_returns, benchmark=equal_weight_returns, output=report_path)
print(f"\nFull HTML report saved to {report_path}")

# ----------------------------------------------------------------------
# MLflow logging
# ----------------------------------------------------------------------
mlflow.set_experiment("QCS_Backtest")
with mlflow.start_run():
    mlflow.log_metrics({
        "test_sharpe": float(sharpe),
        "test_benchmark_sharpe": float(benchmark_sharpe),
        "test_sortino": float(sortino),
        "test_calmar": float(calmar),
        "test_max_drawdown": float(max_dd),
        "test_cagr": float(cagr),
        "test_volatility": float(vol),
        "test_avg_turnover": float(avg_turnover),
        "test_ppo_cum_return": float(ppo_cum),
        "test_ew_cum_return": float(ew_cum),
        "test_benchmark_cagr": float(benchmark_cagr)
    })
    mlflow.log_artifact(report_path)
    print("MLflow logging complete.")