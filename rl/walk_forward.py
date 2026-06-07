import os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from rl.portfolio_env import PortfolioEnv

def walk_forward_eval(
    windows,
    state_matrix_path="data/state_matrix.npy",
    returns_path="data/precomputed_next_returns.npy",
    dates_path="data/state_dates.csv",
    total_timesteps=50_000,
    env_kwargs=None,
    ppo_kwargs=None,
    save_models=True,
    model_dir="models/walk_forward",
):
    if env_kwargs is None:
        env_kwargs = {}
    if ppo_kwargs is None:
        ppo_kwargs = {}

    default_ppo = {
        "learning_rate": 3e-4,
        "n_steps": 512,
        "batch_size": 64,
        "gamma": 0.99,
        "ent_coef": 0.001,
    }
    default_ppo.update(ppo_kwargs)

    dates = pd.read_csv(dates_path)["signal_date"]
    results = []

    for i, (train_end, test_start, test_end) in enumerate(windows):
        train_period = f"{dates.iloc[0]} → {dates.iloc[train_end-1]}"
        test_period = f"{dates.iloc[test_start]} → {dates.iloc[test_end-1]}"
        print(f"\n=== Window {i+1} ===")
        print(f"Train: {train_period}")
        print(f"Test : {test_period}")

        # ---- Train ----
        train_env = PortfolioEnv(
            start_idx=0,
            end_idx=train_end,
            train_mode=True,
            clip_reward=False,
            gamma=0.0,
            **env_kwargs,
        )
        train_env = Monitor(train_env)
        train_env = DummyVecEnv([lambda: train_env])

        model = PPO("MlpPolicy", train_env, verbose=0, seed=42, **default_ppo)
        model.learn(total_timesteps=total_timesteps)

        if save_models:
            os.makedirs(model_dir, exist_ok=True)
            model.save(f"{model_dir}/wf_window_{i+1}")

        # ---- Test ----
        test_env = PortfolioEnv(
            start_idx=test_start,
            end_idx=test_end,
            train_mode=False,
            clip_reward=False,
            gamma=0.0,
            **env_kwargs,
        )

        obs, _ = test_env.reset()
        done = False
        port_rets = []
        turnovers = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = test_env.step(action)
            port_rets.append(info["portfolio_return"])
            turnovers.append(info["turnover"])

        port_rets = pd.Series(port_rets, name="PPO")
        avg_turnover = np.mean(turnovers)

        # ---- Benchmark ----
        bench_rets = test_env.next_returns[test_start:test_end].mean(axis=1)
        bench_rets = bench_rets[:len(port_rets)]
        bench_rets = pd.Series(bench_rets, name="EqualWeight")
        assert len(bench_rets) == len(port_rets), "Benchmark length mismatch"

        # ---- Metrics ----
        port_cum = (1 + port_rets).prod() - 1
        bench_cum = (1 + bench_rets).prod() - 1
        port_sharpe = np.sqrt(252) * port_rets.mean() / port_rets.std() if port_rets.std() > 0 else 0
        bench_sharpe = np.sqrt(252) * bench_rets.mean() / bench_rets.std() if bench_rets.std() > 0 else 0
        alpha = port_cum - bench_cum

        equity = (1 + port_rets).cumprod()
        rolling_max = equity.cummax()
        max_dd = (equity / rolling_max - 1).min()

        years = len(port_rets) / 252
        cagr = (1 + port_cum) ** (1 / years) - 1 if years > 0 else 0

        results.append({
            "window": i + 1,
            "train_period": train_period,
            "test_period": test_period,
            "cum_return": port_cum,
            "benchmark_return": bench_cum,
            "alpha": alpha,
            "sharpe": port_sharpe,
            "benchmark_sharpe": bench_sharpe,
            "max_drawdown": max_dd,
            "cagr": cagr,
            "avg_turnover": avg_turnover,
            "days": len(port_rets),
        })

        print(f"PPO Cum: {port_cum:.4%}  |  Bench Cum: {bench_cum:.4%}  |  Alpha: {alpha:.4%}  |  MaxDD: {max_dd:.2%}")

    return pd.DataFrame(results)


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # 1. Identify year boundaries
    # ------------------------------------------------------------------
    dates_df = pd.read_csv("data/state_dates.csv")
    for yr in [2022, 2023, 2024, 2025, 2026]:
        match = dates_df[dates_df["signal_date"].str.startswith(str(yr))]
        if not match.empty:
            idx = match.index[0]
            print(f"Year {yr} → index {idx}  ({match.iloc[0]['signal_date']})")

    # ------------------------------------------------------------------
    # 2. Windows aligned to real calendar years
    # ------------------------------------------------------------------
    IDX_2024 = 384
    IDX_2025 = 630
    IDX_2026 = 879
    windows = [
        (IDX_2024, IDX_2024, IDX_2025),   # train → end of 2023, test = 2024
        (IDX_2025, IDX_2025, IDX_2026),   # train → end of 2024, test = 2025
        (IDX_2026, IDX_2026, 982),        # train → end of 2025, test = 2026 YTD
    ]

    # ------------------------------------------------------------------
    # 3. Run walk-forward
    # ------------------------------------------------------------------
    df = walk_forward_eval(
        windows,
        total_timesteps=100_000,
        env_kwargs={
            "max_single_weight": 0.10,
            "cost_per_turnover": 0.005,
        },
        ppo_kwargs={
            "learning_rate": 3e-4,
            "n_steps": 512,
            "batch_size": 64,
            "gamma": 0.99,
        },
    )

    # ------------------------------------------------------------------
    # 4. Display results (correct formatting: % for returns, plain for ratios)
    # ------------------------------------------------------------------
    pct_cols = ["cum_return", "benchmark_return", "alpha", "max_drawdown", "cagr", "avg_turnover"]
    ratio_cols = ["sharpe", "benchmark_sharpe"]
    int_cols = ["window", "days"]
    str_cols = ["train_period", "test_period"]

    print("\n=== Final Walk‑Forward Summary ===")
    # Header
    header = f"{'W':<3} {'Train Period':<25} {'Test Period':<25} {'CumRet':>7} {'BenchRet':>7} {'Alpha':>7} {'Sharpe':>7} {'MaxDD':>7} {'CAGR':>7} {'Turn':>6} {'Days':>5}"
    print(header)
    for _, row in df.iterrows():
        print(f"{row['window']:<3} {row['train_period']:<25} {row['test_period']:<25} "
              f"{row['cum_return']:7.4%} {row['benchmark_return']:7.4%} {row['alpha']:7.4%} "
              f"{row['sharpe']:7.3f} {row['max_drawdown']:7.2%} {row['cagr']:7.2%} "
              f"{row['avg_turnover']:6.2%} {row['days']:5d}")

    print("\n--- Averages ---")
    print(f"Average Alpha          : {df['alpha'].mean():.4%}")
    print(f"Average Sharpe         : {df['sharpe'].mean():.4f}")
    print(f"Positive Alpha Windows : {(df['alpha'] > 0).sum()} / {len(df)}")

    if (df["alpha"] > 0).all():
        print("\n✅ All windows show positive alpha – strategy appears robust.")
    elif (df["alpha"] > 0).sum() / len(df) >= 2/3:
        print("\n⚠️  Most windows positive, but check the outlier.")
    else:
        print("\n❌ Alpha inconsistent – likely overfit or market regime shift.")