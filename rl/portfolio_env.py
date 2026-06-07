import gymnasium as gym
import numpy as np
from gymnasium import spaces
import pandas as pd

class PortfolioEnv(gym.Env):
    """
    A Gymnasium environment for portfolio allocation using precomputed observations
    and next-day returns.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, state_matrix_path="data/state_matrix.npy", 
                 next_returns_path="data/precomputed_next_returns.npy",
                 dates_path="data/state_dates.csv", 
                 tickers=None, initial_weights=None,
                 cost_per_turnover=0.002,
                 entropy_coef=0.0,
                 max_single_weight=0.10,
                 start_idx= 0, end_idx=None,
                 train_mode= False, 
                 gamma=0.001, clip_reward=True):
        super().__init__()

        self.state_matrix = np.load(state_matrix_path)
        self.next_returns = np.load(next_returns_path)
        self.dates = pd.read_csv(dates_path)['signal_date']
        self.cost_per_turnover = cost_per_turnover
        self.gamma = gamma
        self.clip_reward = clip_reward 
        self.entropy_coef = entropy_coef
        self.max_single_weight = max_single_weight

        if tickers is None:
            from data_pipeline.config import TICKERS
            self.tickers = sorted(TICKERS)
        else:
            self.tickers = sorted(tickers)

        self.n_assets = len(self.tickers)

        total_steps = len(self.state_matrix) - 1
        self.start_idx = max(0, start_idx)
        self.end_idx = min(total_steps , end_idx) if end_idx is not None else total_steps

        if self.end_idx <= self.start_idx:
            raise ValueError(f"end_idx must be greater than start_idx.Got start_idx={self.start_idx}, end_idx={self.end_idx}")

        self.action_space = spaces.Box(low=-10, high=10, shape=(self.n_assets,)
                                       ,dtype=np.float32)
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.state_matrix.shape[1],), dtype=np.float32)

        self.initial_weights = initial_weights if initial_weights is not None else np.ones(self.n_assets) / self.n_assets

        self.current_step = self.start_idx
        self.weights = self.initial_weights.copy()
        self.portfolio_returns = []
        
        self.train_mode = train_mode
        assert (
            len(self.next_returns)
            == len(self.state_matrix) - 1
        ), "State/return alignment mismatch"

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if self.train_mode:
            self.current_step = self.np_random.integers(self.start_idx, self.end_idx - 50)
        else:
            self.current_step = self.start_idx
        self.weights = self.initial_weights.copy()
        self.portfolio_returns = []
        obs = self._get_observation()
        return obs, {}
    
    def step(self, action):

        # Softmax as before
        logits = np.clip(action, -10, 10)
        # logits = logits - np.max(logits)
        # new_weights = np.exp(logits) / np.sum(np.exp(logits))

        # Cap and renormalise
        max_w = getattr(self, 'max_single_weight', 0.10)   # can be set in __init__
        new_weights = np.exp(logits)
        new_weights /= new_weights.sum()

        while np.any(new_weights > max_w):
            excess = np.maximum(new_weights - max_w, 0)
            new_weights = np.minimum(new_weights, max_w)

            redistribute = excess.sum()

            eligible = new_weights < max_w

            new_weights[eligible] += (
                redistribute *
                new_weights[eligible] /
                new_weights[eligible].sum()
            )

        assert np.isclose(np.sum(new_weights), 1.0), f"Weights should sum to 1, got {np.sum(new_weights)}"
        assert np.all(new_weights >=0)


        next_ret = self.next_returns[self.current_step]
        port_return = np.dot(new_weights, next_ret)

        self.portfolio_returns.append(port_return)

        turnover = np.sum(np.abs(new_weights - self.weights))
        transcation_cost = self.cost_per_turnover * turnover
        reward = port_return - transcation_cost
        if hasattr(self, 'entropy_coef') and self.entropy_coef > 0:
            entropy = -np.sum(new_weights * np.log(new_weights + 1e-8))
            reward += self.entropy_coef * entropy  

        if self.clip_reward:
            reward = np.clip(reward, -0.03, 0.03)

        self.weights = new_weights
        self.current_step += 1
        done = self.current_step >= self.end_idx
        truncated = False

        obs = self._get_observation() if not done else np.zeros(self.observation_space.shape[0], dtype=np.float32)

        info = {
            "portfolio_return": port_return,
            "transaction_cost": transcation_cost,
            "turnover": turnover,
            "weights": new_weights
        }

        return obs, reward, done, truncated, info
    
    def _get_observation(self):
        """
        Replace the first 20 entries of the precomputed state 
        (which are placeholder weights)
        with the agent's actual current weights.
        """
        obs = self.state_matrix[self.current_step].copy()
        obs[:self.n_assets] = self.weights
        return obs.astype(np.float32)
    
if __name__ == "__main__":

    env = PortfolioEnv(start_idx=0, end_idx=100, train_mode=True)

    obs, _ = env.reset()
    assert obs.shape == (61,), f"Obs shape {obs.shape}"
    assert np.isclose(np.sum(obs[:20]), 1.0), "Weights sum not 1"

    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, _, info = env.step(action)
        print(f"Step {i}: reward={reward:.4f}, port_return={info['portfolio_return']:.4f}, cost={info['transaction_cost']:.4f}, done={done}")
        assert np.isfinite(reward)
        assert not done
    print("Environment test passed.")
