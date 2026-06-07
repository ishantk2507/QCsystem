import os 
import numpy as np 
import mlflow 
import mlflow.pyfunc
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy 

from rl.portfolio_env import PortfolioEnv

class MLflowLoggingCallback(BaseCallback):
    """
    Logs episode rewards, Sharpe ratio, and drawdown to MLflow every `log_freq` steps.
    """

    def __init__(self, eval_freq=5000, verbose=0):
        super().__init__(verbose)
        self.eval_freq = eval_freq

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            # Gather recent episode rewards from monitor
            if len(self.model.ep_info_buffer) > 0:
                ep_rewards = [info['r'] for info in self.model.ep_info_buffer ]
                ep_lengths = [info['l'] for info in self.model.ep_info_buffer ]
                mlflow.log_metrics({
                    "mean_episode_reward" : float(np.mean(ep_rewards)),
                    "mean_episode_length": float(np.mean(ep_lengths)),
                    "max_episode_reward" : float(np.max(ep_rewards)),
                    "min_episode_reward" : float(np.min(ep_rewards))
                }, step=self.n_calls)
        return True
    
class PPOWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        """
        This runs automatically when the model is deployed/loaded by MLflow.
        It pulls the saved model file from the artifacts directory.
        """
        # 'model_path' is defined in the artifacts dictionary when we log
        model_binary_path = context.artifacts["model_path"]
        
        # Load the clean, static weights into a brand new PPO instance
        self.model = PPO.load(model_binary_path)

    def predict(self, context, model_input):
        # model_input might come in as a pandas DataFrame from MLflow server; 
        # convert it to a numpy array if necessary for SB3
        obs = model_input.to_numpy() if hasattr(model_input, "to_numpy") else model_input
        
        action, _ = self.model.predict(obs, deterministic=True)
        return action
    

    
def train_ppo(
        train_start_idx = 0, train_end_idx = 750,
        valid_start_idx = 750 , valid_end_idx = 900,
        total_timesteps = 300_000, learning_rate = 3e-4, 
        n_steps = 512, batch_size= 64, gamma = 0.99, ent_coef = 0.01,
        seed =42
):
    """
    Train a PPO agent on the portfolio env
    """

    train_env = PortfolioEnv(
        start_idx=train_start_idx,
        end_idx=train_end_idx,
        train_mode=True,
        clip_reward=False,
        gamma=0.0,
        max_single_weight=0.10,
        cost_per_turnover=0.005,    # trial value
        entropy_coef=0.001)
    
    train_env = Monitor(train_env)
    train_env = DummyVecEnv([lambda: train_env])

    print(f"Observation space: {train_env.observation_space.shape}")
    print(f"Action space: {train_env.action_space.shape}")
    print(f"Train steps: {train_end_idx - train_start_idx}")
    print(f"Validation steps: {valid_end_idx - valid_start_idx}")

    policy_kwargs = dict(
        net_arch=[256, 256]
    )

    model = PPO(
        "MlpPolicy", train_env , policy_kwargs=policy_kwargs, 
        learning_rate=learning_rate,
        n_steps=n_steps, batch_size=batch_size,
        gamma=gamma, ent_coef=ent_coef, verbose=1,
        seed=seed, tensorboard_log = "./ppo_tensorboard/"
        )
    
    mlflow.set_experiment("QCS_PPO_Portfolio")
    with mlflow.start_run():
        mlflow.log_params({
            "train_start_idx": train_start_idx,
            "train_end_idx" : train_end_idx,
            "total_timesteps": total_timesteps,
            "learning_rate": learning_rate,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "gamma" : gamma,
            "ent_coef": ent_coef,
            "seed": seed
        })

        callback = MLflowLoggingCallback(eval_freq=5000)
        model.learn(
            total_timesteps=total_timesteps,
            callback= callback,
            progress_bar=True
        )

        # 1. Save the model binaries locally
        os.makedirs("models", exist_ok=True)
        local_zip_path = "models/ppo_portfolio.zip"
        model.save(local_zip_path.replace(".zip", "")) # SB3 appends .zip automatically
        
        # 2. Log the raw zip file as a general run artifact (Optional, but good for backup)
        mlflow.log_artifact(local_zip_path, artifact_path="model_backups")

        # 3. Create the artifact map pointing to the local zip file
        artifacts_dict = {
            "model_path": local_zip_path
        }

        # 4. Log the PyFunc model correctly using named arguments
        mlflow.pyfunc.log_model(
            name="portfolio_ppo_model",        # Explicitly names the logged model flavor
            python_model=PPOWrapper(),          # Passes your wrapper blueprint
            artifacts=artifacts_dict,          # Links the zip file path so load_context can find it
            input_example=np.zeros((1, 61), dtype=np.float32) # Matches your environment's float32 dtype
        )

        valid_env = PortfolioEnv(
            start_idx=valid_start_idx, end_idx=valid_end_idx,
            train_mode=False, clip_reward=False,
            gamma=0.0
            )
        
        valid_env = DummyVecEnv([lambda: valid_env])
        mean_reward, std_reward = evaluate_policy(
            model, valid_env, 
            n_eval_episodes= 5, deterministic=True)
    
        mlflow.log_metrics({
            "val_mean_reward": float(mean_reward),
            "val_std_reward": float(std_reward),
            "validation_sharpe_proxy": float(mean_reward / (std_reward + 1e-8))
        })

        print(f"Validation mean rewards: {mean_reward:.4f} +/- {std_reward:.4f}")





    
if __name__ == "__main__":
    train_ppo()