import argparse
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.env.car_env import CarRacingEnv


class LiveProgressLogger(BaseCallback):
    """Stampa nel terminale un riepilogo sintetico dell'andamento ogni N step."""

    def __init__(self, log_freq: int, algo_name: str):
        super().__init__()
        self.log_freq = log_freq
        self.algo_name = algo_name
        self._ep_overtakes: list[int] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if done and "overtakes" in info:
                self._ep_overtakes.append(int(info["overtakes"]))
                if len(self._ep_overtakes) > 100:
                    self._ep_overtakes.pop(0)

        if self.n_calls % self.log_freq == 0:
            ep_buf = self.model.ep_info_buffer
            if ep_buf:
                mean_rew = sum(ep["r"] for ep in ep_buf) / len(ep_buf)
                mean_len = sum(ep["l"] for ep in ep_buf) / len(ep_buf)
                mean_ovt = (
                    sum(self._ep_overtakes) / len(self._ep_overtakes)
                    if self._ep_overtakes
                    else 0.0
                )
                print(
                    f"[{self.algo_name}] Step {self.num_timesteps:>7,d} | "
                    f"Reward medio (ultimi {len(ep_buf)} ep): {mean_rew:+7.1f} | "
                    f"Sorpassi medi: {mean_ovt:4.2f} | "
                    f"Durata media: {mean_len:6.0f} step"
                )
        return True


def make_train_env():
    torch.set_num_threads(1)
    return CarRacingEnv(
        track_name="multi",
        render_mode=None,
        max_steps=4000,
        num_cars=1,
        target_laps=3,
        training_traffic=True,
        continuous=True,
    )


def make_eval_env():
    torch.set_num_threads(1)
    return CarRacingEnv(
        track_name="track_unseen",
        render_mode=None,
        max_steps=4000,
        num_cars=1,
        target_laps=3,
        training_traffic=True,
        continuous=True,
    )


def train_sac(n_envs: int = 6, total_timesteps: int = 450_000) -> None:
    os.makedirs("./models/sac_multi_best", exist_ok=True)
    os.makedirs("./logs/eval_sac", exist_ok=True)

    train_env = make_vec_env(make_train_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_eval_env, n_envs=1, vec_env_cls=SubprocVecEnv)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/sac_multi_best",
        log_path="./logs/eval_sac",
        eval_freq=max(15_000 // n_envs, 1),
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )
    live_logger = LiveProgressLogger(log_freq=max(24_000 // n_envs, 1), algo_name="SAC")

    model = SAC(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        buffer_size=250_000,
        learning_starts=10_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(64, "step"),
        gradient_steps=32,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log="./logs/tb_continuous/",
        device="cpu",
        verbose=0,
    )
    print("\n[TRAINING] Avvio Soft Actor-Critic (SAC) 19D su 3 circuiti + test Zero-Shot...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList([eval_callback, live_logger]),
        tb_log_name="SAC_multi",
        progress_bar=True,
    )
    model.save("./models/sac_multi_final")

    train_env.close()
    eval_env.close()


def train_ppo_continuous(n_envs: int = 6, total_timesteps: int = 450_000) -> None:
    os.makedirs("./models/ppo_cont_multi_best", exist_ok=True)
    os.makedirs("./logs/eval_ppo_cont", exist_ok=True)

    train_env = make_vec_env(make_train_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_eval_env, n_envs=1, vec_env_cls=SubprocVecEnv)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/ppo_cont_multi_best",
        log_path="./logs/eval_ppo_cont",
        eval_freq=max(15_000 // n_envs, 1),
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )
    live_logger = LiveProgressLogger(log_freq=max(24_000 // n_envs, 1), algo_name="PPO")

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        tensorboard_log="./logs/tb_continuous/",
        device="cpu",
        verbose=0,
    )

    print("\n[TRAINING] Avvio PPO Continuo 19D su 3 circuiti + test Zero-Shot...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList([eval_callback, live_logger]),
        tb_log_name="PPO_cont_multi",
        progress_bar=True,
    )
    model.save("./models/ppo_cont_multi_final")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training Continuo Multi-Pista (SAC / PPO)")
    parser.add_argument("--algo", choices=["sac", "ppo", "all"], default="all")
    parser.add_argument("--envs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=450_000)
    args = parser.parse_args()

    torch.set_num_threads(2)
    if args.algo in ("sac", "all"):
        train_sac(n_envs=args.envs, total_timesteps=args.steps)
    if args.algo in ("ppo", "all"):
        train_ppo_continuous(n_envs=args.envs, total_timesteps=args.steps)