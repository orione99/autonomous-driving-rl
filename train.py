import argparse
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from src.env.car_env import CarRacingEnv


class LiveProgressLogger(BaseCallback):
    """Stampa nel terminale un riepilogo sintetico di reward, sorpassi e durata ogni N step."""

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


def make_env(track_name: str = "track_gp", traffic: bool = True):
    def _init():
        torch.set_num_threads(1)
        return CarRacingEnv(
            track_name=track_name,
            render_mode=None,
            max_steps=5000,
            num_cars=1,
            target_laps=3,
            training_traffic=traffic,
            continuous=False,
        )

    return _init


def train_ppo(track_name: str, n_envs: int = 6, timesteps: int = 450_000) -> None:
    os.makedirs("./models/ppo_gp_best", exist_ok=True)
    os.makedirs("./logs/eval_ppo", exist_ok=True)

    train_env = VecMonitor(
        make_vec_env(make_env(track_name, traffic=True), n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    )
    eval_env = VecMonitor(
        make_vec_env(make_env(track_name, traffic=True), n_envs=1, vec_env_cls=SubprocVecEnv)
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/ppo_gp_best",
        log_path="./logs/eval_ppo",
        eval_freq=max(15_000 // n_envs, 1),
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )
    live_logger = LiveProgressLogger(log_freq=max(24_000 // n_envs, 1), algo_name="PPO-DISC")

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.012,
        policy_kwargs=dict(net_arch=[256, 128]),
        tensorboard_log="./logs/tensorboard/",
        device="cpu",
        verbose=0,
    )

    print(f"\n[1/2] Training PPO discreto 19D su '{track_name}' ({timesteps:,d} steps)...")
    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([eval_callback, live_logger]),
        tb_log_name="PPO_overtake",
        progress_bar=True,
    )
    model.save(f"models/ppo_{track_name}_final")

    train_env.close()
    eval_env.close()


def train_dqn(track_name: str, n_envs: int = 6, timesteps: int = 450_000) -> None:
    os.makedirs("./models/dqn_gp_best", exist_ok=True)
    os.makedirs("./logs/eval_dqn", exist_ok=True)

    train_env = VecMonitor(
        make_vec_env(make_env(track_name, traffic=True), n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    )
    eval_env = VecMonitor(
        make_vec_env(make_env(track_name, traffic=True), n_envs=1, vec_env_cls=SubprocVecEnv)
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/dqn_gp_best",
        log_path="./logs/eval_dqn",
        eval_freq=max(15_000 // n_envs, 1),
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )
    live_logger = LiveProgressLogger(log_freq=max(24_000 // n_envs, 1), algo_name="DQN-DISC")

    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        buffer_size=120_000,
        learning_starts=8_000,
        batch_size=128,
        gamma=0.99,
        tau=0.05,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.35,
        exploration_final_eps=0.02,
        policy_kwargs=dict(net_arch=[256, 128]),
        tensorboard_log="./logs/tensorboard/",
        device="cpu",
        verbose=0,
    )

    print(f"\n[2/2] Training DQN discreto 19D su '{track_name}' ({timesteps:,d} steps)...")
    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([eval_callback, live_logger]),
        tb_log_name="DQN_overtake",
        progress_bar=True,
    )
    model.save(f"models/dqn_{track_name}_final")

    train_env.close()
    eval_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Training Baseline Discreta 19D (PPO / DQN)")
    parser.add_argument("--algo", choices=["ppo", "dqn", "all"], default="all")
    parser.add_argument("--track", default="track_gp", help="Nome pista o 'multi'")
    parser.add_argument("--envs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=450_000)
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    torch.set_num_threads(2)

    if args.algo in ("ppo", "all"):
        train_ppo(args.track, n_envs=args.envs, timesteps=args.steps)
    if args.algo in ("dqn", "all"):
        train_dqn(args.track, n_envs=args.envs, timesteps=args.steps)

    print("\n[OK] Baseline discreta 19D completata.")


if __name__ == "__main__":
    main()