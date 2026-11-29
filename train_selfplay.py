import os
import shutil

os.environ["SDL_VIDEODRIVER"] = "dummy"

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.env.car_env import CarRacingEnv


POOL_DIR = "./models/selfplay_pool"
ARCHIVE_DIR = "./models/_archive_selfplay_pool"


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


class SelfPlayPoolCallback(BaseCallback):
    """Salva periodicamente una copia congelata del modello nel pool degli avversari."""

    def __init__(self, save_freq: int, pool_dir: str, max_snapshots: int = 8, verbose: int = 1):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.pool_dir = pool_dir
        self.max_snapshots = max_snapshots

    def _init_callback(self) -> None:
        os.makedirs(self.pool_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            snap_path = os.path.join(self.pool_dir, f"opp_{self.num_timesteps:07d}.zip")
            self.model.save(snap_path)
            if self.verbose > 0:
                print(f"\n[SELF-PLAY] Nuovo avversario neurale nel pool: {snap_path}")

            files = sorted(
                [os.path.join(self.pool_dir, f) for f in os.listdir(self.pool_dir) if f.endswith(".zip")]
            )
            while len(files) > self.max_snapshots:
                os.remove(files.pop(0))
        return True


def _get_model_obs_shape(model_path: str) -> tuple[int, ...] | None:
    try:
        m = SAC.load(model_path, device="cpu")
        return tuple(m.observation_space.shape)
    except Exception:
        try:
            m = PPO.load(model_path, device="cpu")
            return tuple(m.observation_space.shape)
        except Exception:
            return None


def sanitize_pool(pool_dir: str, expected_shape: tuple[int, ...]) -> None:
    """Archivia eventuali snapshot incompatibili con la shape corrente."""
    if not os.path.isdir(pool_dir):
        return

    moved = 0
    for fname in sorted(os.listdir(pool_dir)):
        if not fname.endswith(".zip"):
            continue
        fpath = os.path.join(pool_dir, fname)
        shape = _get_model_obs_shape(fpath)
        if shape != expected_shape:
            os.makedirs(ARCHIVE_DIR, exist_ok=True)
            dst = os.path.join(ARCHIVE_DIR, fname)
            if os.path.exists(dst):
                os.remove(dst)
            shutil.move(fpath, dst)
            moved += 1

    if moved > 0:
        print(f"[SELF-PLAY] Archiviati {moved} snapshot incompatibili (attesa shape {expected_shape}) in '{ARCHIVE_DIR}'.")


def make_selfplay_env():
    torch.set_num_threads(1)
    return CarRacingEnv(
        track_name="multi",
        render_mode=None,
        max_steps=4000,
        num_cars=1,
        target_laps=3,
        training_traffic=True,
        continuous=True,
        opponent_pool_dir=POOL_DIR,
        drs_boost=0.10,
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
        opponent_pool_dir=POOL_DIR,
        drs_boost=0.10,
    )


def run_selfplay(n_envs: int = 6, total_timesteps: int = 480_000) -> None:
    os.makedirs(POOL_DIR, exist_ok=True)
    os.makedirs("./models/sac_selfplay_best", exist_ok=True)
    os.makedirs("./logs/eval_selfplay", exist_ok=True)

    train_env = make_vec_env(make_selfplay_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_eval_env, n_envs=1, vec_env_cls=SubprocVecEnv)
    expected_shape = tuple(train_env.observation_space.shape)

    sanitize_pool(POOL_DIR, expected_shape)

    base_model_path = "./models/sac_multi_best/best_model.zip"
    base_shape = _get_model_obs_shape(base_model_path) if os.path.exists(base_model_path) else None

    if base_shape == expected_shape:
        print(f"[SELF-PLAY] Caricamento modello base 19D da '{base_model_path}'...")
        model = SAC.load(
            base_model_path,
            env=train_env,
            custom_objects={
                "gradient_steps": 32,
            },
            tensorboard_log="./logs/tb_selfplay/",
            device="cpu",
        )
        model.gradient_steps = 32
        model.save(os.path.join(POOL_DIR, "opp_0000000.zip"))
    else:
        if os.path.exists(base_model_path):
            print(
                f"[SELF-PLAY] Attenzione: '{base_model_path}' ha shape {base_shape} != {expected_shape}. "
                "Avvio training Self-Play 19D da zero..."
            )
        else:
            print("[SELF-PLAY] Nessun modello base trovato: avvio training Self-Play 19D da zero...")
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
            tensorboard_log="./logs/tb_selfplay/",
            device="cpu",
            verbose=0,
        )

    sp_callback = SelfPlayPoolCallback(
        save_freq=max(60_000 // n_envs, 1),
        pool_dir=POOL_DIR,
        max_snapshots=8,
        verbose=1,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/sac_selfplay_best",
        log_path="./logs/eval_selfplay",
        eval_freq=max(15_000 // n_envs, 1),
        n_eval_episodes=4,
        deterministic=True,
        verbose=1,
    )

    live_logger = LiveProgressLogger(
        log_freq=max(24_000 // n_envs, 1),
        algo_name="SAC-SP",
    )

    print("[SELF-PLAY] Avvio evoluzione competitiva 19D su 3 circuiti + esame Zero-Shot...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList([sp_callback, eval_callback, live_logger]),
        tb_log_name="SAC_SelfPlay",
        progress_bar=True,
    )
    model.save("./models/sac_selfplay_final")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    torch.set_num_threads(2)
    run_selfplay(n_envs=6, total_timesteps=480_000)