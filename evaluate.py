import json
import os
import math
import numpy as np
from stable_baselines3 import DQN, PPO, SAC

from src.env.car_env import CarRacingEnv


TRACKS = ["track_gp", "track_chicane", "track_hairpin", "track_unseen"]
EXPECTED_OBS_SHAPE = (19,)
EVAL_DRS_BOOST = 0.14

# (Label, Classe SB3, Path, continuous)
CANDIDATE_MODELS = [
    ("SAC Self-Play", SAC, "./models/sac_selfplay_best/best_model.zip", True),
    ("SAC Base", SAC, "./models/sac_multi_best/best_model.zip", True),
    ("PPO Continuo", PPO, "./models/ppo_cont_multi_best/best_model.zip", True),
    ("PPO Discreto", PPO, "./models/ppo_gp_best/best_model.zip", False),
    ("DQN Discreto", DQN, "./models/dqn_gp_best/best_model.zip", False),
]


def load_valid_model(algo_cls, path: str):
    if not os.path.exists(path):
        return None, "file non trovato"
    try:
        model = algo_cls.load(path, device="cpu")
        if tuple(model.observation_space.shape) != EXPECTED_OBS_SHAPE:
            return None, f"shape incompatibile {model.observation_space.shape} != {EXPECTED_OBS_SHAPE}"
        return model, None
    except Exception as exc:
        return None, str(exc)


def evaluate_model_on_track(
    model,
    track_name: str,
    continuous: bool = True,
    n_episodes: int = 5,
) -> dict:
    env = CarRacingEnv(
        track_name=track_name,
        render_mode=None,
        max_steps=4000,
        num_cars=1,
        target_laps=3,
        training_traffic=True,
        continuous=continuous,
        drs_boost=EVAL_DRS_BOOST,
    )

    rewards, completions, overtakes, collisions, lap_times_sec = [], [], [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=100 + ep)
        done = False
        steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            steps += 1
            done = terminated or truncated

        car = env.cars[0]
        rewards.append(car.total_reward)
        completions.append(1.0 if car.finished else 0.0)
        overtakes.append(car.overtakes_count)
        collisions.append(car.collisions_count)
        if car.finished:
            lap_times_sec.append((steps / 60.0) / env.target_laps)

    env.close()

    return {
        "completion_rate_pct": round(float(np.mean(completions)) * 100.0, 1),
        "mean_reward": round(float(np.mean(rewards)), 1),
        "avg_overtakes": round(float(np.mean(overtakes)), 2),
        "avg_collisions": round(float(np.mean(collisions)), 2),
        "avg_lap_time_sec": round(float(np.mean(lap_times_sec)), 2) if lap_times_sec else None,
    }


def _get_car_progress(env: CarRacingEnv, car) -> float:
    if hasattr(env, "_get_race_progress"):
        return float(env._get_race_progress(car))
    return float(getattr(car, "laps_completed", 0) * len(env.checkpoints) + getattr(car, "current_cp_idx", 0))


def evaluate_1v1_duel(
    model_a,
    model_b,
    track_name: str,
    n_episodes: int = 4,
) -> dict:
    """Testa due agenti continui in gara diretta 1v1 alternando la posizione di partenza."""
    env = CarRacingEnv(
        track_name=track_name,
        render_mode=None,
        max_steps=4500,
        num_cars=2,
        target_laps=3,
        training_traffic=False,
        continuous=True,
        drs_boost=EVAL_DRS_BOOST,
    )

    wins_a, wins_b, overtakes_a, collisions_a = 0, 0, [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=500 + ep)
        swap = (ep % 2 == 1)
        done = False

        while not done:
            if not swap:
                act_0, _ = model_a.predict(obs[0], deterministic=True)
                act_1, _ = model_b.predict(obs[1], deterministic=True)
            else:
                act_0, _ = model_b.predict(obs[0], deterministic=True)
                act_1, _ = model_a.predict(obs[1], deterministic=True)

            obs, _, terminated, truncated, _ = env.step([act_0, act_1])
            done = terminated or truncated

        car_a = env.cars[0] if not swap else env.cars[1]
        car_b = env.cars[1] if not swap else env.cars[0]

        overtakes_a.append(car_a.overtakes_count)
        collisions_a.append(car_a.collisions_count)

        prog_a = _get_car_progress(env, car_a)
        prog_b = _get_car_progress(env, car_b)

        if car_a.finished and not car_b.finished:
            wins_a += 1
        elif car_b.finished and not car_a.finished:
            wins_b += 1
        elif not math.isclose(prog_a, prog_b, rel_tol=1e-6, abs_tol=1e-6):
            if prog_a > prog_b:
                wins_a += 1
            else:
                wins_b += 1
        elif car_a.total_reward >= car_b.total_reward:
            wins_a += 1
        else:
            wins_b += 1

    env.close()

    return {
        "win_rate_a_pct": round((wins_a / n_episodes) * 100.0, 1),
        "win_rate_b_pct": round((wins_b / n_episodes) * 100.0, 1),
        "avg_overtakes_a": round(float(np.mean(overtakes_a)), 2),
        "avg_collisions_a": round(float(np.mean(collisions_a)), 2),
    }


def run_benchmark(n_episodes: int = 5) -> None:
    os.makedirs("./results", exist_ok=True)
    report: dict = {"traffic_benchmark": {}, "duels_1v1": {}}
    loaded_models: dict = {}

    header = (
        f"{'Modello':<16} | {'Circuito':<14} | {'3 Giri OK':>9} | "
        f"{'Reward':>8} | {'Giro Medio':>10} | {'Sorpassi':>8} | {'Contatti':>8}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for label, algo_cls, path, is_cont in CANDIDATE_MODELS:
        model, err = load_valid_model(algo_cls, path)
        if model is None:
            print(f"{label:<16} | [SALTATO - {err}: {path}]")
            print("-" * len(header))
            continue

        loaded_models[label] = model
        report["traffic_benchmark"][label] = {}
        all_metrics = []

        for track in TRACKS:
            metrics = evaluate_model_on_track(
                model, track, continuous=is_cont, n_episodes=n_episodes
            )
            report["traffic_benchmark"][label][track] = metrics
            all_metrics.append(metrics)

            lap_str = f"{metrics['avg_lap_time_sec']:.2f} s" if metrics["avg_lap_time_sec"] else "   N/D"
            tag_track = f"{track}*" if track == "track_unseen" else track

            print(
                f"{label:<16} | {tag_track:<14} | {metrics['completion_rate_pct']:>8.1f}% | "
                f"{metrics['mean_reward']:>8.1f} | {lap_str:>10} | "
                f"{metrics['avg_overtakes']:>8.2f} | {metrics['avg_collisions']:>8.2f}"
            )

        valid_laps = [m["avg_lap_time_sec"] for m in all_metrics if m["avg_lap_time_sec"] is not None]
        mean_lap_str = f"{np.mean(valid_laps):.2f} s" if valid_laps else "   N/D"
        print(
            f"{label:<16} | {'MEDIA 4 PISTE':<14} | "
            f"{np.mean([m['completion_rate_pct'] for m in all_metrics]):>8.1f}% | "
            f"{np.mean([m['mean_reward'] for m in all_metrics]):>8.1f} | "
            f"{mean_lap_str:>10} | "
            f"{np.mean([m['avg_overtakes'] for m in all_metrics]):>8.2f} | "
            f"{np.mean([m['avg_collisions'] for m in all_metrics]):>8.2f}"
        )
        print("-" * len(header))

    print("* track_unseen = circuito mai visto in addestramento (test Zero-Shot)\n")

    if "SAC Self-Play" in loaded_models:
        duel_pairs = [
            ("SAC Self-Play", "PPO Continuo"),
            ("SAC Self-Play", "SAC Base"),
        ]
        duel_header = (
            f"{'Sfida 1v1':<28} | {'Circuito':<14} | {'Win SP':>8} | "
            f"{'Win Opp':>8} | {'Sorpassi SP':>11} | {'Contatti SP':>11}"
        )
        print("=" * len(duel_header))
        print(duel_header)
        print("=" * len(duel_header))

        for name_a, name_b in duel_pairs:
            if name_b not in loaded_models:
                continue
            match_key = f"{name_a} vs {name_b}"
            report["duels_1v1"][match_key] = {}

            for track in TRACKS:
                res = evaluate_1v1_duel(
                    loaded_models[name_a],
                    loaded_models[name_b],
                    track_name=track,
                    n_episodes=4,
                )
                report["duels_1v1"][match_key][track] = res
                tag_track = f"{track}*" if track == "track_unseen" else track
                print(
                    f"{match_key:<28} | {tag_track:<14} | {res['win_rate_a_pct']:>7.1f}% | "
                    f"{res['win_rate_b_pct']:>7.1f}% | {res['avg_overtakes_a']:>11.2f} | "
                    f"{res['avg_collisions_a']:>11.2f}"
                )
            print("-" * len(duel_header))

    with open("./results/benchmark_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nReport completo salvato in ./results/benchmark_report.json")


if __name__ == "__main__":
    run_benchmark(n_episodes=5)