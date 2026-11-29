import argparse
import os
import numpy as np
import pygame
from stable_baselines3 import PPO, SAC

from src.env.car_env import CarRacingEnv


TRACK_KEYS = {
    pygame.K_1: "track_gp",
    pygame.K_2: "track_chicane",
    pygame.K_3: "track_hairpin",
    pygame.K_4: "track_unseen",
}
EXPECTED_OBS_SHAPE = (19,)
DEMO_DRS_BOOST = 0.14


def _try_load_19d(cls, path: str):
    if not os.path.exists(path):
        return None
    try:
        model = cls.load(path, device="cpu")
        if tuple(model.observation_space.shape) != EXPECTED_OBS_SHAPE:
            print(f"[DEMO] Ignorato '{path}' (shape {model.observation_space.shape} != {EXPECTED_OBS_SHAPE})")
            return None
        return model
    except Exception as exc:
        print(f"[DEMO] Impossibile caricare '{path}': {exc}")
        return None


def load_best_sac() -> tuple[SAC, str]:
    candidates = [
        ("./models/sac_selfplay_best/best_model.zip", "SAC-SP"),
        ("./models/sac_multi_best/best_model.zip", "SAC-BASE"),
    ]
    for path, label in candidates:
        model = _try_load_19d(SAC, path)
        if model is not None:
            print(f"[DEMO] Caricato {label} da: {path}")
            return model, label
    raise FileNotFoundError("Nessun modello SAC 19D trovato in ./models/. Completa prima il training.")


def load_opponent_model(opponent: str) -> tuple[PPO | SAC, str]:
    if opponent == "sac_base":
        model = _try_load_19d(SAC, "./models/sac_multi_best/best_model.zip")
        if model is not None:
            print("[DEMO] Avversario caricato: SAC-BASE")
            return model, "SAC-BASE"

    ppo_model = _try_load_19d(PPO, "./models/ppo_cont_multi_best/best_model.zip")
    if ppo_model is not None:
        print("[DEMO] Avversario caricato: PPO-CONT")
        return ppo_model, "PPO-CONT"

    fallback = _try_load_19d(SAC, "./models/sac_multi_best/best_model.zip")
    if fallback is not None:
        print("[DEMO] PPO-CONT non disponibile: avversario impostato su SAC-BASE.")
        return fallback, "SAC-BASE"

    raise FileNotFoundError("Nessun modello avversario 19D trovato in ./models/.")


def read_human_continuous_action(current_steer: float) -> tuple[np.ndarray, float]:
    """Legge la tastiera con sterzo progressivo fluido per competere ad armi pari con l'AI."""
    keys = pygame.key.get_pressed()

    target_steer = 0.0
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        target_steer -= 1.0
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        target_steer += 1.0

    if target_steer != 0.0:
        current_steer += (target_steer - current_steer) * 0.25
    else:
        current_steer *= 0.72

    pedal = 0.0
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        pedal = 1.0
    elif keys[pygame.K_DOWN] or keys[pygame.K_s] or keys[pygame.K_SPACE]:
        pedal = -1.0

    return np.array([np.clip(current_steer, -1.0, 1.0), pedal], dtype=np.float32), current_steer


def build_legend_text(mode: str, opp_label: str) -> str:
    parts = ["[1-4] Pista", "[R] Nuova gara"]
    if mode == "ai_duel":
        parts.append(f"[O] Avversario ({opp_label})")
    elif mode == "human_vs_ai":
        parts.append("[W/S o Su/Giù] Gas/Freno")
        parts.append("[A-D o Frecce] Sterzo")
    parts.append("[H] Legenda")
    parts.append("[ESC] Esci")
    return "  |  ".join(parts)


def apply_car_labels(
    env: CarRacingEnv,
    mode: str,
    p1_label: str,
    p2_label: str,
    show_legend: bool = True,
) -> None:
    if len(env.cars) >= 1:
        env.cars[0].name = p1_label
    if len(env.cars) == 2:
        if mode == "human_vs_ai":
            env.cars[1].name = "TU (PILOTA)"
            env.cars[1].color_main = (255, 195, 25)
        else:
            env.cars[1].name = p2_label

    env.show_controls_legend = show_legend
    env.controls_legend_text = build_legend_text(mode, p2_label)


def draw_controls_legend(
    env: CarRacingEnv,
    mode: str,
    opp_label: str,
    show_legend: bool = True,
) -> None:
    """Disegna in basso la legenda senza chiamare flip() per evitare sfarfallio."""
    if not show_legend:
        return

    screen = getattr(env, "screen", None) or pygame.display.get_surface()
    if screen is None:
        return

    font = (
        getattr(env, "font_small", None)
        or getattr(env, "small_font", None)
        or getattr(env, "font", None)
    )
    if font is None:
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.SysFont("consolas", 14)

    legend_text = build_legend_text(mode, opp_label)
    text_surf = font.render(legend_text, True, (238, 242, 248))

    pad_x, pad_y = 14, 6
    box_w = min(screen.get_width() - 24, text_surf.get_width() + pad_x * 2)
    box_h = text_surf.get_height() + pad_y * 2
    box_x = (screen.get_width() - box_w) // 2
    box_y = screen.get_height() - box_h - 8

    overlay = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    overlay.fill((14, 17, 24, 210))
    pygame.draw.rect(
        overlay,
        (100, 118, 145, 185),
        overlay.get_rect(),
        width=1,
        border_radius=6,
    )

    screen.blit(overlay, (box_x, box_y))
    screen.blit(text_surf, (box_x + pad_x, box_y + pad_y))


def print_controls_legend(mode: str, opp_label: str) -> None:
    print("\n=== LEGENDA COMANDI ===")
    print("  [1] track_gp  |  [2] track_chicane  |  [3] track_hairpin  |  [4] track_unseen")
    print("  [R] Nuova gara (reset)")
    if mode == "ai_duel":
        print(f"  [O] Cambia avversario (attuale: {opp_label})")
    elif mode == "human_vs_ai":
        print("  [W / Su] Acceleratore  |  [S / Giù / Spazio] Freno-Retro")
        print("  [A-D / Frecce Sinistra-Destra] Sterzo")
    print("  [H] Mostra/nascondi legenda  |  [ESC] Esci")
    print("=======================\n")


def run_demo(
    mode: str = "ai_duel",
    track_name: str = "track_unseen",
    laps: int = 3,
    opponent: str = "ppo",
) -> None:
    sac_model, sac_label = load_best_sac()
    current_opp_key = opponent
    opp_model, opp_label = load_opponent_model(current_opp_key) if mode == "ai_duel" else (None, "")

    num_cars = 1 if mode == "solo" else 2
    env = CarRacingEnv(
        track_name=track_name,
        render_mode="human",
        max_steps=8000,
        num_cars=num_cars,
        target_laps=laps,
        training_traffic=(mode == "solo"),
        continuous=True,
        drs_boost=DEMO_DRS_BOOST,
    )

    show_legend = True
    obs, _ = env.reset()
    apply_car_labels(env, mode, sac_label, opp_label, show_legend)
    print_controls_legend(mode, opp_label)

    human_steer = 0.0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_h:
                    show_legend = not show_legend
                    apply_car_labels(env, mode, sac_label, opp_label, show_legend)
                elif event.key == pygame.K_r:
                    human_steer = 0.0
                    obs, _ = env.reset()
                    apply_car_labels(env, mode, sac_label, opp_label, show_legend)
                elif event.key == pygame.K_o and mode == "ai_duel":
                    next_key = "sac_base" if current_opp_key == "ppo" else "ppo"
                    next_model, next_label = load_opponent_model(next_key)
                    if next_model is not None:
                        current_opp_key = next_key
                        opp_model, opp_label = next_model, next_label
                        human_steer = 0.0
                        obs, _ = env.reset()
                        apply_car_labels(env, mode, sac_label, opp_label, show_legend)
                        print_controls_legend(mode, opp_label)
                elif event.key in TRACK_KEYS:
                    human_steer = 0.0
                    env._load_track_data(TRACK_KEYS[event.key])
                    obs, _ = env.reset()
                    apply_car_labels(env, mode, sac_label, opp_label, show_legend)

        if not running:
            break

        if mode == "solo":
            act, _ = sac_model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(act)
        elif mode == "ai_duel":
            act_sac, _ = sac_model.predict(obs[0], deterministic=True)
            act_opp, _ = opp_model.predict(obs[1], deterministic=True)
            obs, _, terminated, truncated, _ = env.step([act_sac, act_opp])
        else:  # human_vs_ai
            act_ai, _ = sac_model.predict(obs[0], deterministic=True)
            act_human, human_steer = read_human_continuous_action(human_steer)
            obs, _, terminated, truncated, _ = env.step([act_ai, act_human])

        if running and env.screen is not None:
            draw_controls_legend(env, mode, opp_label, show_legend)

        if terminated or truncated:
            pygame.time.wait(1800)
            pygame.event.clear()
            human_steer = 0.0
            obs, _ = env.reset()
            apply_car_labels(env, mode, sac_label, opp_label, show_legend)

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grand Prix RL - Demo & Sfida Umano vs AI")
    parser.add_argument("--mode", choices=["ai_duel", "human_vs_ai", "solo"], default="ai_duel")
    parser.add_argument(
        "--track",
        choices=["track_gp", "track_chicane", "track_hairpin", "track_unseen"],
        default="track_unseen",
    )
    parser.add_argument("--opponent", choices=["ppo", "sac_base"], default="ppo")
    parser.add_argument("--laps", type=int, default=3)
    args = parser.parse_args()

    run_demo(mode=args.mode, track_name=args.track, laps=args.laps, opponent=args.opponent)