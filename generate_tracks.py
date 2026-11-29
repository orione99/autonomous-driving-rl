import json
import math
import os
import pygame

WIDTH, HEIGHT = 1600, 1000
WALL_COLOR = (0, 0, 0)
ROAD_COLOR = (60, 60, 60)
ROAD_WIDTH = 160
CP_RADIUS = 90
CP_STEP_PX = 240.0

META_JSON_PATH = "configs/tracks_meta.json"

TRACK_DEFINITIONS = {
    "track_gp": {
        "image_path": "assets/tracks/track_gp.png",
        "control_points": [
            (230, 130),
            (820, 130),
            (1355, 135),
            (1455, 225),
            (1355, 315),
            (1040, 325),
            (975, 435),
            (1035, 540),
            (1355, 555),
            (1445, 695),
            (1355, 835),
            (1060, 845),
            (830, 835),
            (815, 610),
            (790, 415),
            (665, 390),
            (540, 415),
            (515, 610),
            (500, 835),
            (310, 845),
            (165, 810),
            (155, 480),
            (160, 210),
        ],
    },
    "track_chicane": {
        "image_path": "assets/tracks/track_chicane.png",
        "control_points": [
            (240, 150),
            (620, 150),
            (740, 240),
            (880, 150),
            (1340, 150),
            (1450, 280),
            (1440, 500),
            (1240, 560),
            (1420, 680),
            (1410, 840),
            (1020, 850),
            (880, 750),
            (720, 850),
            (260, 850),
            (150, 720),
            (260, 530),
            (150, 340),
            (160, 210),
        ],
    },
    "track_hairpin": {
        "image_path": "assets/tracks/track_hairpin.png",
        "control_points": [
            (240, 140),
            (900, 140),
            (1420, 145),
            (1465, 260),
            (1360, 365),
            (780, 385),
            (660, 485),
            (780, 590),
            (1360, 610),
            (1465, 730),
            (1380, 855),
            (750, 860),
            (220, 850),
            (145, 710),
            (240, 565),
            (380, 490),
            (240, 410),
            (145, 270),
        ],
    },
    "track_unseen": {
        "image_path": "assets/tracks/track_unseen.png",
        "control_points": [
            (260, 145),
            (760, 135),
            (1180, 210),
            (1440, 180),
            (1465, 360),
            (1260, 480),
            (1430, 650),
            (1360, 845),
            (960, 855),
            (780, 670),
            (580, 850),
            (220, 845),
            (145, 660),
            (310, 510),
            (155, 340),
            (175, 200),
        ],
    },
}


def catmull_rom_chain(points: list[tuple[int, int]], samples_per_segment: int = 60) -> list[tuple[float, float]]:
    n = len(points)
    curve = []
    for i in range(n):
        p0 = points[(i - 1) % n]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        p3 = points[(i + 2) % n]

        for step in range(samples_per_segment):
            t = step / samples_per_segment
            t2 = t * t
            t3 = t2 * t

            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            curve.append((x, y))
    return curve


def resample_uniform(curve: list[tuple[float, float]], spacing: float = 2.0) -> list[tuple[float, float]]:
    resampled = [curve[0]]
    accum = 0.0
    for i in range(1, len(curve)):
        x1, y1 = curve[i - 1]
        x2, y2 = curve[i]
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len == 0:
            continue
        while accum + seg_len >= spacing:
            ratio = (spacing - accum) / seg_len
            nx = x1 + (x2 - x1) * ratio
            ny = y1 + (y2 - y1) * ratio
            resampled.append((nx, ny))
            x1, y1 = nx, ny
            seg_len = math.hypot(x2 - x1, y2 - y1)
            accum = 0.0
        accum += seg_len
    return resampled


def generate_uniform_track(surface: pygame.Surface, control_points: list[tuple[int, int]]) -> list[tuple[float, float]]:
    surface.fill(WALL_COLOR)
    smooth_curve = catmull_rom_chain(control_points, samples_per_segment=60)
    uniform_centerline = resample_uniform(smooth_curve, spacing=2.0)

    radius = ROAD_WIDTH // 2
    for x, y in uniform_centerline:
        pygame.draw.circle(surface, ROAD_COLOR, (int(round(x)), int(round(y))), radius)

    return uniform_centerline


def build_uniform_checkpoints(centerline: list[tuple[float, float]], step_px: float = CP_STEP_PX) -> list[list[int]]:
    start_pt = [int(round(centerline[0][0])), int(round(centerline[0][1]))]
    pts = [start_pt]
    dist_accum = 0.0

    for i in range(1, len(centerline)):
        d = math.hypot(centerline[i][0] - centerline[i - 1][0], centerline[i][1] - centerline[i - 1][1])
        dist_accum += d
        if dist_accum >= step_px:
            if math.hypot(centerline[i][0] - start_pt[0], centerline[i][1] - start_pt[1]) > step_px * 0.75:
                pts.append([int(round(centerline[i][0])), int(round(centerline[i][1]))])
            dist_accum = 0.0

    # Chiude il giro esattamente sullo START: l'ultimo checkpoint è la linea di partenza/traguardo
    pts.append(list(start_pt))
    return pts


def build_all_tracks() -> dict[str, dict]:
    os.makedirs(os.path.dirname(META_JSON_PATH), exist_ok=True)
    metadata: dict[str, dict] = {}
    previews: dict[str, dict] = {}

    for track_name, cfg in TRACK_DEFINITIONS.items():
        img_path = cfg["image_path"]
        os.makedirs(os.path.dirname(img_path), exist_ok=True)

        surf = pygame.Surface((WIDTH, HEIGHT))
        centerline = generate_uniform_track(surf, cfg["control_points"])
        pygame.image.save(surf, img_path)

        points = build_uniform_checkpoints(centerline, step_px=CP_STEP_PX)
        start_pos = points[0]
        first_cp = points[1]
        dx = first_cp[0] - start_pos[0]
        dy = first_cp[1] - start_pos[1]
        start_angle = math.degrees(math.atan2(dy, dx))

        # points[1:] termina con start_pos, così il traguardo coincide con lo START
        checkpoints = points[1:]

        metadata[track_name] = {
            "image_path": img_path,
            "start_pos": start_pos,
            "start_angle": round(start_angle, 2),
            "checkpoints": checkpoints,
            "checkpoint_radius": CP_RADIUS,
        }
        previews[track_name] = {
            "surface": surf,
            "points": points,
        }
        print(
            f"[OK] Generato '{track_name}' ({ROAD_WIDTH}px) -> {img_path} | "
            f"{len(checkpoints)} checkpoint (traguardo = START {start_pos})"
        )

    with open(META_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"[OK] Tutti e 4 i tracciati salvati in {META_JSON_PATH}")
    return previews


def main() -> None:
    pygame.init()
    previews = build_all_tracks()
    track_names = list(TRACK_DEFINITIONS.keys())
    current_idx = 0

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    font = pygame.font.SysFont("consolas", 16, bold=True)

    running = True
    while running:
        active_name = track_names[current_idx]
        pygame.display.set_caption(
            f"Track Builder 4/4 ({ROAD_WIDTH}px) - [{current_idx + 1}/4] {active_name.upper()} (Traguardo = START)"
        )

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_s):
                    running = False
                elif event.key in (pygame.K_TAB, pygame.K_RIGHT, pygame.K_SPACE):
                    current_idx = (current_idx + 1) % len(track_names)
                elif event.key == pygame.K_LEFT:
                    current_idx = (current_idx - 1) % len(track_names)
                elif event.key == pygame.K_1:
                    current_idx = 0
                elif event.key == pygame.K_2:
                    current_idx = 1
                elif event.key == pygame.K_3:
                    current_idx = 2
                elif event.key == pygame.K_4:
                    current_idx = 3

        data = previews[active_name]
        screen.blit(data["surface"], (0, 0))
        pts = data["points"]

        for idx in range(1, len(pts)):
            pygame.draw.line(screen, (255, 200, 0), pts[idx - 1], pts[idx], 2)

        # Disegna i checkpoint intermedi (escluso l'ultimo che coincide con START)
        for idx in range(1, len(pts) - 1):
            pt = pts[idx]
            pygame.draw.circle(screen, (0, 180, 255), pt, CP_RADIUS, 2)
            pygame.draw.circle(screen, (0, 180, 255), pt, 5)
            screen.blit(font.render(f"CP {idx}", True, (255, 255, 255)), (pt[0] + 10, pt[1] - 10))

        # Evidenzia START / TRAGUARDO (punto 0 e chiusura giro)
        start_pt = pts[0]
        pygame.draw.circle(screen, (0, 235, 120), start_pt, CP_RADIUS, 2)
        pygame.draw.circle(screen, (0, 235, 120), start_pt, 14)
        screen.blit(
            font.render(f"START / TRAGUARDO (CP {len(pts) - 1})", True, (0, 235, 120)),
            (start_pt[0] + 18, start_pt[1] - 10),
        )

        hud = font.render(
            f"[{current_idx + 1}/4] {active_name.upper()} ({ROAD_WIDTH}px) salvato! "
            "Premi 1-4 o TAB per cambiare pista, INVIO/ESC per chiudere.",
            True,
            (255, 255, 255),
        )
        screen.blit(hud, (16, 16))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()