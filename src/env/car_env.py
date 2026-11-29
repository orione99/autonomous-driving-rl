import json
import math
import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import torch


class VehicleState:
    """Stato fisico completo di una vettura con retromarcia, DRS e telemetria 1v1."""

    __slots__ = (
        "name",
        "color_main",
        "color_accent",
        "x",
        "y",
        "angle",
        "vx",
        "vy",
        "forward_speed",
        "lateral_speed",
        "steer_angle",
        "throttle_cmd",
        "brake_cmd",
        "current_cp_idx",
        "laps_completed",
        "total_reward",
        "collisions_count",
        "overtakes_count",
        "hit_flash_timer",
        "drs_active",
        "overtake_boost_timer",
        "opp_was_ahead",
        "was_on_wall",
        "offtrack_steps",
        "prev_cp_dist",
        "prev_opp_dist",
        "stall_steps",
        "finished",
        "crashed",
        "lidar_readings",
        "lidar_endpoints",
        "trail",
    )

    def __init__(self, name: str, color_main: tuple, color_accent: tuple):
        self.name = name
        self.color_main = color_main
        self.color_accent = color_accent
        self.reset_state()

    def reset_state(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.angle = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.forward_speed = 0.0
        self.lateral_speed = 0.0
        self.steer_angle = 0.0
        self.throttle_cmd = 0.0
        self.brake_cmd = 0.0
        self.current_cp_idx = 0
        self.laps_completed = 0
        self.total_reward = 0.0
        self.collisions_count = 0
        self.overtakes_count = 0
        self.hit_flash_timer = 0
        self.drs_active = False
        self.overtake_boost_timer = 0
        self.opp_was_ahead = False
        self.was_on_wall = False
        self.offtrack_steps = 0
        self.prev_cp_dist = 0.0
        self.prev_opp_dist = 320.0
        self.stall_steps = 0
        self.finished = False
        self.crashed = False
        self.lidar_readings = []
        self.lidar_endpoints = []
        self.trail = []


class CarRacingEnv(gym.Env):
    """
    Ambiente Gymnasium 2D per guida autonoma e sorpassi 1v1:
    - Muro morbido non bloccante (attrito + penalità continua) e retromarcia reale
    - LiDAR 11 raggi vettorializzato che rileva sia i muri sia le auto avversarie
    - Boost di scia/sorpasso mantenuto anche in fase di affiancamento laterale
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}
    _track_data_cache: dict[str, tuple] = {}

    def __init__(
        self,
        track_name: str = "multi",
        meta_path: str = "configs/tracks_meta.json",
        render_mode: str | None = None,
        max_steps: int = 4000,
        num_cars: int = 1,
        target_laps: int = 3,
        training_traffic: bool = False,
        continuous: bool = True,
        opponent_pool_dir: str | None = None,
        drs_boost: float = 0.14,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.num_cars = num_cars
        self.target_laps = target_laps
        self.training_traffic = training_traffic and (num_cars == 1)
        self.continuous = continuous
        self.opponent_pool_dir = opponent_pool_dir
        self.drs_boost = drs_boost

        self.opponent_model = None
        self.opponent_model_path = None
        self.use_neural_opponent = False
        self._model_cache: dict = {}

        with open(meta_path, "r", encoding="utf-8") as f:
            self.all_tracks = json.load(f)

        self.train_tracks = ["track_gp", "track_chicane", "track_hairpin"]
        self.multi_track = track_name == "multi"
        self.active_track_name = self.train_tracks[0] if self.multi_track else track_name
        if self.active_track_name not in self.all_tracks:
            raise ValueError(f"Pista '{self.active_track_name}' non trovata in {meta_path}")

        # LiDAR 11 raggi
        self.ray_angles = np.array(
            [-90.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 90.0],
            dtype=np.float32,
        )
        self.ray_angles_rad = np.deg2rad(self.ray_angles)
        self.max_ray_length = 270.0
        self.ray_dists = np.arange(4.0, self.max_ray_length + 1.0, 4.0, dtype=np.float32)
        self.opp_sensor_range = 340.0

        # Fisica veicolo + retromarcia + muro morbido
        self.wheelbase = 24.0
        self.max_steer_deg = 28.0
        self.steer_rate = 3.8
        self.engine_power = 0.34
        self.brake_power = 0.52
        self.reverse_power = 0.24
        self.max_reverse_speed = -3.0
        self.aero_drag = 0.0038
        self.rolling_res = 0.018
        self.tire_grip = 0.84
        self.max_ref_speed = 9.2

        self.offtrack_speed_decay = 0.86
        self.offtrack_step_penalty = 1.10

        self.car_collision_penalty = 11.0
        self.overtake_bonus = 45.0
        self.car_collision_decel = 0.78
        self.collision_cooldown = 0

        self.car_length = 32
        self.car_width = 17
        self._half_l = self.car_length * 0.5
        self._half_w = self.car_width * 0.5
        self._hull_offset = self.car_length * 0.26
        self._hull_radius = self.car_width * 0.48

        self.action_space = (
            spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
            if self.continuous
            else spaces.Discrete(5)
        )
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(len(self.ray_angles) + 8,), dtype=np.float32
        )

        if not pygame.get_init():
            pygame.init()

        self.visual_surface = None
        self._load_track_data(self.active_track_name)

        self.screen = None
        self.fx_layer = None
        self.clock = None
        self.font = None
        self.font_small = None
        self.font_bold = None
        self.font_big = None

        self.cars: list[VehicleState] = []
        self.pace_car: VehicleState | None = None
        self.pace_lane_offset = 0.0
        self.pace_speed_factor = 0.66
        self.skid_marks: list[tuple] = []
        self.collision_sparks: list[dict] = []
        self.steps = 0
        self.winner_name: str | None = None

    def _load_track_data(self, track_name: str) -> None:
        self.active_track_name = track_name
        self.track_cfg = self.all_tracks[track_name]
        self.start_pos = tuple(self.track_cfg["start_pos"])
        self.start_angle = float(self.track_cfg["start_angle"])
        self.checkpoints = [tuple(pt) for pt in self.track_cfg["checkpoints"]]
        self.cp_radius = max(float(self.track_cfg.get("checkpoint_radius", 85)), 85.0)

        cache_key = f"{track_name}:{self.track_cfg['image_path']}"
        if cache_key not in self._track_data_cache:
            surf = pygame.image.load(self.track_cfg["image_path"])
            w, h = surf.get_size()
            arr = pygame.surfarray.array3d(surf)
            raw_wall = (arr[:, :, 0] < 25) & (arr[:, :, 1] < 25) & (arr[:, :, 2] < 25)
            smooth_wall = self._smooth_mask(raw_wall, passes=2) >= 0.62
            self._track_data_cache[cache_key] = (surf, w, h, smooth_wall)

        self.track_surface, self.width, self.height, self.wall_mask = self._track_data_cache[cache_key]
        if self.render_mode == "human":
            self.visual_surface = self._build_visual_track()

    def _init_cp_distance(self, car: VehicleState) -> None:
        cp = self.checkpoints[car.current_cp_idx]
        car.prev_cp_dist = math.hypot(cp[0] - car.x, cp[1] - car.y)

    def _reload_opponent_from_pool(self) -> None:
        if not self.opponent_pool_dir or not os.path.isdir(self.opponent_pool_dir):
            self.use_neural_opponent = False
            return

        snapshots = sorted(
            os.path.join(self.opponent_pool_dir, f)
            for f in os.listdir(self.opponent_pool_dir)
            if f.endswith(".zip")
        )
        if not snapshots or float(self.np_random.random()) < 0.25:
            self.use_neural_opponent = False
            return

        weights = np.arange(1, len(snapshots) + 1, dtype=np.float64)
        chosen_path = str(self.np_random.choice(snapshots, p=weights / weights.sum()))

        active_set = set(snapshots)
        for k in list(self._model_cache.keys()):
            if k not in active_set:
                del self._model_cache[k]

        if chosen_path not in self._model_cache:
            from stable_baselines3 import PPO, SAC

            torch.set_num_threads(1)
            try:
                loaded = SAC.load(chosen_path, device="cpu")
            except Exception:
                loaded = PPO.load(chosen_path, device="cpu")

            if loaded.observation_space.shape != self.observation_space.shape:
                self.use_neural_opponent = False
                return
            loaded.policy.set_training_mode(False)
            self._model_cache[chosen_path] = loaded

        self.opponent_model = self._model_cache[chosen_path]
        self.opponent_model_path = chosen_path
        self.use_neural_opponent = True

    @staticmethod
    def _smooth_mask(mask: np.ndarray, passes: int = 2) -> np.ndarray:
        f = mask.astype(np.float32)
        for _ in range(passes):
            p = np.pad(f, 1, mode="edge")
            f = (
                p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
                + p[1:-1, :-2] + p[1:-1, 1:-1] * 2.0 + p[1:-1, 2:]
                + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
            ) / 10.0
        return f

    def _build_visual_track(self) -> pygame.Surface:
        is_road = ~self.wall_mask
        inner_edge = is_road.copy()
        curb_zone = is_road.copy()
        gravel_zone = is_road.copy()

        for dx in range(-28, 29, 2):
            for dy in range(-28, 29, 2):
                d2 = dx * dx + dy * dy
                if d2 <= 784:
                    shifted = np.roll(np.roll(is_road, dx, axis=0), dy, axis=1)
                    gravel_zone |= shifted
                    if d2 <= 64:
                        curb_zone |= shifted
                if d2 <= 9:
                    inner_edge &= np.roll(np.roll(is_road, dx, axis=0), dy, axis=1)

        alpha_gravel = self._smooth_mask(gravel_zone, 3)[..., None]
        alpha_curb = self._smooth_mask(curb_zone, 2)[..., None]
        alpha_road = self._smooth_mask(is_road, 2)[..., None]
        alpha_line = self._smooth_mask(is_road & (~inner_edge), 1)[..., None]

        xs, ys = np.meshgrid(np.arange(self.width), np.arange(self.height), indexing="ij")
        rng = np.random.default_rng(123)
        fine_noise = rng.normal(0.0, 2.8, size=(self.width, self.height, 1))
        macro_wave = (np.sin(xs / 38.0) * np.cos(ys / 38.0) * 5.0)[..., None]

        grass = np.array([24.0, 66.0, 35.0], dtype=np.float32) + macro_wave + fine_noise
        gravel = np.array([152.0, 142.0, 122.0], dtype=np.float32) + fine_noise * 1.8
        stripe = ((xs // 14 + ys // 14) % 2) == 0
        curb = np.where(stripe[..., None], (218.0, 42.0, 52.0), (242.0, 245.0, 250.0)).astype(np.float32) + fine_noise * 0.6
        asphalt = np.array([43.0, 46.0, 52.0], dtype=np.float32) + fine_noise * 1.1
        white_line = np.array([225.0, 230.0, 236.0], dtype=np.float32)

        canvas = grass * (1.0 - alpha_gravel) + gravel * alpha_gravel
        canvas = canvas * (1.0 - alpha_curb) + curb * alpha_curb
        canvas = canvas * (1.0 - alpha_road) + asphalt * alpha_road
        canvas = canvas * (1.0 - alpha_line * 0.78) + white_line * (alpha_line * 0.78)

        surf = pygame.surfarray.make_surface(np.clip(canvas, 0, 255).astype(np.uint8))

        groove_layer = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        all_pts = [self.start_pos] + self.checkpoints + [self.start_pos]
        for i in range(len(all_pts) - 1):
            pygame.draw.line(groove_layer, (22, 24, 28, 95), all_pts[i], all_pts[i + 1], 24)
            pygame.draw.line(groove_layer, (18, 20, 24, 70), all_pts[i], all_pts[i + 1], 12)
        surf.blit(groove_layer, (0, 0))

        for _ in range(130):
            tx, ty = int(rng.integers(28, self.width - 28)), int(rng.integers(28, self.height - 28))
            if not gravel_zone[tx, ty]:
                r = int(rng.integers(11, 19))
                tree_s = pygame.Surface((r * 3, r * 3), pygame.SRCALPHA)
                c = int(r * 1.5)
                pygame.draw.circle(tree_s, (10, 28, 14, 110), (c + 4, c + 4), r)
                pygame.draw.circle(tree_s, (28, 78, 38, 255), (c, c), r)
                pygame.draw.circle(tree_s, (38, 98, 48, 255), (c - 2, c - 2), int(r * 0.78))
                pygame.draw.circle(tree_s, (56, 126, 62, 220), (c - 4, c - 4), int(r * 0.45))
                surf.blit(tree_s, (tx - c, ty - c))

        perp_rad = math.radians(self.start_angle + 90.0)
        fwd_rad = math.radians(self.start_angle)
        for row in (-1, 0, 1):
            for col in range(-10, 11):
                cx = self.start_pos[0] + math.cos(perp_rad) * (col * 7) + math.cos(fwd_rad) * (row * 7)
                cy = self.start_pos[1] + math.sin(perp_rad) * (col * 7) + math.sin(fwd_rad) * (row * 7)
                if not self._is_wall(cx, cy):
                    sq_color = (245, 247, 250) if (row + col) % 2 == 0 else (20, 22, 26)
                    sq_surf = pygame.Surface((28, 28), pygame.SRCALPHA)
                    pygame.draw.rect(sq_surf, sq_color, (0, 0, 28, 28), border_radius=3)
                    rot_sq = pygame.transform.rotozoom(sq_surf, -self.start_angle, 0.25)
                    surf.blit(rot_sq, rot_sq.get_rect(center=(int(cx), int(cy))).topleft)

        return surf

    def _spawn_pace_car_ahead(self, player: VehicleState) -> None:
        if self.pace_car is None:
            self.pace_car = VehicleState("RIVAL", (235, 55, 65), (255, 220, 40))

        self.pace_car.reset_state()
        self.pace_car.name = "RIVAL-AI" if self.use_neural_opponent else "PACE"
        self.pace_car.color_main = (235, 55, 65) if self.use_neural_opponent else (175, 185, 195)

        cp_idx = (player.current_cp_idx + 1) % len(self.checkpoints)
        p_prev = self.checkpoints[(cp_idx - 1) % len(self.checkpoints)]
        p_next = self.checkpoints[cp_idx]

        seg_angle = math.atan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])
        self.pace_lane_offset = float(self.np_random.choice([-24.0, -15.0, 15.0, 24.0]))
        self.pace_speed_factor = float(self.np_random.uniform(0.56, 0.68))

        perp = seg_angle + math.pi / 2.0
        px = p_prev[0] + math.cos(perp) * self.pace_lane_offset
        py = p_prev[1] + math.sin(perp) * self.pace_lane_offset
        if self._is_wall(px, py):
            self.pace_lane_offset *= 0.5
            px = p_prev[0] + math.cos(perp) * self.pace_lane_offset
            py = p_prev[1] + math.sin(perp) * self.pace_lane_offset
            if self._is_wall(px, py):
                px, py = p_prev[0], p_prev[1]

        self.pace_car.x = float(px)
        self.pace_car.y = float(py)
        self.pace_car.angle = math.degrees(seg_angle) % 360.0
        self.pace_car.forward_speed = self.max_ref_speed * self.pace_speed_factor
        self.pace_car.vx = math.cos(seg_angle) * self.pace_car.forward_speed
        self.pace_car.vy = math.sin(seg_angle) * self.pace_car.forward_speed
        self.pace_car.throttle_cmd = 0.85
        self.pace_car.current_cp_idx = cp_idx
        self.pace_car.laps_completed = player.laps_completed
        self._init_cp_distance(self.pace_car)
        self._update_car_lidar(self.pace_car)
        player.opp_was_ahead = True
        player.prev_opp_dist = math.hypot(self.pace_car.x - player.x, self.pace_car.y - player.y)

    def _step_pace_car(self, player: VehicleState) -> None:
        if self.pace_car is None:
            return

        if not player.opp_was_ahead and math.hypot(self.pace_car.x - player.x, self.pace_car.y - player.y) > 260.0:
            self._spawn_pace_car_ahead(player)
            return

        if self.use_neural_opponent and self.opponent_model is not None:
            with torch.inference_mode():
                opp_act, _ = self.opponent_model.predict(self._get_car_obs(self.pace_car), deterministic=True)
            _, done = self._step_single_car(self.pace_car, np.asarray(opp_act, dtype=np.float32))
            if done or self.pace_car.stall_steps > 60:
                self._spawn_pace_car_ahead(player)
            return

        target_cp = self.checkpoints[self.pace_car.current_cp_idx]
        base_angle = math.atan2(target_cp[1] - self.pace_car.y, target_cp[0] - self.pace_car.x)
        perp = base_angle + math.pi / 2.0
        tx = target_cp[0] + math.cos(perp) * self.pace_lane_offset
        ty = target_cp[1] + math.sin(perp) * self.pace_lane_offset
        if self._is_wall(tx, ty):
            tx, ty = target_cp[0], target_cp[1]

        desired_deg = math.degrees(math.atan2(ty - self.pace_car.y, tx - self.pace_car.x))
        diff = (desired_deg - self.pace_car.angle + 180.0) % 360.0 - 180.0
        steer = max(-14.0, min(14.0, diff * 0.35))
        self.pace_car.steer_angle = steer
        self.pace_car.angle = (self.pace_car.angle + steer * 0.45) % 360.0

        target_speed = self.max_ref_speed * self.pace_speed_factor
        self.pace_car.forward_speed += (target_speed - self.pace_car.forward_speed) * 0.15
        rad = math.radians(self.pace_car.angle)
        self.pace_car.vx = math.cos(rad) * self.pace_car.forward_speed
        self.pace_car.vy = math.sin(rad) * self.pace_car.forward_speed
        self.pace_car.x += self.pace_car.vx
        self.pace_car.y += self.pace_car.vy

        if self._check_car_collision(self.pace_car):
            self._spawn_pace_car_ahead(player)
            return

        if math.hypot(target_cp[0] - self.pace_car.x, target_cp[1] - self.pace_car.y) <= self.cp_radius:
            self.pace_car.current_cp_idx = (self.pace_car.current_cp_idx + 1) % len(self.checkpoints)
            if self.pace_car.current_cp_idx == 0:
                self.pace_car.laps_completed += 1
            self._init_cp_distance(self.pace_car)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.multi_track:
            chosen = str(self.np_random.choice(self.train_tracks))
            if chosen != self.active_track_name:
                self._load_track_data(chosen)

        self.steps = 0
        self.winner_name = None
        self.skid_marks = []
        self.collision_sparks = []
        self.collision_cooldown = 0

        fleet_configs = [
            ("SAC", (0, 210, 175), (245, 250, 255)),
            ("PPO", (0, 145, 255), (255, 215, 0)),
        ]

        self.cars = []
        perp_rad = math.radians(self.start_angle + 90.0)
        fwd_rad = math.radians(self.start_angle)
        swap_grid = bool(self.np_random.integers(0, 2)) if self.num_cars == 2 else False

        for i in range(self.num_cars):
            name, c_main, c_acc = fleet_configs[i % len(fleet_configs)]
            car = VehicleState(name, c_main, c_acc)
            if self.num_cars == 1:
                lat_offset = float(self.np_random.uniform(-22.0, 22.0))
                lon_offset = 0.0
            else:
                slot = (i + int(swap_grid)) % 2
                lat_offset = -18.0 if slot == 0 else 18.0
                lon_offset = 0.0 if slot == 0 else -64.0
                car.opp_was_ahead = slot == 1

            car.x = float(self.start_pos[0]) + math.cos(perp_rad) * lat_offset + math.cos(fwd_rad) * lon_offset
            car.y = float(self.start_pos[1]) + math.sin(perp_rad) * lat_offset + math.sin(fwd_rad) * lon_offset
            if self._is_wall(car.x, car.y):
                car.x = float(self.start_pos[0]) + math.cos(fwd_rad) * lon_offset
                car.y = float(self.start_pos[1]) + math.sin(fwd_rad) * lon_offset

            car.angle = self.start_angle
            self._init_cp_distance(car)
            self._update_car_lidar(car)
            self.cars.append(car)

        if self.num_cars == 2:
            d0 = math.hypot(self.cars[1].x - self.cars[0].x, self.cars[1].y - self.cars[0].y)
            self.cars[0].prev_opp_dist = d0
            self.cars[1].prev_opp_dist = d0

        if self.training_traffic:
            self._reload_opponent_from_pool()
            self._spawn_pace_car_ahead(self.cars[0])
        else:
            self.pace_car = None

        if self.render_mode == "human":
            self.render()

        return (
            self._get_car_obs(self.cars[0])
            if self.num_cars == 1
            else [self._get_car_obs(c) for c in self.cars]
        ), {}

    def _get_active_opponents(self, car: VehicleState) -> list[VehicleState]:
        opps = [c for c in self.cars if c is not car and not c.crashed and not c.finished]
        if self.pace_car is not None and not self.pace_car.crashed:
            opps.append(self.pace_car)
        return opps

    def _get_race_progress(self, car: VehicleState) -> float:
        target_cp = self.checkpoints[car.current_cp_idx]
        dist_cp = math.hypot(target_cp[0] - car.x, target_cp[1] - car.y)
        return (car.laps_completed * len(self.checkpoints)) + car.current_cp_idx - (dist_cp / 1000.0)

    def _get_nearest_opponent_telemetry(self, car: VehicleState) -> tuple[VehicleState | None, float, float, bool]:
        opponents = self._get_active_opponents(car)
        if not opponents:
            return None, self.opp_sensor_range, 0.0, False

        nearest = min(opponents, key=lambda o: math.hypot(o.x - car.x, o.y - car.y))
        dx, dy = nearest.x - car.x, nearest.y - car.y
        dist = math.hypot(dx, dy)
        if dist >= self.opp_sensor_range:
            return nearest, self.opp_sensor_range, 0.0, False

        rel_deg = (math.degrees(math.atan2(dy, dx)) - car.angle + 180.0) % 360.0 - 180.0
        is_behind = self._get_race_progress(nearest) > self._get_race_progress(car)

        # Sling-shot boost: si carica in scia e resta attivo anche quando scarta di lato per affiancare
        if is_behind and dist < 260.0 and car.forward_speed > 2.5:
            if abs(rel_deg) < 28.0:
                car.overtake_boost_timer = 55
            elif abs(rel_deg) < 75.0 and car.overtake_boost_timer > 0:
                car.overtake_boost_timer = max(car.overtake_boost_timer, 25)

        drs = is_behind and (dist < 265.0) and ((abs(rel_deg) < 75.0) or (car.overtake_boost_timer > 0))
        return nearest, dist, rel_deg, drs

    def _parse_controls(self, action) -> tuple[float, float, float]:
        if self.continuous:
            act = np.asarray(action, dtype=np.float32).ravel()
            steer = float(np.clip(act[0], -1.0, 1.0)) * self.max_steer_deg
            pedal = float(np.clip(act[1], -1.0, 1.0))
            return (pedal if pedal > 0.05 else 0.0), (-pedal if pedal < -0.05 else 0.0), steer

        table = {
            0: (1.0, 0.0, 0.0),
            1: (0.85, 0.0, -self.max_steer_deg),
            2: (0.85, 0.0, self.max_steer_deg),
            3: (0.0, 1.0, 0.0),
        }
        return table.get(int(action), (0.0, 0.0, 0.0))

    def _step_single_car(self, car: VehicleState, action) -> tuple[float, bool]:
        if car.finished or car.crashed:
            return 0.0, True

        if car.hit_flash_timer > 0:
            car.hit_flash_timer -= 1
        if car.overtake_boost_timer > 0:
            car.overtake_boost_timer -= 1

        opp, opp_dist, opp_rel_deg, drs = self._get_nearest_opponent_telemetry(car)
        car.drs_active = drs

        reward = 0.0
        throttle, brake, target_steer = self._parse_controls(action)
        car.throttle_cmd, car.brake_cmd = throttle, brake

        speed_ratio = min(1.0, abs(car.forward_speed) / self.max_ref_speed)
        eff_max_steer = self.max_steer_deg * (1.0 - 0.30 * speed_ratio)
        target_steer = float(np.clip(target_steer, -eff_max_steer, eff_max_steer))

        prev_steer = car.steer_angle
        if car.steer_angle < target_steer:
            car.steer_angle = min(target_steer, car.steer_angle + self.steer_rate)
        elif car.steer_angle > target_steer:
            car.steer_angle = max(target_steer, car.steer_angle - self.steer_rate)

        jerk_weight = 0.003 if (opp is not None and opp_dist < 190.0) else 0.008
        reward -= jerk_weight * (abs(car.steer_angle - prev_steer) / self.max_steer_deg)

        rad = math.radians(car.angle)
        fwd_x, fwd_y = math.cos(rad), math.sin(rad)
        right_x, right_y = -fwd_y, fwd_x
        car.forward_speed = car.vx * fwd_x + car.vy * fwd_y
        car.lateral_speed = car.vx * right_x + car.vy * fwd_y

        engine_mult = (1.0 + self.drs_boost) if car.drs_active else 1.0
        drag_mult = (1.0 - self.drs_boost * 1.4) if car.drs_active else 1.0

        # Dinamica longitudinale con frenata e retromarcia reale
        if throttle > 0.0:
            if car.forward_speed < 0.0:
                car.forward_speed += throttle * self.brake_power
            else:
                car.forward_speed += (
                    throttle * self.engine_power * engine_mult
                    - self.aero_drag * drag_mult * (car.forward_speed ** 2)
                    - self.rolling_res * car.forward_speed
                )
        elif brake > 0.0:
            if car.forward_speed > 0.25:
                car.forward_speed -= brake * self.brake_power
            else:
                car.forward_speed -= max(0.0, brake * self.reverse_power - self.rolling_res * abs(car.forward_speed))
        else:
            car.forward_speed *= 0.965
            if abs(car.forward_speed) < 0.05:
                car.forward_speed = 0.0

        car.forward_speed = float(np.clip(car.forward_speed, self.max_reverse_speed, self.max_ref_speed * engine_mult))

        if abs(car.forward_speed) > 0.12:
            angular_vel = (car.forward_speed / self.wheelbase) * math.tan(math.radians(car.steer_angle))
            car.angle = (car.angle + math.degrees(angular_vel)) % 360.0

        car.lateral_speed *= (1.0 - self.tire_grip)

        if self.render_mode == "human" and (abs(car.lateral_speed) > 0.45 or (brake > 0.35 and car.forward_speed > 4.5)):
            self.skid_marks.append((car.x, car.y))
            if len(self.skid_marks) > 400:
                self.skid_marks.pop(0)

        new_rad = math.radians(car.angle)
        nfwd_x, nfwd_y = math.cos(new_rad), math.sin(new_rad)
        nright_x, nright_y = -nfwd_y, nfwd_x
        car.vx = nfwd_x * car.forward_speed + nright_x * car.lateral_speed
        car.vy = nfwd_y * car.forward_speed + nright_y * car.lateral_speed

        margin = 16.0
        car.x = float(np.clip(car.x + car.vx, margin, self.width - margin))
        car.y = float(np.clip(car.y + car.vy, margin, self.height - margin))

        if self.render_mode == "human":
            car.trail.append((car.x, car.y))
            if len(car.trail) > 45:
                car.trail.pop(0)

        self._update_car_lidar(car)

        # Muro morbido non bloccante: rallenta e penalizza, con timeout se resta fuori > 1.5s
        on_wall = self._check_car_collision(car)
        if on_wall:
            car.vx *= self.offtrack_speed_decay
            car.vy *= self.offtrack_speed_decay
            car.forward_speed *= self.offtrack_speed_decay
            reward -= self.offtrack_step_penalty
            if not car.was_on_wall:
                car.collisions_count += 1
                car.hit_flash_timer = 10
            car.offtrack_steps += 1
            if car.offtrack_steps > 90:
                car.crashed = True
                reward -= 25.0
                return reward, True
        else:
            car.offtrack_steps = 0
        car.was_on_wall = on_wall

        if car.forward_speed < -0.15:
            reward -= 0.18

        if abs(car.forward_speed) < 0.55:
            car.stall_steps += 1
            reward -= 0.06
            if car.stall_steps > 120:
                car.crashed = True
                reward -= 25.0
                return reward, True
        else:
            car.stall_steps = 0

        target_cp = self.checkpoints[car.current_cp_idx]
        curr_cp_dist = math.hypot(target_cp[0] - car.x, target_cp[1] - car.y)
        reward += 0.05 * float(np.clip(car.prev_cp_dist - curr_cp_dist, -15.0, 15.0))
        car.prev_cp_dist = curr_cp_dist

        if car.forward_speed > 0.0:
            reward += 0.28 * (car.forward_speed / self.max_ref_speed) + (0.09 if car.drs_active else 0.0)

        # Incentivo tattico di sorpasso: evita il tamponamento e premia lo spostamento su corsia libera
        if opp is not None:
            opp_is_ahead = (self._get_race_progress(opp) - self._get_race_progress(car)) > 0.0

            if opp_is_ahead and opp_dist < 265.0:
                if opp_dist > 65.0:
                    reward += 0.015 * float(np.clip(car.prev_opp_dist - opp_dist, -10.0, 10.0))
                if car.forward_speed > opp.forward_speed:
                    reward += 0.07

                # Penalizza chi resta incollato dietro al paraurti davanti (< 82 px e angolo < 15°)
                if opp_dist < 82.0 and abs(opp_rel_deg) < 15.0:
                    reward -= 0.22 * (1.0 - opp_dist / 82.0)

                # Premia chi esce lateralmente dalla scia su un lato con spazio LiDAR libero
                if opp_dist < 175.0 and 15.0 <= abs(opp_rel_deg) <= 72.0:
                    left_clear = min(car.lidar_readings[1:4]) / self.max_ray_length
                    right_clear = min(car.lidar_readings[7:10]) / self.max_ray_length
                    chosen_clear = left_clear if opp_rel_deg > 0 else right_clear
                    if chosen_clear > 0.22:
                        reward += 0.14

            car.prev_opp_dist = opp_dist

            if opp_dist < 265.0:
                if car.opp_was_ahead and not opp_is_ahead:
                    car.overtakes_count += 1
                    reward += self.overtake_bonus
                car.opp_was_ahead = opp_is_ahead

        min_ray = min(car.lidar_readings) / self.max_ray_length
        if min_ray < 0.16:
            reward -= 0.08 * (0.16 - min_ray) / 0.16
        if 0.0 <= car.forward_speed < 1.2:
            reward -= 0.05

        if curr_cp_dist <= self.cp_radius:
            reward += 15.0
            car.current_cp_idx = (car.current_cp_idx + 1) % len(self.checkpoints)
            if car.current_cp_idx == 0:
                car.laps_completed += 1
                reward += 40.0
                if car.laps_completed >= self.target_laps:
                    car.finished = True
                    reward += 100.0
                    if self.winner_name is None:
                        self.winner_name = car.name
                    return reward, True
            self._init_cp_distance(car)

        return reward, False

    def _get_car_hull_circles(self, car: VehicleState) -> list[tuple[float, float, float]]:
        rad = math.radians(car.angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        return [
            (car.x + cos_a * self._hull_offset, car.y + sin_a * self._hull_offset, self._hull_radius),
            (car.x - cos_a * self._hull_offset, car.y - sin_a * self._hull_offset, self._hull_radius),
        ]

    def _resolve_car_to_car_collision(self, c1: VehicleState, c2: VehicleState) -> bool:
        if c1.crashed or c2.crashed or c1.finished or c2.finished:
            return False

        max_overlap = 0.0
        col_nx, col_ny = 0.0, 0.0
        impact_x, impact_y = (c1.x + c2.x) * 0.5, (c1.y + c2.y) * 0.5

        for x1, y1, r1 in self._get_car_hull_circles(c1):
            for x2, y2, r2 in self._get_car_hull_circles(c2):
                dx, dy = x2 - x1, y2 - y1
                dist = math.hypot(dx, dy)
                min_dist = r1 + r2
                if 0.0 < dist < min_dist and (min_dist - dist) > max_overlap:
                    max_overlap = min_dist - dist
                    col_nx, col_ny = dx / dist, dy / dist
                    impact_x, impact_y = (x1 + x2) * 0.5, (y1 + y2) * 0.5

        if max_overlap <= 0.0:
            return False

        push = max_overlap * 0.65 + 1.2
        c1.x -= col_nx * push
        c1.y -= col_ny * push
        c2.x += col_nx * push
        c2.y += col_ny * push

        c1.vx = c1.vx * self.car_collision_decel - col_nx * 0.35
        c1.vy = c1.vy * self.car_collision_decel - col_ny * 0.35
        c2.vx = c2.vx * self.car_collision_decel + col_nx * 0.35
        c2.vy = c2.vy * self.car_collision_decel + col_ny * 0.35
        c1.forward_speed *= self.car_collision_decel
        c2.forward_speed *= self.car_collision_decel

        if self.render_mode == "human":
            self.collision_sparks.append({"x": impact_x, "y": impact_y, "ttl": 16})
        return True

    def step(self, action):
        self.steps += 1
        truncated = self.steps >= self.max_steps
        if self.collision_cooldown > 0:
            self.collision_cooldown -= 1

        if self.num_cars == 1:
            car = self.cars[0]
            if self.training_traffic and self.pace_car is not None:
                self._step_pace_car(car)

            reward, terminated = self._step_single_car(car, action)

            if self.training_traffic and self.pace_car is not None:
                if self._resolve_car_to_car_collision(car, self.pace_car) and self.collision_cooldown == 0:
                    self.collision_cooldown = 18
                    car.collisions_count += 1
                    reward -= self.car_collision_penalty

            car.total_reward += reward
            if self.render_mode == "human":
                self.render()

            return (
                self._get_car_obs(car),
                reward,
                terminated,
                truncated,
                {
                    "track": self.active_track_name,
                    "laps": car.laps_completed,
                    "checkpoint": car.current_cp_idx,
                    "speed": round(car.forward_speed, 2),
                    "overtakes": car.overtakes_count,
                    "finished": car.finished,
                },
            )

        rewards, done_flags = [], []
        for car, act in zip(self.cars, list(action)):
            r, done = self._step_single_car(car, act)
            car.total_reward += r
            rewards.append(r)
            done_flags.append(done)

        if len(self.cars) == 2:
            c1, c2 = self.cars[0], self.cars[1]
            if self._resolve_car_to_car_collision(c1, c2) and self.collision_cooldown == 0:
                self.collision_cooldown = 18
                for idx, c in enumerate((c1, c2)):
                    c.collisions_count += 1
                    c.hit_flash_timer = 15
                    c.total_reward -= self.car_collision_penalty
                    rewards[idx] -= self.car_collision_penalty

        terminated = any(c.finished for c in self.cars) or all(done_flags)
        if self.render_mode == "human":
            self.render()

        return (
            [self._get_car_obs(c) for c in self.cars],
            rewards,
            terminated,
            truncated,
            [
                {
                    "name": c.name,
                    "track": self.active_track_name,
                    "laps": c.laps_completed,
                    "reward": c.total_reward,
                    "collisions": c.collisions_count,
                    "overtakes": c.overtakes_count,
                }
                for c in self.cars
            ],
        )

    def _is_wall(self, x: float, y: float) -> bool:
        ix, iy = int(x), int(y)
        return (ix < 0 or ix >= self.width or iy < 0 or iy >= self.height) or bool(self.wall_mask[ix, iy])

    def _check_car_collision(self, car: VehicleState) -> bool:
        if self._is_wall(car.x, car.y):
            return True
        rad = math.radians(car.angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        for dx, dy in (
            (self._half_l, self._half_w),
            (self._half_l, -self._half_w),
            (-self._half_l, self._half_w),
            (-self._half_l, -self._half_w),
        ):
            if self._is_wall(car.x + dx * cos_a - dy * sin_a, car.y + dx * sin_a + dy * cos_a):
                return True
        return False

    def _update_car_lidar(self, car: VehicleState) -> None:
        """Calcola gli 11 raggi LiDAR rilevando sia i muri sia le auto avversarie."""
        angles = math.radians(car.angle) + self.ray_angles_rad[:, None]
        px = np.rint(car.x + np.cos(angles) * self.ray_dists[None, :]).astype(np.int32)
        py = np.rint(car.y + np.sin(angles) * self.ray_dists[None, :]).astype(np.int32)

        out = (px < 0) | (px >= self.width) | (py < 0) | (py >= self.height)
        hit_mask = out | self.wall_mask[np.clip(px, 0, self.width - 1), np.clip(py, 0, self.height - 1)]

        opp_r2 = (self.car_width * 0.78) ** 2
        for opp in self._get_active_opponents(car):
            dx, dy = px - opp.x, py - opp.y
            hit_mask |= (dx * dx + dy * dy) <= opp_r2

        has_hit = np.any(hit_mask, axis=1)
        dists = np.where(has_hit, self.ray_dists[np.argmax(hit_mask, axis=1)], self.max_ray_length).astype(np.float32)
        end_x = car.x + np.cos(angles[:, 0]) * dists
        end_y = car.y + np.sin(angles[:, 0]) * dists

        car.lidar_readings = dists.tolist()
        car.lidar_endpoints = list(zip(end_x.tolist(), end_y.tolist()))

    def _rel_cp_angle_norm(self, car: VehicleState, cp_idx: int) -> float:
        cp = self.checkpoints[cp_idx]
        target_deg = math.degrees(math.atan2(cp[1] - car.y, cp[0] - car.x))
        return ((target_deg - car.angle + 180.0) % 360.0 - 180.0) / 180.0

    def _get_car_obs(self, car: VehicleState) -> np.ndarray:
        norm_rays = [d / self.max_ray_length for d in car.lidar_readings]
        norm_speed = float(np.clip(car.forward_speed / self.max_ref_speed, -1.0, 1.0))
        norm_angle = self._rel_cp_angle_norm(car, car.current_cp_idx)
        norm_next_angle = self._rel_cp_angle_norm(car, (car.current_cp_idx + 1) % len(self.checkpoints))

        opp, opp_dist, opp_rel_deg, drs = self._get_nearest_opponent_telemetry(car)
        if opp is not None:
            progress_gap = float(np.clip((self._get_race_progress(opp) - self._get_race_progress(car)) / 3.0, -1.0, 1.0))
            rel_opp_speed = float(np.clip((opp.forward_speed - car.forward_speed) / self.max_ref_speed, -1.0, 1.0))
        else:
            progress_gap, rel_opp_speed = 0.0, 0.0

        return np.array(
            norm_rays
            + [
                norm_speed,
                norm_angle,
                norm_next_angle,
                min(1.0, opp_dist / self.opp_sensor_range),
                opp_rel_deg / 180.0,
                1.0 if drs else 0.0,
                progress_gap,
                rel_opp_speed,
            ],
            dtype=np.float32,
        )

    def _draw_car_sprite_hd(self, car: VehicleState) -> pygame.Surface:
        scale = 4
        w, h = (self.car_length + 14) * scale, (self.car_width + 12) * scale
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        cx, cy = w // 2, h // 2

        pygame.draw.ellipse(surf, (0, 0, 0, 85), (10, 14, w - 20, h - 16))
        for wy in (4, h - 22):
            pygame.draw.rect(surf, (18, 20, 24), (cx - 52, wy, 34, 18), border_radius=5)
            pygame.draw.rect(surf, (55, 60, 70), (cx - 48, wy + 3, 26, 4), border_radius=2)

        for wy in (14, h - 14):
            wheel = pygame.Surface((32, 16), pygame.SRCALPHA)
            pygame.draw.rect(wheel, (18, 20, 24), (0, 0, 32, 16), border_radius=4)
            pygame.draw.rect(wheel, (65, 70, 82), (4, 3, 24, 3), border_radius=2)
            rot_w = pygame.transform.rotozoom(wheel, -car.steer_angle, 1.0)
            surf.blit(rot_w, rot_w.get_rect(center=(cx + 34, wy)).topleft)

        for y1, y2, w_arm in ((cy - 14, 16, 4), (cy + 14, h - 16, 4)):
            pygame.draw.line(surf, (30, 34, 40), (cx + 28, y1), (cx + 34, y2), w_arm)
        for y1, y2 in ((cy - 16, 14), (cy + 16, h - 14)):
            pygame.draw.line(surf, (30, 34, 40), (cx - 32, y1), (cx - 36, y2), 5)

        wing_col = (0, 255, 130) if car.drs_active else (22, 26, 34)
        pygame.draw.rect(surf, wing_col, (14, 16, 18, h - 32), border_radius=4)
        pygame.draw.rect(surf, car.color_accent, (12, 14, 22, 4), border_radius=2)
        pygame.draw.rect(surf, car.color_accent, (12, h - 18, 22, 4), border_radius=2)

        body_color = (255, 245, 180) if (car.hit_flash_timer > 0 and car.hit_flash_timer % 3 == 0) else car.color_main
        body_pts = [
            (24, 24), (cx - 12, 16), (cx + 22, 18), (w - 24, cy - 11),
            (w - 18, cy), (w - 24, cy + 11), (cx + 22, h - 18), (cx - 12, h - 16), (24, h - 24),
        ]
        pygame.draw.polygon(surf, body_color, body_pts)
        pygame.draw.polygon(
            surf,
            (255, 255, 255, 55),
            [(36, cy - 10), (cx + 12, cy - 12), (w - 30, cy - 5), (w - 30, cy - 1), (cx + 12, cy - 4), (36, cy - 3)],
        )
        pygame.draw.polygon(surf, car.color_accent, body_pts, 3)

        pygame.draw.rect(surf, car.color_accent, (w - 28, 12, 12, h - 24), border_radius=3)
        pygame.draw.rect(surf, (20, 24, 30), (w - 24, 16, 5, h - 32), border_radius=2)
        pygame.draw.ellipse(surf, (18, 22, 28), (cx - 22, cy - 15, 42, 30))
        pygame.draw.arc(surf, car.color_accent, (cx - 12, cy - 13, 34, 26), -1.3, 1.3, 4)
        pygame.draw.circle(surf, (255, 215, 40), (cx - 4, cy), 10)
        pygame.draw.arc(surf, (20, 24, 32), (cx - 10, cy - 8, 14, 16), -0.9, 0.9, 4)

        if car.throttle_cmd > 0.2 and car.forward_speed > 2.5:
            flame_col = (0, 240, 255) if car.drs_active else (255, 145, 25)
            fl = int(14 * car.throttle_cmd)
            pygame.draw.polygon(surf, flame_col, [(14, cy - 6), (14 - fl, cy), (14, cy + 6)])
            pygame.draw.polygon(surf, (255, 255, 220), [(14, cy - 3), (14 - fl // 2, cy), (14, cy + 3)])

        brake_col = (245, 250, 255) if car.forward_speed < -0.15 else ((255, 30, 30) if car.brake_cmd > 0.2 else (120, 15, 15))
        pygame.draw.rect(surf, brake_col, (12, cy - 6, 5, 12), border_radius=2)
        return surf

    def render(self):
        if self.render_mode != "human":
            return

        if self.screen is None:
            pygame.display.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Extended Grand Prix RL - Continuous Control (SAC vs PPO)")
            self.fx_layer = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("segoeui,consolas", 14)
            self.font_small = pygame.font.SysFont("segoeui,consolas", 12, bold=True)
            self.font_bold = pygame.font.SysFont("segoeui,consolas", 15, bold=True)
            self.font_big = pygame.font.SysFont("segoeui,consolas", 28, bold=True)

        if self.visual_surface is None:
            self.visual_surface = self._build_visual_track()

        pygame.event.pump()
        self.screen.blit(self.visual_surface, (0, 0))
        self.fx_layer.fill((0, 0, 0, 0))

        for sx, sy in self.skid_marks:
            pygame.draw.circle(self.fx_layer, (18, 20, 24, 95), (int(sx), int(sy)), 2)

        active_cps = {c.current_cp_idx for c in self.cars if not c.crashed}
        for idx, cp in enumerate(self.checkpoints):
            if idx in active_cps:
                pygame.draw.circle(self.fx_layer, (255, 190, 20, 28), cp, int(self.cp_radius))
                pygame.draw.circle(self.fx_layer, (255, 195, 30, 180), cp, int(self.cp_radius), 2)
                pygame.draw.circle(self.fx_layer, (255, 215, 60, 230), cp, 5)
            else:
                pygame.draw.circle(self.fx_layer, (140, 155, 175, 45), cp, int(self.cp_radius), 1)

        render_list = list(self.cars) + ([self.pace_car] if self.pace_car is not None else [])

        for car in render_list:
            if len(car.trail) > 2:
                n_pts = len(car.trail)
                for idx in range(1, n_pts):
                    alpha = int(140 * (idx / n_pts))
                    col = (0, 255, 150, alpha) if car.drs_active else (*car.color_main, alpha)
                    pygame.draw.line(self.fx_layer, col, car.trail[idx - 1], car.trail[idx], 3)

            if not car.crashed and car.lidar_readings:
                for dist, ep in zip(car.lidar_readings, car.lidar_endpoints):
                    ratio = dist / self.max_ray_length
                    r, g = int(255 * (1.0 - ratio)), int(235 * ratio)
                    pygame.draw.line(self.fx_layer, (r, g, 60, 85), (car.x, car.y), ep, 1)
                    pygame.draw.circle(self.fx_layer, (r, g, 60, 160), (int(ep[0]), int(ep[1])), 3)

            if car.drs_active:
                pygame.draw.circle(self.fx_layer, (0, 255, 140, 45), (int(car.x), int(car.y)), 24)

        self.screen.blit(self.fx_layer, (0, 0))

        for car in render_list:
            rot_car = pygame.transform.rotozoom(self._draw_car_sprite_hd(car), -car.angle, 0.25)
            self.screen.blit(rot_car, rot_car.get_rect(center=(car.x, car.y)).topleft)

            tag = self.font_small.render(
                f"{car.name} • BOOST" if car.drs_active else car.name,
                True,
                (0, 255, 140) if car.drs_active else (240, 245, 250),
            )
            tag_bg = pygame.Surface((tag.get_width() + 8, tag.get_height() + 2), pygame.SRCALPHA)
            tag_bg.fill((12, 16, 24, 175))
            pygame.draw.rect(tag_bg, (*car.color_main, 180), (0, 0, tag_bg.get_width(), tag_bg.get_height()), 1, border_radius=4)
            tx, ty = int(car.x) - tag_bg.get_width() // 2, int(car.y) - 29
            self.screen.blit(tag_bg, (tx, ty))
            self.screen.blit(tag, (tx + 4, ty + 1))

        remaining_sparks = []
        for sp in self.collision_sparks:
            ix, iy, ttl = int(sp["x"]), int(sp["y"]), sp["ttl"]
            rad_sp = (17 - ttl) * 2 + 4
            spark_s = pygame.Surface((rad_sp * 2 + 8, rad_sp * 2 + 8), pygame.SRCALPHA)
            c_sp = rad_sp + 4
            alpha_sp = int(230 * (ttl / 16.0))
            pygame.draw.circle(spark_s, (255, 195, 40, alpha_sp), (c_sp, c_sp), rad_sp, 2)
            pygame.draw.circle(spark_s, (255, 95, 25, alpha_sp), (c_sp, c_sp), max(2, rad_sp // 2))
            self.screen.blit(spark_s, (ix - c_sp, iy - c_sp))
            self.screen.blit(
                self.font_bold.render(f"CONTATTO -{self.car_collision_penalty:.0f} pt", True, (255, 95, 75)),
                (ix - 55, iy - 34 - (16 - ttl)),
            )
            if ttl > 1:
                sp["ttl"] = ttl - 1
                remaining_sparks.append(sp)
        self.collision_sparks = remaining_sparks

        board_w, board_h = 780, 34 + len(self.cars) * 30
        hud_bg = pygame.Surface((board_w, board_h), pygame.SRCALPHA)
        hud_bg.fill((12, 16, 24, 215))
        pygame.draw.rect(hud_bg, (85, 135, 190, 190), (0, 0, board_w, board_h), 1, border_radius=8)
        self.screen.blit(hud_bg, (14, 14))

        self.screen.blit(
            self.font_bold.render(
                f"CIRCUITO: {self.active_track_name.upper()} ({self.target_laps} GIRI)  •  CONTROLLO CONTINUO",
                True,
                (255, 215, 0),
            ),
            (28, 20),
        )

        ranked = sorted(self.cars, key=lambda c: (c.laps_completed, c.current_cp_idx, c.total_reward), reverse=True)
        for pos, c in enumerate(ranked, start=1):
            kmh = int(c.forward_speed * 32)
            drs_tag = "BOOST " if c.drs_active else "DRS --"
            status = "ARRIVO!" if c.finished else f"Giro {c.laps_completed + 1}/{self.target_laps}"
            line = (
                f"P{pos}  [{c.name}]  {status:<9}  |  CP {c.current_cp_idx:2d}/{len(self.checkpoints)}  |  "
                f"{kmh:3d} km/h  ({drs_tag})  |  Sorpassi: {c.overtakes_count}  |  {c.total_reward:6.1f} pt"
            )
            self.screen.blit(self.font.render(line, True, c.color_main), (28, 22 + pos * 28))

        if self.winner_name is not None:
            banner = pygame.Surface((540, 82), pygame.SRCALPHA)
            banner.fill((10, 15, 25, 235))
            pygame.draw.rect(banner, (255, 215, 0), (0, 0, 540, 82), 2, border_radius=10)
            banner.blit(self.font_big.render(f"VINCITORE: {self.winner_name}!", True, (255, 215, 0)), (125, 12))
            banner.blit(
                self.font.render("Traguardo 3 giri tagliato! Premi R per una nuova gara.", True, (235, 240, 245)),
                (85, 50),
            )
            self.screen.blit(banner, (self.width // 2 - 270, self.height // 2 - 41))
        if getattr(self, "show_controls_legend", True):
            legend_text = getattr(
            self,
            "controls_legend_text",
            "[1-4] Pista  |  [R] Nuova gara  |  [H] Legenda  |  [ESC] Esci",
            )
            font = self.font_small or self.font
            if font is not None:
                text_surf = font.render(legend_text, True, (238, 242, 248))
                pad_x, pad_y = 14, 7
                box_w = min(self.width - 24, text_surf.get_width() + pad_x * 2)
                box_h = text_surf.get_height() + pad_y * 2
                box_x = (self.width - box_w) // 2
                box_y = self.height - box_h - 10

                overlay = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
                overlay.fill((14, 17, 24, 215))
                pygame.draw.rect(
                overlay,
                (100, 118, 145, 190),
                overlay.get_rect(),
                width=1,
                border_radius=6,
                )
                self.screen.blit(overlay, (box_x, box_y))
                self.screen.blit(text_surf, (box_x + pad_x, box_y + pad_y))

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            self.screen = None