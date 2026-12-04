"""Real-time simulated world: the F1TENTH gym stepping at 100 Hz in the background, plus cameras.

The JetRacer look-alike classes (SimRacecar, SimCamera) talk to a SimWorld the same way the real
NvidiaRacecar talks to the PCA9685 and CSICamera talks to the IMX219.
"""
from __future__ import annotations

import collections
import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from . import tracks
from ._gym import (
    CollisionCheckMode,
    ControlConfig,
    EnvConfig,
    F110Env,
    LiDARConfig,
    LongitudinalActionType,
    ObservationConfig,
    ObservationType,
    SimulationConfig,
    SteerActionType,
)
from .camera import CameraConfig, CameraRenderer, TrackStyle
from .obstacles import LABEL_COLORS_BGR, gap_to_car, random_layout
from .vehicle import TT02_PARAMETERS, CarHardware

CAR_COLORS_BGR = [(40, 40, 220), (220, 90, 30), (60, 160, 40), (0, 170, 230)]


def build_config(track_path: str, num_agents: int = 1, timestep: float = 0.01, seed: int = 0,
                 params=TT02_PARAMETERS) -> EnvConfig:
    """F1TENTH gym config for JetRacers. The lidar is kept only for wall-collision detection."""
    return EnvConfig(
        seed=seed,
        map_name=track_path,
        params=params,
        num_agents=num_agents,
        control_config=ControlConfig(longitudinal_mode=LongitudinalActionType.SPEED,
                                     steering_mode=SteerActionType.STEERING_ANGLE),
        simulation_config=SimulationConfig(timestep=timestep, integrator_timestep=timestep, max_laps=None),
        observation_config=ObservationConfig(type=ObservationType.DIRECT),
        lidar_config=LiDARConfig(num_beams=360, field_of_view=2 * math.pi - 0.02, noise_std=0.0, range_max=10.0,
                                 base_link_to_lidar_tf=(params.collision_body_center_x, 0.0, 0.0)),
        collision_check=CollisionCheckMode.LIDAR_SCAN,
        render_enabled=False,
    )


@dataclass
class Faults:
    """Optional hardware faults, to practise writing robust driving code."""

    camera_freeze_rate: float = 0.0      # camera stalls per second
    camera_freeze_seconds: float = 0.8   # how long a stall lasts
    i2c_error_rate: float = 0.0          # chance that a servo-driver write fails with OSError 121


class SimWorld:
    _shared: "SimWorld | None" = None

    @classmethod
    def shared(cls, **kwargs) -> "SimWorld":
        """One world per Python kernel, reused by every SimRacecar / SimCamera that isn't given one."""
        w = cls._shared
        if w is not None and not w.closed and (not kwargs or kwargs == w._kwargs):
            return w
        if w is not None:
            w.close()
        cls._shared = cls(**kwargs)
        cls._shared._kwargs = kwargs
        return cls._shared

    def __init__(self, track: str = "rectangle", num_agents: int = 1, camera: CameraConfig | None = None,
                 style: TrackStyle | None = None, device: str | None = None, timestep: float = 0.01,
                 seed: int = 0, realtime: bool = True, faults: Faults | dict | None = None):
        self._kwargs = {}
        self.track_name = track
        self.track_path = tracks.resolve(track)
        self.num_agents = num_agents
        self.timestep = timestep
        self.params = TT02_PARAMETERS
        self.env = F110Env(build_config(self.track_path, num_agents, timestep, seed, self.params))
        # The gym ends a race episode on any contact; here contact is handled by a bumper model instead.
        self.env.sim.ttc_threshold = -1.0
        self.track = self.env.track
        L, W = self.params.length, self.params.width
        side = np.linspace(-L / 2, L / 2, 15)  # dense enough that thin walls can't slip between points
        end = np.linspace(-W / 2, W / 2, 8)
        self._outline = (np.concatenate([side, side, np.full(8, L / 2), np.full(8, -L / 2)]),
                         np.concatenate([np.full(15, W / 2), np.full(15, -W / 2), end, end]))
        self._contact = np.zeros(num_agents, bool)
        self.renderer = CameraRenderer(self.track, camera, style, device, seed, car_length=self.params.length,
                                       car_width=self.params.width, car_center_x=self.params.collision_body_center_x)
        self.hardware = [CarHardware(self.params) for _ in range(num_agents)]
        self.faults = faults if isinstance(faults, Faults) else Faults(**(faults or {}))
        self.rng = np.random.default_rng(seed)
        self.half_width = tracks.lane_half_width(self.track_path) or self._estimate_half_width()
        self.lap_length = float(self.track.centerline.s_frame_max)
        self._lock = threading.RLock()
        self.poses = np.zeros((num_agents, 3))
        self.speeds = np.zeros(num_agents)
        self.frenet = np.zeros((num_agents, 3))
        self.colliding = np.zeros(num_agents, bool)
        self.trails = [collections.deque(maxlen=1500) for _ in range(num_agents)]
        self._frozen_until = 0.0
        self.closed = False
        self.paused = False
        self.sim_time = 0.0
        self._map_base = None
        self._map_key = None
        # obstacles (the Obstacles tab): only on the track while obstacles_on is set
        self.obstacles: list = []
        self.obstacles_on = False
        self.obstacle_config = dict(count=0, kinds=None, reshuffle=False, patterns=None, bends=True)
        self.obstacle_stats = dict(passed=0, hit=0)
        self._obs_prev: dict = {}
        self._obs_hit: set = set()
        self._group_end: dict = {}
        self._reshuffle_due = False
        self.reset()
        self.step()  # compile the gym's numba code before the clock starts
        self._stop = threading.Event()
        self._thread = None
        if realtime:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="SimWorld")
            self._thread.start()

    # ------------------------------------------------------------------ simulation
    def _estimate_half_width(self) -> float:
        cl = self.track.centerline
        pts = np.stack([cl.xs, cl.ys], 1)
        r = self.renderer
        col = ((pts[:, 0] - r.ox) / r.res).astype(int).clip(0, r.map_w - 1)
        row = ((pts[:, 1] - r.oy) / r.res).astype(int).clip(0, r.map_h - 1)
        return float(np.median(r.edt_np[row, col]))

    def _loop(self) -> None:
        next_t = time.perf_counter()
        while not self._stop.is_set():
            if not self.paused:
                self.step()
            next_t += self.timestep
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.25:  # fell behind (e.g. heavy training): don't try to catch up
                next_t = time.perf_counter()

    def step(self) -> None:
        with self._lock:
            sim = self.env.sim
            actions = np.array([hw.action(self.speeds[i]) for i, hw in enumerate(self.hardware)], dtype=np.float32)
            before = sim.state.state.copy()
            gaps_before = [self._clearance(p, exclude=i) for i, p in enumerate(sim.state.poses)]
            obs, _, _, _, info = self.env.step(actions)
            # Bumper contact: a car can't push into a wall or another car, but it can back or steer away.
            blocked = False
            for i in range(self.num_agents):
                gap = self._clearance(sim.state.poses[i], exclude=i)
                if gap < 0.0 and gap < gaps_before[i] - 1e-6:
                    state = before[i].copy()
                    state[[3, 5, 6]] = 0.0  # stop: speed, yaw rate, slip angle (index 4 is the heading)
                    self._set_agent_state(i, state)
                    blocked = True
                    self._contact[i] = True
                else:
                    self._contact[i] = gap < 0.003
            if blocked:
                obs = self.env.observation_type.observe()
            self._ingest(obs, info)
            if self.obstacles_on and self.obstacles:
                self._track_obstacles()
                if self._reshuffle_due:
                    self._reshuffle_due = False
                    self.shuffle_obstacles()

    def _clearance(self, pose, exclude: int | None = None) -> float:
        """Smallest gap (m) between the car body and any wall or other car; negative = touching."""
        x, y, yaw = (float(v) for v in pose)
        L, W, cx = self.params.length, self.params.width, self.params.collision_body_center_x
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = self._outline
        px = x + (cx + lx) * c - ly * s
        py = y + (cx + lx) * s + ly * c
        r = self.renderer
        col = (px - r.ox) / r.res - 0.5
        row = (py - r.oy) / r.res - 0.5
        d = ndimage.map_coordinates(r.edt_np, [row, col], order=1, mode="constant", cval=0.0)
        gap = float(d.min()) - r.res * 0.5
        bx, by = x + cx * c, y + cx * s
        for j in range(self.num_agents):  # other cars as circles around their body centre
            if j == exclude:
                continue
            ox, oy, oyaw = self.env.sim.state.poses[j]
            ocx, ocy = ox + cx * math.cos(oyaw), oy + cx * math.sin(oyaw)
            gap = min(gap, math.hypot(bx - ocx, by - ocy) - 2 * (W / 2 + 0.03))
        if self.obstacles_on:
            rect = (bx, by, yaw, L / 2, W / 2)
            for ob in self.obstacles:
                if abs(ob.x - bx) < 0.8 and abs(ob.y - by) < 0.8:
                    gap = min(gap, gap_to_car(ob, rect, (px, py)))
        return gap

    def _track_obstacles(self) -> None:
        """Count obstacle spots (a single, a gap row or a chicane) touched, and spots driven past untouched (car 0)."""
        x, y, yaw = (float(v) for v in self.poses[0])
        L, W, cx = self.params.length, self.params.width, self.params.collision_body_center_x
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = x + cx * c, y + cx * s
        lx, ly = self._outline
        outline = (x + (cx + lx) * c - ly * s, y + (cx + lx) * s + ly * c)
        s_car, lap = float(self.frenet[0][0]), self.lap_length
        for ob in self.obstacles:
            if (ob.group not in self._obs_hit and abs(ob.x - bx) < 0.8 and abs(ob.y - by) < 0.8
                    and gap_to_car(ob, (bx, by, yaw, L / 2, W / 2), outline) < 0.004):
                self._obs_hit.add(ob.group)
                self.obstacle_stats["hit"] += 1
        for g, s_end in self._group_end.items():
            ahead = (s_end - s_car) % lap
            prev = self._obs_prev.get(g)
            if prev is not None and prev < 1.0 and ahead > lap - 1.0:  # just drove past its last obstacle
                if g not in self._obs_hit:
                    self.obstacle_stats["passed"] += 1
                self._obs_hit.discard(g)
            self._obs_prev[g] = ahead

    def _groups_changed(self) -> None:
        lap = self.lap_length
        ends: dict = {}
        for ob in self.obstacles:  # the last obstacle of each spot along the lap (a spot may wrap past the start)
            if ob.group not in ends or (ob.s - ends[ob.group]) % lap < lap / 2:
                ends[ob.group] = ob.s
        self._group_end = ends
        self._obs_prev, self._obs_hit = {}, set()

    def shuffle_obstacles(self, count: int | None = None, kinds=None, seed: int | None = None,
                          patterns=None, bends: bool | None = None) -> list:
        """New random obstacle layout (none within 1 m behind to 2.5 m in front of car 0)."""
        with self._lock:
            cfg = self.obstacle_config
            if count is not None:
                cfg["count"] = int(count)
            if kinds is not None:
                cfg["kinds"] = list(kinds)
            if patterns is not None:
                cfg["patterns"] = list(patterns)
            if bends is not None:
                cfg["bends"] = bool(bends)
            rng = np.random.default_rng(seed) if seed is not None else self.rng
            self.obstacles = random_layout(self, cfg["count"], cfg["kinds"], rng,
                                           keep_clear=(float(self.frenet[0][0]), 1.0, 2.5),
                                           patterns=cfg.get("patterns"), bends=cfg.get("bends", True))
            self._groups_changed()
            return self.obstacles

    def set_obstacles(self, obstacles) -> None:
        with self._lock:
            self.obstacles = list(obstacles)
            self._groups_changed()

    def reset_obstacle_stats(self) -> None:
        with self._lock:
            self.obstacle_stats = dict(passed=0, hit=0)
            self._obs_prev, self._obs_hit = {}, set()

    def spot_before_obstacle(self, rng=None, near: float = 0.3, far: float = 2.5) -> bool:
        """Put car 0 somewhere 0.3-2.5 m before a random obstacle, a bit off the centre and angled."""
        rng = rng or self.rng
        if not self.obstacles:
            return False
        for _ in range(50):
            ob = self.obstacles[int(rng.integers(len(self.obstacles)))]
            s = ob.s - float(rng.uniform(near, far))
            room = self.room_at(s)
            offset = float(rng.uniform(-0.7, 0.7) * room)
            heading = float(rng.normal(0, 0.12))
            if self._clearance(self.frenet_to_pose(s, offset, heading), exclude=0) > 0.03:
                self.place(0, s=s, offset=offset, heading=heading)
                return True
        return False

    def avoid_guide(self, zone: float = 2.0, margin: float = 0.07, agent: int = 0):
        """A good place to steer to around the obstacles ahead (world x, y), or None when none is within
        `zone` metres of the bumper: the free gap across the road nearest to the car's line, at the obstacles'
        distance (at least 0.7 m ahead). The teacher's answer for the Teach step, like the lane guide in Collect."""
        with self._lock:
            s_car, off_car, _ = (float(v) for v in self.frenet[agent])
            obstacles = list(self.obstacles)
        lap, front = self.lap_length, self.params.collision_body_center_x + self.params.length / 2
        ahead = [(((ob.s - s_car) % lap), ob) for ob in obstacles]
        ahead = [(d, ob) for d, ob in ahead if d < zone + front + 0.3 or d > lap - 0.4]
        if not ahead:
            return None
        d0 = min((d if d < lap / 2 else d - lap) for d, _ in ahead)
        row = [ob for d, ob in ahead if abs((d if d < lap / 2 else d - lap) - d0) < 0.3]
        s_row = s_car + d0
        half = self.half_width_at(s_row)
        car_half = self.params.width / 2 + margin
        _, _, lane_yaw = self.frenet_to_pose(s_row, 0.0, 0.0)
        blocked = sorted((ob.offset - ob.across(lane_yaw) - car_half, ob.offset + ob.across(lane_yaw) + car_half)
                         for ob in row)
        free, lo = [], -half + car_half          # where the car's centre line can pass
        for a, b in blocked:
            if a > lo:
                free.append((lo, a))
            lo = max(lo, b)
        if half - car_half > lo:
            free.append((lo, half - car_half))
        if not free:
            return None
        def dist(iv):
            return 0.0 if iv[0] <= off_car <= iv[1] else min(abs(off_car - iv[0]), abs(off_car - iv[1]))
        a, b = min(free, key=dist)
        inset = min(0.05, (b - a) / 2)
        target = float(np.clip(off_car, a + inset, b - inset))
        x, y, _ = self.frenet_to_pose(max(s_row, s_car + 0.7), target, 0.0)
        return float(x), float(y)

    def _set_agent_state(self, i: int, state) -> None:
        sim = self.env.sim
        sim.state.state[i] = state
        sim.state.standard_state[i] = sim.standard_state_fn(state).astype(np.float32)
        sim.state.poses[i] = (state[0], state[1], state[4])
        sim.state.frenet[i] = self.track.cartesian_to_frenet(float(state[0]), float(state[1]), float(state[4]))
        sim.state.collisions[i] = 0.0

    def _ingest(self, obs, info) -> None:
        self.sim_time = float(info["sim_time"])
        for i, aid in enumerate(self.env.agent_ids):
            o = obs[aid]
            st = o["std_state"]
            self.poses[i] = (st[0], st[1], st[4])
            self.speeds[i] = st[3]
            self.frenet[i] = o["frenet_pose"]
            col = bool(self._contact[i])
            if col and not self.colliding[i]:
                self.stats[i]["collisions"] += 1
            self.colliding[i] = col
            laps = int(o["lap_count"])  # the gym restarts its lap count whenever cars are placed
            if laps > self._env_laps[i]:
                self.stats[i]["laps"] += laps - self._env_laps[i]
                if i == 0 and self.obstacles_on and self.obstacle_config.get("reshuffle"):
                    self._reshuffle_due = True
                self.stats[i]["lap_times"].append(float(o["lap_time"]))
                self._env_laps[i] = laps
            trail = self.trails[i]
            if not trail or math.hypot(trail[-1][0] - st[0], trail[-1][1] - st[1]) > 0.03:
                trail.append((float(st[0]), float(st[1])))
            self.stats[i]["abs_offset_sum"] += abs(float(o["frenet_pose"][1])) * (abs(st[3]) > 0.05)
            self.stats[i]["moving_steps"] += abs(st[3]) > 0.05

    def reset(self, poses=None) -> None:
        """Put every car back at the start line (or at `poses`, N x 3) and clear laps and stats."""
        with self._lock:
            if poses is None:
                poses = np.array([self.frenet_to_pose(-0.9 * i, 0.18 * (-1) ** i if i else 0.0, 0.0)
                                  for i in range(self.num_agents)])
            self.stats = [dict(collisions=0, laps=0, lap_times=[], abs_offset_sum=0.0, moving_steps=0)
                          for _ in range(self.num_agents)]
            for trail in self.trails:
                trail.clear()
            self._reset_env(poses)

    def _reset_env(self, poses) -> None:
        obs, info = self.env.reset(options={"poses": np.asarray(poses, dtype=np.float64)})
        self._env_laps = [0] * self.num_agents
        self._obs_prev, self._obs_hit = {}, set()
        self.speeds[:] = 0.0
        self.colliding[:] = False
        self._contact[:] = False
        self._ingest(obs, info)

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def close(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
        self.closed = True

    # ------------------------------------------------------------------ placing cars (data collection)
    def frenet_to_pose(self, s: float, offset: float = 0.0, heading: float = 0.0) -> np.ndarray:
        """Pose at distance s along the centerline, `offset` metres to the left, `heading` radians off the lane."""
        return np.array(self.track.frenet_to_cartesian(s % self.lap_length, offset, heading), dtype=float)

    def place(self, agent: int = 0, s: float | None = None, offset: float | None = None,
              heading: float | None = None) -> None:
        """Teleport a car (keeps its current s/offset/heading for anything not given). Stops it, resets lap timing."""
        with self._lock:
            cur = self.frenet[agent]
            s = float(cur[0] if s is None else s)
            offset = float(cur[1] if offset is None else offset)
            heading = float(cur[2] if heading is None else heading)
            poses = self.poses.copy()
            poses[agent] = self.frenet_to_pose(s, offset, heading)
            self.trails[agent].clear()
            self._reset_env(poses)

    def advance(self, distance: float, agent: int = 0) -> None:
        with self._lock:
            self.place(agent, s=float(self.frenet[agent][0]) + distance)

    def half_width_at(self, s: float) -> float:
        """Distance from the centerline to the nearest wall at s (half the local lane width)."""
        x, y, _ = self.frenet_to_pose(s)
        r = self.renderer
        col, row = (x - r.ox) / r.res - 0.5, (y - r.oy) / r.res - 0.5
        return float(ndimage.map_coordinates(r.edt_np, [[row], [col]], order=1)[0])

    def room_at(self, s: float, margin: float = 0.05) -> float:
        """How far the car's centre can move off the centerline at s without touching a wall."""
        return max(0.05, self.half_width_at(s) - self.params.width / 2 - margin)

    def random_pose(self, agent: int = 0, recovery: bool = False) -> None:
        """Random spot on the track. recovery=True: near a wall and/or angled badly, so you can teach getting back."""
        r = self.rng
        for _ in range(50):
            s = r.uniform(0, self.lap_length)
            room = self.room_at(s)
            if recovery:
                side = r.choice([-1, 1])
                offset = side * r.uniform(0.45, 1.0) * room
                heading = r.choice([side, -side]) * r.uniform(0.18, 0.6)
            else:
                offset = r.uniform(-0.5, 0.5) * room
                heading = r.normal(0, 0.08)
            pose = self.frenet_to_pose(s, offset, heading)
            if self._pose_clear(pose):
                self.place(agent, s, offset, heading)
                return

    def _pose_clear(self, pose) -> bool:
        x, y, yaw = pose
        L, W, cx = self.params.length, self.params.width, self.params.collision_body_center_x
        c, s = math.cos(yaw), math.sin(yaw)
        r = self.renderer
        for lx in (cx - L / 2, cx, cx + L / 2):
            for ly in (-W / 2, 0, W / 2):
                px, py = x + lx * c - ly * s, y + lx * s + ly * c
                col, row = int((px - r.ox) / r.res), int((py - r.oy) / r.res)
                if not (0 <= col < r.map_w and 0 <= row < r.map_h) or r.edt_np[row, col] < 0.04:
                    return False
        if self.obstacles_on and self._clearance(pose, exclude=0) < 0.04:
            return False
        return True

    # ------------------------------------------------------------------ hardware I/O
    def write_channel(self, agent: int, channel: int, value: float) -> None:
        if self.faults.i2c_error_rate and self.rng.random() < self.faults.i2c_error_rate:
            raise OSError(121, "Remote I/O error")
        self.hardware[agent].set_channel(channel, value)

    def wait_camera_fault(self) -> None:
        """Block while the simulated camera is stalled (like a real CSI camera that stops delivering frames)."""
        now = time.time()
        if self.faults.camera_freeze_rate and now >= self._frozen_until:
            if self.rng.random() < self.faults.camera_freeze_rate / 60.0:
                self._frozen_until = now + self.faults.camera_freeze_seconds
        if now < self._frozen_until:
            time.sleep(self._frozen_until - now)

    # ------------------------------------------------------------------ sensing
    def render(self, agent: int = 0) -> np.ndarray:
        with self._lock:
            pose = self.poses[agent].copy()
            others = [self.poses[j].copy() for j in range(self.num_agents) if j != agent]
            obstacles = list(self.obstacles) if self.obstacles_on else ()
        return self.renderer.render(pose, others, obstacles)

    def render_views(self, agent: int = 0, views=("main",), ids: bool = False) -> dict:
        """Several picture sizes of the same moment (see CameraRenderer.render_views), plus "pose"."""
        with self._lock:
            pose = self.poses[agent].copy()
            others = [self.poses[j].copy() for j in range(self.num_agents) if j != agent]
            obstacles = list(self.obstacles) if self.obstacles_on else ()
        out = self.renderer.render_views(pose, others, obstacles, views, ids)
        out["pose"], out["obstacles"] = pose, obstacles
        return out

    def ideal_target(self, agent: int = 0, lookahead: float = 0.9):
        """Pixel (u, v) of the lane centre `lookahead` metres ahead: a reference answer for where to click."""
        with self._lock:
            s = float(self.frenet[agent][0])
            pose = self.poses[agent].copy()
        for la in np.linspace(lookahead, 0.3, 7):
            x, y, _ = self.frenet_to_pose(s + la)
            uv = self.renderer.world_to_pixel(pose, [(x, y)])[0]
            if not np.isnan(uv).any():
                return float(uv[0]), float(uv[1])
        return None

    def summary(self, agent: int = 0) -> dict:
        st = self.stats[agent]
        laps = st["lap_times"]
        return dict(laps=st["laps"], last_lap=laps[-1] if laps else None, best_lap=min(laps) if laps else None,
                    collisions=st["collisions"], speed=float(self.speeds[agent]),
                    mean_offset_cm=100 * st["abs_offset_sum"] / max(1, st["moving_steps"]),
                    esc=self.hardware[agent].esc.status)

    # ------------------------------------------------------------------ top-down map
    THEMES = {
        "classic": dict(floor=(235, 235, 235), outside=(205, 205, 205), tape=(40, 40, 40), line=(180, 180, 180),
                        fov=(120, 200, 255), cars=CAR_COLORS_BGR, outline=None),
        "app": dict(floor=(255, 255, 255), outside=(234, 229, 229), tape=(72, 72, 72), line=(222, 220, 220),
                    fov=(255, 132, 10), cars=[(255, 132, 10), (10, 159, 255), (222, 82, 175), (89, 199, 52)],
                    outline=(255, 255, 255)),
    }

    def _build_map_base(self, size: int, theme: str = "classic"):
        r = self.renderer
        th = self.THEMES[theme]
        edt = r.edt_np
        img = np.empty(edt.shape + (3,), np.uint8)
        img[:] = th["floor"]
        img[edt <= 0] = th["outside"]
        if r.style.tape_at_walls:
            img[(edt > 0) & (edt < r.style.tape_width)] = th["tape"]
        img = np.flipud(img).copy()  # north up
        h, w = img.shape[:2]
        scale = size / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        cl = self.track.centerline
        pts = np.stack([cl.xs, cl.ys], 1)
        self._map_scale, self._map_size = scale, img.shape[:2]
        cv2.polylines(img, [self._to_map(pts)], True, th["line"], 1, cv2.LINE_AA)
        self._map_base = img
        self._map_key = (size, theme)

    def _to_map(self, pts) -> np.ndarray:
        r = self.renderer
        pts = np.atleast_2d(np.asarray(pts, float))
        col = (pts[:, 0] - r.ox) / r.res * self._map_scale
        row = (r.map_h - (pts[:, 1] - r.oy) / r.res) * self._map_scale
        return np.stack([col, row], 1).round().astype(np.int32)

    def map_to_world(self, col: float, row: float, size: int = 400) -> tuple[float, float]:
        """World point under a pixel of minimap(size)."""
        if self._map_base is None or self._map_key[0] != size:
            self._build_map_base(size)
        r = self.renderer
        return r.ox + col / self._map_scale * r.res, r.oy + (r.map_h - row / self._map_scale) * r.res

    def place_near(self, x: float, y: float, agent: int = 0) -> None:
        """Put the car on the lane nearest to (x, y), facing along the track."""
        s, ey, _ = self.track.cartesian_to_frenet(float(x), float(y), 0.0, use_s_guess=False)
        room = self.room_at(float(s))
        self.place(agent, s=float(s), offset=float(np.clip(ey, -room, room)), heading=0.0)

    def minimap(self, size: int = 400, agent: int = 0, target_uv=None, marks=None, theme: str = "classic",
                info: bool = True) -> np.ndarray:
        """Top-down view (BGR): cars, their recent paths, the camera's view and the steering target.

        marks: optional list of (x, y, (b, g, r)) floor points to draw, e.g. where images were collected.
        theme: "classic" or "app" (the simulator app's colours); info=False hides the text overlay.
        """
        if self._map_base is None or self._map_key != (size, theme):
            self._build_map_base(size, theme)
        th = self.THEMES[theme]
        img = self._map_base.copy()
        for mx, my, color in marks or ():
            cv2.circle(img, tuple(int(v) for v in self._to_map([(mx, my)])[0]), 2, color, -1, cv2.LINE_AA)
        if self.obstacles_on:
            m_px = self.renderer.res / self._map_scale
            hit = set(self._obs_hit)
            for ob in list(self.obstacles):
                p = tuple(int(v) for v in self._to_map([(ob.x, ob.y)])[0])
                rad = max(3, int(round(ob.width / 2 / m_px)))
                cv2.circle(img, p, rad + 1, (48, 59, 255) if ob.group in hit else (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, p, rad, LABEL_COLORS_BGR[ob.kind], -1, cv2.LINE_AA)
        with self._lock:
            poses = self.poses.copy()
            trails = [list(t) for t in self.trails]
        for i, trail in enumerate(trails):
            if len(trail) > 1:
                cv2.polylines(img, [self._to_map(trail)], False, th["cars"][i % 4], 1, cv2.LINE_AA)
        L, W, cx = self.params.length, self.params.width, self.params.collision_body_center_x
        cam = self.renderer.cfg
        m_per_px = self.renderer.res / self._map_scale
        grow = max(1.0, 12 * m_per_px / L)  # draw cars at least ~12 px long
        L, W = L * grow, W * grow
        wedge = max(1.2, 40 * m_per_px)
        for i, (x, y, yaw) in enumerate(poses):
            c, s = math.cos(yaw), math.sin(yaw)
            corners = [(cx + a * L / 2, b * W / 2) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            world = [(x + lx * c - ly * s, y + lx * s + ly * c) for lx, ly in corners]
            if i == agent:
                half = math.radians(cam.hfov_deg) / 2
                origin = (x + cam.mount_x * c, y + cam.mount_x * s)
                fov = [origin] + [(origin[0] + wedge * math.cos(yaw + a), origin[1] + wedge * math.sin(yaw + a))
                                  for a in np.linspace(half, -half, 9)]
                overlay = img.copy()
                cv2.fillPoly(overlay, [self._to_map(fov)], th["fov"])
                img = cv2.addWeighted(overlay, 0.18 if theme == "app" else 0.25, img, 0.82 if theme == "app" else 0.75, 0)
            if th["outline"] is not None:
                cv2.polylines(img, [self._to_map(world)], True, th["outline"], 3, cv2.LINE_AA)
            cv2.fillPoly(img, [self._to_map(world)], th["cars"][i % 4], cv2.LINE_AA)
            nose = self._to_map([(x + (cx + L / 2) * c, y + (cx + L / 2) * s)])[0]
            cv2.circle(img, tuple(int(v) for v in nose), 2, (255, 255, 255), -1)
        if target_uv is not None:
            p = self.renderer.pixel_to_world(poses[agent], *target_uv)
            if p is not None:
                x, y, yaw = poses[agent]
                cam_xy = (x + cam.mount_x * math.cos(yaw), y + cam.mount_x * math.sin(yaw))
                a, b = self._to_map([cam_xy, p])
                color = th["fov"] if theme == "app" else (0, 200, 0)
                cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, 1, cv2.LINE_AA)
                cv2.circle(img, tuple(int(v) for v in b), 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, tuple(int(v) for v in b), 4, color, -1, cv2.LINE_AA)
        if not info:
            return img
        info = self.summary(agent)
        lines = [f"lap {info['laps']}   last {info['last_lap'] or 0:.1f}s   best {info['best_lap'] or 0:.1f}s",
                 f"speed {info['speed']:.2f} m/s   collisions {info['collisions']}   ESC {info['esc']}"]
        for k, text in enumerate(lines):
            cv2.putText(img, text, (6, 16 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        return img
