"""Gymnasium API: the RoboRacer (F1TENTH) environment with a camera in place of the lidar.

    env = make_env("rectangle")
    obs, info = env.reset()
    obs, reward, done, truncated, info = env.step(np.array([[steering_angle, speed]]))
    image = obs["agent_0"]["image"]   # 224 x 224 x 3, uint8, BGR

Everything else is the F1TENTH gym unchanged: dynamics, collisions, laps, Frenet pose, multi-agent.
"""
from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np

from . import tracks
from ._gym import F110Env
from .camera import CameraConfig, CameraRenderer, TrackStyle
from .world import build_config


class CameraObservationWrapper(gym.Wrapper):
    """Adds each agent's camera image ('image') to the observation; drops 'scan' unless keep_scan=True."""

    def __init__(self, env: F110Env, camera: CameraConfig | None = None, style: TrackStyle | None = None,
                 device: str | None = None, keep_scan: bool = False, randomize_on_reset: bool = True, seed: int = 0):
        super().__init__(env)
        p = env.unwrapped.vehicle_params
        self.renderer = CameraRenderer(env.unwrapped.track, camera, style, device, seed, car_length=p.length,
                                       car_width=p.width, car_center_x=p.collision_body_center_x)
        self.keep_scan = keep_scan
        self.randomize_on_reset = randomize_on_reset
        c = self.renderer.cfg
        image_space = gym.spaces.Box(0, 255, (c.height, c.width, 3), np.uint8)
        spaces = copy.deepcopy(env.observation_space.spaces)
        for aid, agent_space in spaces.items():
            fields = dict(agent_space.spaces)
            if not keep_scan:
                fields.pop("scan", None)
            fields["image"] = image_space
            spaces[aid] = gym.spaces.Dict(fields)
        self.observation_space = gym.spaces.Dict(spaces)

    def _add_images(self, obs):
        poses = np.asarray(self.env.unwrapped.sim.state.poses)
        for i, aid in enumerate(self.env.unwrapped.agent_ids):
            others = [poses[j] for j in range(len(poses)) if j != i]
            obs[aid]["image"] = self.renderer.render(poses[i], others)
            if not self.keep_scan:
                obs[aid].pop("scan", None)
        return obs

    def reset(self, **kwargs):
        if self.randomize_on_reset and self.renderer.cfg.randomize:
            self.renderer.randomize()
        obs, info = self.env.reset(**kwargs)
        return self._add_images(obs), info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        return self._add_images(obs), reward, done, truncated, info


def make_env(track: str = "rectangle", num_agents: int = 1, camera: CameraConfig | None = None,
             style: TrackStyle | None = None, device: str | None = None, keep_scan: bool = False,
             render_mode: str | None = None, seed: int = 0, **config_updates) -> gym.Env:
    """F1TENTH gym environment for JetRacers with a simulated CSI camera.

    render_mode="human" opens the gym's own top-down window. Extra keyword arguments update the
    EnvConfig (for example simulation_config=..., reset_config=...).
    """
    cfg = build_config(tracks.resolve(track), num_agents, seed=seed)
    if render_mode is not None:
        config_updates.setdefault("render_enabled", True)
    if config_updates:
        cfg = cfg.with_updates(**config_updates)
    env = F110Env(cfg, render_mode=render_mode)
    return CameraObservationWrapper(env, camera, style, device, keep_scan, seed=seed)
