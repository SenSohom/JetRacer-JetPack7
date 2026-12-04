"""Simple autopilot (pure pursuit on the centerline) for opponent cars and for testing."""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from .vehicle import ESC_CHANNEL, SERVO_FULL_LOCK, STEERING_CHANNEL, WHEELBASE
from .world import SimWorld


def pure_pursuit_servo(world: SimWorld, agent: int, lookahead: float = 0.8, offset: float = 0.0) -> float:
    """Steering servo value (positive = left) that steers toward the lane `lookahead` metres ahead."""
    x, y, yaw = world.poses[agent]
    s = float(world.frenet[agent][0])
    tx, ty, _ = world.frenet_to_pose(s + lookahead, offset, 0.0)
    alpha = math.atan2(ty - y, tx - x) - yaw
    angle = math.atan2(2 * WHEELBASE * math.sin(alpha), max(0.3, math.hypot(tx - x, ty - y)))
    return float(np.clip(angle / world.params.s_max, -1, 1)) * SERVO_FULL_LOCK


class CenterlineBot:
    """Drives one car around the track in the background (writes its servo/ESC channels directly)."""

    def __init__(self, world: SimWorld | None = None, agent: int = 1, esc_value: float = 0.25,
                 lookahead: float = 0.8, offset: float = 0.0, rate_hz: float = 50.0):
        self.world = world or SimWorld.shared()
        self.agent, self.esc_value, self.lookahead, self.offset = agent, esc_value, lookahead, offset
        self.period = 1.0 / rate_hz
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        w = self.world
        while self._running:
            w.write_channel(self.agent, STEERING_CHANNEL, pure_pursuit_servo(w, self.agent, self.lookahead, self.offset))
            w.write_channel(self.agent, ESC_CHANNEL, self.esc_value)
            time.sleep(self.period)

    def stop(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.world.write_channel(self.agent, ESC_CHANNEL, 0.0)
