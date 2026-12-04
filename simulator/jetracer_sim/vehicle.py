"""The simulated JetRacer: Tamiya TT-02 chassis, steering servo on PCA9685 channel 0, ESC on channel 1."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ._gym import VehicleParameters
from f1tenth_gym.envs.dynamic_models import F1TENTH_VEHICLE_PARAMETERS

WHEELBASE = 0.257  # Tamiya TT-02

# Single-track model parameters for a TT-02 carrying an Orin Nano, camera and batteries.
TT02_PARAMETERS: VehicleParameters = replace(
    F1TENTH_VEHICLE_PARAMETERS,
    mu=0.9,  # indoor floor
    lf=0.135,
    lr=WHEELBASE - 0.135,
    h=0.07,
    m=2.3,
    I=0.035,
    s_min=-0.42,  # about 24 degrees of steering lock
    s_max=0.42,
    sv_min=-3.0,
    sv_max=3.0,
    a_max=4.0,
    v_min=-2.0,
    v_max=6.0,
    width=0.19,
    length=0.40,
    collision_body_center_x=WHEELBASE / 2 + 0.01,
)

STEERING_CHANNEL = 0
ESC_CHANNEL = 1
SERVO_FULL_LOCK = 0.65  # servo value that reaches full lock (JetRacer's default |steering_gain|)


@dataclass
class EscModel:
    """Tamiya TBLE-02S-style speed controller.

    The value written to its PCA9685 channel (-1..1) becomes a target speed. Like the real ESC:
    a dead band around neutral, a minimum value before the motor can move the car from rest,
    reverse at half power, and reverse only engages after brake -> neutral -> reverse.
    """

    full_speed: float = 3.5  # m/s at value 1.0
    deadband: float = 0.06
    start_threshold: float = 0.12  # below this the motor just hums and the car doesn't move off
    reverse_ratio: float = 0.5
    command: float = 0.0
    status: str = "neutral"
    _reverse_armed: bool = True
    _braked: bool = False

    def reset(self) -> None:
        self.command, self.status = 0.0, "neutral"
        self._reverse_armed, self._braked = True, False

    def target_speed(self, current_speed: float) -> float:
        v = self.command
        span = 1.0 - self.deadband
        if abs(v) <= self.deadband:
            if self._braked:
                self._reverse_armed = True
            self.status = "neutral"
            return 0.0
        if v > 0:
            self._reverse_armed = self._braked = False
            if abs(current_speed) < 0.05 and v < self.start_threshold:
                self.status = "stalled (throttle too low)"
                return 0.0
            self.status = "forward"
            return self.full_speed * (v - self.deadband) / span
        if not self._reverse_armed:
            self._braked = True
            self.status = "brake"
            return 0.0
        self.status = "reverse"
        return -self.full_speed * self.reverse_ratio * (-v - self.deadband) / span


class CarHardware:
    """What the PCA9685 channels drive on one car: a steering servo and an ESC."""

    def __init__(self, params: VehicleParameters = TT02_PARAMETERS):
        self.params = params
        self.servo = 0.0
        self.esc = EscModel()

    def reset(self) -> None:
        self.servo = 0.0
        self.esc.reset()

    def set_channel(self, channel: int, value: float) -> None:
        if channel == STEERING_CHANNEL:
            self.servo = float(value)
        elif channel == ESC_CHANNEL:
            self.esc.command = float(value)

    def steering_angle(self) -> float:
        """Positive servo value turns the wheels left (radians, ROS convention: left is positive)."""
        return float(np.clip(self.servo / SERVO_FULL_LOCK, -1.0, 1.0)) * self.params.s_max

    def action(self, current_speed: float) -> tuple[float, float]:
        """Gym action [steering angle, target speed] for this simulation step."""
        return self.steering_angle(), self.esc.target_speed(current_speed)


def turning_radius(steering_angle: float) -> float:
    return math.inf if abs(steering_angle) < 1e-6 else WHEELBASE / math.tan(abs(steering_angle))
