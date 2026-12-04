"""Drop-in stand-ins for the JetRacer classes students use on the real car.

    real car                                         simulator
    from jetracer.nvidia_racecar import NvidiaRacecar   from jetracer_sim import SimRacecar as NvidiaRacecar
    from jetcam.csi_camera import CSICamera             from jetracer_sim import SimCamera as CSICamera
    from jetcam.utils import bgr8_to_jpeg                from jetracer_sim import bgr8_to_jpeg

Same attributes and behaviour: steering/throttle traitlets clipped to [-1, 1], gains and offset,
steering_motor/throttle_motor channel objects, camera.read()/value/running.
"""
from __future__ import annotations

import threading
import time
import types

import cv2
import traitlets

from .world import SimWorld


def bgr8_to_jpeg(value, quality=75):
    return bytes(cv2.imencode(".jpg", value, [cv2.IMWRITE_JPEG_QUALITY, quality])[1])


class Racecar(traitlets.HasTraits):
    steering = traitlets.Float()
    throttle = traitlets.Float()

    @traitlets.validate("steering")
    def _clip_steering(self, proposal):
        return max(-1.0, min(1.0, proposal["value"]))

    @traitlets.validate("throttle")
    def _clip_throttle(self, proposal):
        return max(-1.0, min(1.0, proposal["value"]))


class _SimServo:
    """One PCA9685 channel driving a continuous servo / ESC (adafruit ContinuousServo look-alike)."""

    def __init__(self, world: SimWorld, agent: int, channel: int):
        self._world, self._agent, self._channel = world, agent, channel
        self._throttle = 0.0

    @property
    def throttle(self) -> float:
        return self._throttle

    @throttle.setter
    def throttle(self, value: float) -> None:
        if not -1.0 <= value <= 1.0:
            raise ValueError("Throttle must be between -1.0 and 1.0")
        self._world.write_channel(self._agent, self._channel, value)  # may raise OSError like a flaky I2C bus
        self._throttle = value


class _SimServoKit:
    def __init__(self, world: SimWorld, agent: int, channels: int = 16):
        self.continuous_servo = [_SimServo(world, agent, ch) for ch in range(channels)]


class SimRacecar(Racecar):
    """NvidiaRacecar look-alike. Steering servo on channel 0, ESC on channel 1, like the real wiring."""

    i2c_address = traitlets.Integer(default_value=0x40)
    steering_gain = traitlets.Float(default_value=-0.65)
    steering_offset = traitlets.Float(default_value=0)
    steering_channel = traitlets.Integer(default_value=0)
    throttle_gain = traitlets.Float(default_value=0.8)
    throttle_channel = traitlets.Integer(default_value=1)

    def __init__(self, world: SimWorld | None = None, agent: int = 0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.world = world or SimWorld.shared()
        self.agent = agent
        self.kit = _SimServoKit(self.world, agent)
        self.steering_motor = self.kit.continuous_servo[self.steering_channel]
        self.throttle_motor = self.kit.continuous_servo[self.throttle_channel]
        # traitlets only fires on change, so send center/neutral explicitly at startup (as on the car)
        self.steering_motor.throttle = self.steering_offset
        self.throttle_motor.throttle = 0.0

    @traitlets.observe("steering")
    def _on_steering(self, change):
        self.steering_motor.throttle = change["new"] * self.steering_gain + self.steering_offset

    @traitlets.observe("throttle")
    def _on_throttle(self, change):
        self.throttle_motor.throttle = change["new"] * self.throttle_gain


class SimCamera(traitlets.HasTraits):
    """CSICamera look-alike: read() returns a BGR uint8 frame at `capture_fps`; running=True updates `value`."""

    value = traitlets.Any()
    width = traitlets.Integer(default_value=224)
    height = traitlets.Integer(default_value=224)
    format = traitlets.Unicode(default_value="bgr8")
    running = traitlets.Bool(default_value=False)
    capture_fps = traitlets.Integer(default_value=60)

    def __init__(self, world: SimWorld | None = None, agent: int = 0, width: int = 224, height: int = 224,
                 capture_fps: int = 60, **_ignored):  # capture_width/height/device are accepted and ignored
        super().__init__(width=width, height=height, capture_fps=capture_fps)
        self.world = world or SimWorld.shared()
        self.agent = agent
        self._running = False
        self._thread = None
        self._next = time.perf_counter()
        self.cap = types.SimpleNamespace(release=lambda: None, isOpened=lambda: True)
        self.value = self._grab()

    def _grab(self):
        img = self.world.render(self.agent)
        if img.shape[1] != self.width or img.shape[0] != self.height:
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return img

    def _read(self):
        # pace frames like a real sensor, and stall like one when a camera fault is simulated
        period = 1.0 / max(1, self.capture_fps)
        self._next = max(self._next + period, time.perf_counter())
        delay = self._next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self.world.wait_camera_fault()
        return self._grab()

    def read(self):
        if self._running:
            raise RuntimeError("Cannot read directly while camera is running")
        value = self._read()
        self.value = value
        return value

    def _capture_frames(self):
        while self._running:
            self.value = self._read()

    @traitlets.observe("running")
    def _on_running(self, change):
        if change["new"] and not change["old"]:
            self._running = True
            self._thread = threading.Thread(target=self._capture_frames, daemon=True)
            self._thread.start()
        if change["old"] and not change["new"]:
            self._running = False
            if self._thread is not None:
                self._thread.join(timeout=1.0)
