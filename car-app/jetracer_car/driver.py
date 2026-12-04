"""Self-driving loop with recovery: the same logic as the car's road_following drive cell, as a class.
(Copied from the simulator, jetracer_sim/driver.py: the simulator's car and camera mimic the real ones.)

Steering follows the model's x prediction (smoothed, with a dead zone and a limit). Problems trigger
recovery instead of stopping: a stalled camera -> wait at neutral and resume; stuck on a wall ->
brake, neutral, reverse while steering the nose back toward the path, then carry on.
"""
from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .dataset import predict


@dataclass
class DriveSettings:
    steering_gain: float = 1.0
    steering_bias: float = 0.0
    smoothing: float = 0.5
    deadzone: float = 0.05
    max_steer: float = 1.0
    throttle: float = 0.25
    corner_slowdown: float = 0.0   # 0..1: throttle x (1 - corner_slowdown x |steering|)
    min_speed: float = 0.12        # slowest steady speed: below it the motor stalls, so slower means short pushes
    pulse_period: float = 0.4      # creeping (slower than min_speed): one push at min_speed per period...
    pulse_min_on: float = 0.1      # ...lasting at least this long (the period stretches for very slow creeping)
    reverse_speed: float = 0.11    # back-up speed (sent as a negative throttle)
    stuck_seconds: float = 2.0     # stuck: the median image change over this long is below stuck_motion
    stuck_motion: float = 3.0      # image change over half a second. Real camera (rc5 track): still 0.3-0.5,
                                   # pressed into a soft wall 1-5 (it flexes), driving ~19. Halved while creeping.
    motion_window: float = 0.5
    reverse_seconds: float = 0.6   # how long it backs up
    max_recoveries: int = 6
    progress_seconds: float = 3.0
    frozen_seconds: float = 0.4
    camera_dead_seconds: float = 5.0
    i2c_retries: int = 40
    run_seconds: float = 600.0


class AutoDriver:
    def __init__(self, car, camera, model, settings: DriveSettings | None = None):
        self.car, self.camera, self.model = car, camera, model
        self.settings = settings or DriveSettings()
        self.running = False
        self.reason = ""
        self.state = dict(x=0.0, y=0.0, steer=0.0, throttle=0.0, motion=0.0, mode="stopped", recoveries=0,
                          infer_ms=0.0, fps=0.0)
        self.last_image = None
        self._i2c_errors = 0
        self._thread = None
        self._latest = {"image": None, "extra": None, "count": 0, "time": time.time()}
        self._grabbing = False
        self.recorder = None  # a Recorder (jetracer-car --record): every frame and decision, for staff

    # --- hardware writes (directly to the channels; tolerate I2C glitches like the car code)
    def _write(self, motor, value):
        try:
            motor.throttle = max(-1.0, min(1.0, value))
            self._i2c_errors = 0
        except OSError:
            self._i2c_errors += 1

    def _steer(self, s):
        self._write(self.car.steering_motor, s * self.car.steering_gain + self.car.steering_offset)

    def _throttle(self, t):
        self.state["throttle"] = t
        self._write(self.car.throttle_motor, t * self.car.throttle_gain)

    def _grab(self):
        while self._grabbing:
            try:
                frame = self.camera.read()
            except Exception:
                time.sleep(0.05)
                continue
            image, extra = frame if isinstance(frame, tuple) else (frame, None)  # (main image, more views)
            self._latest.update(image=image, extra=extra, time=time.time(), count=self._latest["count"] + 1)

    def start(self):
        if self.running:
            return
        self.running = True
        self.reason = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self, reason="stopped"):
        self.reason = self.reason or reason
        self.running = False
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def _back_up(self, direction):
        cfg = self.settings
        self.state["mode"] = "recovering: backing up"
        if self.recorder:
            self.recorder.event("back-up", steer=-direction * cfg.max_steer, throttle=-abs(cfg.reverse_speed))
        self._steer(-direction * cfg.max_steer)  # reversing swings the nose the other way
        rev = -abs(cfg.reverse_speed)  # the ESC reverses only after brake -> neutral -> reverse
        for t, secs in ((rev, 0.15), (0.0, 0.15), (rev, cfg.reverse_seconds), (0.0, 0.3)):
            self._throttle(t)
            time.sleep(secs)
        self._steer(0.0)

    def _creep(self, wanted, now):
        """(throttle to send, creeping?). A real motor stalls below min_speed: to go slower than that (a hairpin
        with "Slow down in corners"), push at min_speed part of the time and coast in between."""
        cfg = self.settings
        floor = min(cfg.throttle, cfg.min_speed)
        if wanted >= floor - 1e-6 or floor <= 0:
            return wanted, False
        duty = max(0.0, wanted) / floor
        if duty <= 0:
            return 0.0, True
        period = max(cfg.pulse_period, cfg.pulse_min_on / duty)
        return (floor if (now % period) < duty * period else 0.0), True

    def _lane_steer(self, image, steer):
        """The road-following model's point (x, y) and the smoothed steering toward it."""
        cfg = self.settings
        t_infer = time.perf_counter()
        x, y = predict(self.model, image)
        ms = 1000 * (time.perf_counter() - t_infer)
        self.state["infer_ms"] = ms if not self.state["infer_ms"] else 0.9 * self.state["infer_ms"] + 0.1 * ms
        target = 0.0 if abs(x) < cfg.deadzone else x * cfg.steering_gain
        target = max(-cfg.max_steer, min(cfg.max_steer, target + cfg.steering_bias))
        return x, y, cfg.smoothing * steer + (1 - cfg.smoothing) * target

    def _control(self, image, extra, steer, now):
        """One frame: (steering, throttle, model x, model y). Subclasses add more (e.g. obstacle avoidance)."""
        cfg = self.settings
        x, y, steer = self._lane_steer(image, steer)
        return steer, cfg.throttle * (1 - cfg.corner_slowdown * min(1.0, abs(steer))), x, y

    def _run(self):
        cfg = self.settings
        self._grabbing = True
        grab = threading.Thread(target=self._grab, daemon=True)
        grab.start()
        steer, motion, seen = 0.0, 10.0, 0
        history = collections.deque()
        motions = collections.deque()  # (time, motion) over the last stuck_seconds
        t0 = time.time()
        free_since = None
        recoveries = 0
        waiting = False
        try:
            self._steer(0.0)
            self._throttle(cfg.throttle)
            throttle_sent = cfg.throttle
            self.state["mode"] = "driving"
            while self.running:
                now = time.time()
                if now - t0 > cfg.run_seconds:
                    self.reason = f"time limit {cfg.run_seconds:.0f} s"
                    break
                if self._i2c_errors > cfg.i2c_retries:
                    self.reason = "servo driver not responding (I2C)"
                    break
                if self._latest["count"] == seen:  # camera health
                    age = now - self._latest["time"]
                    if age > cfg.camera_dead_seconds:
                        self.reason = "camera stopped delivering frames"
                        break
                    if age > cfg.frozen_seconds and not waiting:
                        waiting = True
                        self.state["mode"] = "camera stalled: waiting"
                        if self.recorder:
                            self.recorder.event("camera stalled")
                        self._throttle(0.0)
                    time.sleep(0.003)
                    continue
                if waiting:
                    waiting, free_since = False, None
                    motions.clear()  # the car stood still while waiting: not stuck
                    self.state["mode"] = "driving"
                    self._throttle(cfg.throttle)
                    throttle_sent = cfg.throttle
                latest = self._latest.copy()  # image and extra views of the same frame
                seen = latest["count"]
                image = latest["image"]

                loop_dt = now - getattr(self, "_last_loop", now)
                self._last_loop = now
                if loop_dt > 0:
                    self.state["fps"] = 1 / loop_dt if not self.state["fps"] else 0.9 * self.state["fps"] + 0.1 / loop_dt
                steer, wanted, x, y = self._control(image, latest.get("extra"), steer, now)
                wanted, creeping = self._creep(wanted, now)
                self.state["creeping"] = creeping
                self._steer(steer)
                if abs(throttle_sent - wanted) > 0.004:  # slider moved, or slowing for a corner
                    self._throttle(wanted)
                    throttle_sent = wanted

                # moving? compare with the view half a second ago: sensor noise doesn't add up, motion does
                small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (56, 56),
                                   interpolation=cv2.INTER_AREA).astype(np.float32)
                history.append((now, small))
                while len(history) > 2 and history[1][0] <= now - cfg.motion_window:
                    history.popleft()
                if now - history[0][0] >= cfg.motion_window:
                    motion = float(np.abs(small - history[0][1]).mean())
                    motions.append((now, motion))
                while motions and motions[0][0] < now - cfg.stuck_seconds:
                    motions.popleft()
                # stuck = the picture has barely changed for stuck_seconds. The median, so a soft wall that flexes
                # or someone walking past doesn't reset it; a creeping car moves less, so the bar is lower then.
                limit = cfg.stuck_motion * (0.5 if creeping else 1.0)
                full = len(motions) > 2 and motions[-1][0] - motions[0][0] >= 0.9 * cfg.stuck_seconds
                still = float(np.median([m for _, m in motions])) if full else 10.0
                stuck = full and still < limit and now - t0 > 2.0
                if full and still >= limit:  # driving freely: after progress_seconds the back-up count starts over
                    free_since = free_since or now
                    if now - free_since > cfg.progress_seconds:
                        recoveries = 0
                elif full:
                    free_since = None
                self.state.update(x=x, y=y, steer=steer, motion=motion, recoveries=recoveries)
                self.last_image = image
                if self.recorder:
                    self.recorder.frame(image, x=float(x), y=float(y), steer=float(steer), throttle=float(throttle_sent),
                                        motion=motion, mode=self.state["mode"], phase=self.state.get("phase", ""),
                                        recoveries=recoveries, creep=int(creeping))

                if stuck:
                    recoveries += 1
                    self.state["recoveries"] = recoveries
                    if recoveries > cfg.max_recoveries:
                        self.reason = f"still stuck after {cfg.max_recoveries} back-ups"
                        break
                    direction = np.sign(x) if abs(x) > 0.1 else (np.sign(steer) or 1.0)
                    self._back_up(direction)
                    steer, motion, free_since = 0.0, 10.0, None
                    history.clear()
                    motions.clear()
                    self._throttle(cfg.throttle)
                    throttle_sent = cfg.throttle
                    self.state["mode"] = "driving"
        except Exception as ex:
            self.reason = f"error: {ex}"
        finally:
            self._grabbing = False
            for _ in range(20):
                try:
                    self.car.throttle_motor.throttle = 0.0
                    self.car.steering_motor.throttle = self.car.steering_offset
                    break
                except OSError:
                    time.sleep(0.05)
            self.running = False
            self.reason = self.reason or "stopped"
            self.state["mode"] = "stopped"
            if self.recorder:
                self.recorder.event(f"stopped: {self.reason}")
                self.recorder.close()
