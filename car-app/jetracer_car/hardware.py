"""The real car: its camera and its servo driver, with the safety stops.

Camera: one capture thread keeps the newest 640 x 360 (16:9) frame. Two views are made from it:
    main  224 x 224  what the road-following model sees (squeezed, like jetcam does)
    det   448 x 252  what the obstacle detector sees
Car: the JetRacer's NvidiaRacecar (PCA9685: channel 0 steering, channel 1 ESC). Manual driving goes through
Car.drive(), and a watchdog stops the car when those commands stop coming (Wi-Fi drop, closed browser tab).
"""
from __future__ import annotations

import os
import pathlib
import socket
import subprocess
import threading
import time

import cv2
import numpy as np

CAPTURE_W, CAPTURE_H = 640, 360
MAIN = 224
DET_W, DET_H = 448, 252


def car_name() -> str:
    return socket.gethostname().split(".")[0]


def main_view(frame: np.ndarray) -> np.ndarray:
    """224 x 224, exactly like jetcam's resize of the camera frame (the notebooks' data format)."""
    return cv2.resize(frame, (MAIN, MAIN))


def det_view(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (DET_W, DET_H), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------------------------- camera
def camera_kind(device: int = 0) -> str:
    """'usb' for a USB webcam at /dev/videoN, otherwise 'csi' (the ribbon-cable IMX219)."""
    try:
        drv = pathlib.Path(f"/sys/class/video4linux/video{device}/device/driver").resolve().name
        if drv == "uvcvideo":
            return "usb"
    except OSError:
        pass
    return "csi"


def camera_label(kind: str, device: int = 0) -> str:
    if kind == "usb":
        try:
            name = pathlib.Path(f"/sys/class/video4linux/video{device}/name").read_text().strip()
            return f"USB camera ({name})"
        except OSError:
            return "USB camera"
    return "CSI camera" if kind == "csi" else "simulated camera"


def gst_pipeline(kind: str, device: int = 0) -> str:
    # appsink drop=true max-buffers=1: always the newest frame, never a queue of old ones (low latency)
    sink = "video/x-raw, format=BGR ! appsink drop=true max-buffers=1 sync=false"
    if kind == "usb" and os.environ.get("JETRACER_USB_FORMAT", "").lower() == "mjpeg":
        # compressed frames over USB, decoded by the Jetson's hardware decoder (being measured against raw YUYV)
        return (f"v4l2src device=/dev/video{device} io-mode=2 ! image/jpeg, width={CAPTURE_W}, height={CAPTURE_H}, "
                f"framerate=30/1 ! nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! {sink}")
    if kind == "usb":
        return (f"v4l2src device=/dev/video{device} ! video/x-raw, width={CAPTURE_W}, height={CAPTURE_H}, "
                f"framerate=30/1 ! videoconvert ! {sink}")
    return (f"nvarguscamerasrc sensor-id={device} ! video/x-raw(memory:NVMM), width=1280, height=720, format=NV12, "
            f"framerate=60/1 ! nvvidconv ! video/x-raw, width={CAPTURE_W}, height={CAPTURE_H}, format=BGRx ! "
            f"videoconvert ! {sink}")


def lock_frame_rate(device: int = 0) -> None:
    """Logitech webcams lower their frame rate in dim light (to expose longer): 15 fps in the darker parts of a track,
    so the car sees every picture 33 ms later and corrects half as often. Keep 30 fps (the picture gets a bit darker)."""
    try:
        subprocess.run(["v4l2-ctl", "-d", f"/dev/video{device}", "-c", "exposure_dynamic_framerate=0"],
                       capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        pass  # no v4l2-ctl, or a camera without that setting


class Camera:
    """Captures in a background thread; reopens the camera if it stops (e.g. a loose USB cable)."""

    def __init__(self, kind: str | None = None, device: int = 0, source=None, label: str | None = None):
        self.kind = kind or ("sim" if source else camera_kind(device))
        self.device = device
        self.label = label or camera_label(self.kind, device)
        self._source = source            # callable -> BGR frame (the simulator stand-in), else GStreamer
        self.frame = None
        self.count = 0
        self.time = 0.0
        self.fps = 0.0
        self.error = ""
        self._cond = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera")
        self._thread.start()

    def _publish(self, frame):
        now = time.time()
        with self._cond:
            if self.time:
                dt = now - self.time
                if dt > 0:
                    self.fps = 1 / dt if not self.fps else 0.95 * self.fps + 0.05 / dt
            self.frame, self.time = frame, now
            self.count += 1
            self._cond.notify_all()

    def _loop(self):
        while self._running:
            if self._source is not None:
                try:
                    self._publish(self._source())
                    self.error = ""
                except Exception as ex:
                    self.error = f"camera error: {ex}"
                    time.sleep(0.5)
                continue
            cap = cv2.VideoCapture(gst_pipeline(self.kind, self.device), cv2.CAP_GSTREAMER)
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if not ok:
                cap.release()
                self.error = ("camera not found: is the USB camera plugged in?" if self.kind == "usb"
                              else "camera not found: check the camera ribbon cable")
                time.sleep(2.0)
                continue
            self.error = ""
            if self.kind == "usb":
                lock_frame_rate(self.device)
            fails = black = n = 0
            while self._running:
                ok, frame = cap.read()
                if ok:
                    fails = 0
                    n += 1
                    if n % 10 == 0:  # a webcam sometimes sends only black frames after it opens: reopen it
                        black = black + 1 if frame.max() == 0 else 0
                        if black > 9:
                            self.error = "the camera sends black pictures: reconnecting…"
                            break
                    if frame.shape[1] != CAPTURE_W or frame.shape[0] != CAPTURE_H:
                        frame = cv2.resize(frame, (CAPTURE_W, CAPTURE_H))
                    self._publish(frame)
                else:
                    fails += 1
                    if fails > 10:
                        self.error = "the camera stopped: reconnecting…"
                        break
                    time.sleep(0.05)
            cap.release()

    def latest(self):
        """(frame, count, time) of the newest frame, frame None if there is none yet."""
        with self._cond:
            return self.frame, self.count, self.time

    def wait(self, after: int, timeout: float = 1.0):
        """The newest frame once there is one newer than `after` (a count): (frame, count, time), or None."""
        with self._cond:
            if not self._cond.wait_for(lambda: self.count > after or not self._running, timeout):
                return None
            return self.frame, self.count, self.time

    @property
    def ok(self) -> bool:
        return self.frame is not None and time.time() - self.time < 2.0

    def close(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()


class DriveCamera:
    """The camera as the self-driving loop wants it: read() blocks for the next frame.
    dual=False: the 224 x 224 view; dual=True: (224 x 224 view, {"det": 448 x 252 view, "frame": full frame})."""

    def __init__(self, camera: Camera, dual: bool = False):
        self.camera, self.dual = camera, dual
        self._seen = camera.count

    def read(self):
        got = None
        while got is None:
            got = self.camera.wait(self._seen, timeout=1.0)
            if got is None and not self.camera._running:
                raise RuntimeError("camera closed")
        frame, self._seen, _ = got
        main = main_view(frame)
        if not self.dual:
            return main
        return main, {"det": det_view(frame), "frame": frame}


# ---------------------------------------------------------------------------------------------- car
SLACK_STEP = 0.05  # steering change that counts as a new direction for the slack compensation


class Car:
    """The servo driver. Manual driving must be refreshed (the browser re-sends held keys every 150 ms);
    after `timeout` seconds without a command the watchdog brings the throttle back to neutral."""

    def __init__(self, racecar=None, timeout: float = 0.4):
        self.error = ""
        self.racecar = racecar
        if racecar is None:
            try:
                from jetracer.nvidia_racecar import NvidiaRacecar
                self.racecar = NvidiaRacecar()
            except Exception as ex:  # no PCA9685 on the I2C bus: the app still runs (collect, train)
                self.error = f"servo driver not found ({ex.__class__.__name__}): check the wires to the servo board"
        self.timeout = timeout
        self.throttle = 0.0
        self.steering = 0.0
        self._ref, self._leftward = 0.0, False  # steering slack compensation (_servo_steering)
        self._last = 0.0
        self._lock = threading.Lock()
        self._running = True
        threading.Thread(target=self._watchdog, daemon=True, name="car-watchdog").start()

    @property
    def ok(self) -> bool:
        return self.racecar is not None

    def _write(self, motor, value: float) -> bool:
        for _ in range(5):  # a short I2C glitch: try again
            try:
                motor.throttle = max(-1.0, min(1.0, value))
                return True
            except OSError:
                time.sleep(0.01)
        return False

    def _servo_steering(self, s: float) -> float:
        """Steering (-1 left .. +1 right) -> servo value. steering_backlash (per car, next to steering_offset in
        ~/jetracer/jetracer/nvidia_racecar.py; 0 = off): slack in the steering on the way back from the right. While
        the steering moves leftwards the servo goes that much further left, so the wheels end where they are told
        (rc6: from full right, 0 left the wheels right; 0.2 extra brought them straight). Moves smaller than
        SLACK_STEP don't change the direction, so model jitter doesn't make the servo chatter."""
        rc = self.racecar
        b = float(getattr(rc, "steering_backlash", 0.0) or 0.0)
        if b:
            if s < self._ref - SLACK_STEP:
                self._leftward, self._ref = True, s
            elif s > self._ref + SLACK_STEP:
                self._leftward, self._ref = False, s
            else:
                self._ref = min(self._ref, s) if self._leftward else max(self._ref, s)
            if self._leftward:
                s = max(-1.0, s - b)  # never past full left: the servo ignores pulses beyond its range
        return s * rc.steering_gain + rc.steering_offset

    def set(self, throttle: float, steering: float):
        if self.racecar is None:
            return
        rc = self.racecar
        with self._lock:
            self.throttle, self.steering = float(throttle), float(steering)
            self._write(rc.steering_motor, self._servo_steering(self.steering))
            self._write(rc.throttle_motor, self.throttle * rc.throttle_gain)

    def drive(self, throttle: float, steering: float):
        """A manual command (from the keys): refreshes the watchdog."""
        self._last = time.time()
        self.set(throttle, steering)

    def stop(self):
        self.set(0.0, 0.0)

    def _watchdog(self):
        while self._running:
            if self.throttle != 0.0 and self._last and time.time() - self._last > self.timeout:
                self.set(0.0, self.steering)
            time.sleep(0.05)

    def close(self):
        self._running = False
        for _ in range(3):
            try:
                self.stop()
                break
            except Exception:
                time.sleep(0.05)
