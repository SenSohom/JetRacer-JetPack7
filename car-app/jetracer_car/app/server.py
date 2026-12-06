"""JetRacer car app: the simulator's app for the real car. A local web server (standard library only) behind
the same single-page UI; the camera, servo driver and GPU are the Jetson's.

    jetracer-car            # then open http://localhost:8765 (from a laptop: through an SSH tunnel)

Safety: manual driving stops when the browser stops re-sending the held keys (Car watchdog); self-driving
stops when the browser stops checking in (closed tab, Wi-Fi drop) and when the app exits (Ctrl+C, SSH
logout). The STOP button and Esc stop everything.
"""
from __future__ import annotations

import json
import mimetypes
import os
import pathlib
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch

from ..avoidance import (AvoidDataset, AvoidModel, AvoidSettings, AvoidTrainer, LearnedAvoider, ObstacleDriver,
                         draw_overlay, features, locate)
from ..dataset import NETWORKS, Dataset, Trainer, TrainSettings, detect_network, load_model, predict
from ..detection import ARCHS, DET_H, DET_W, DetDataset, Detector, DetTrainer, DetTrainSettings
from ..driver import AutoDriver, DriveSettings
from ..recorder import Recorder
from ..geometry import FRONT, MAX_STEER_ANGLE, WHEELBASE, CameraGeometry
from ..hardware import CAPTURE_H, CAPTURE_W, MAIN, Camera, Car, DriveCamera, det_view, main_view

STATIC = pathlib.Path(__file__).resolve().parent / "static"
DISPLAY_FPS = 25
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
                 ".jpg": "image/jpeg", ".ico": "image/x-icon", ".json": "application/json"}
GREEN, BLUE, ORANGE = (89, 199, 52), (255, 122, 10), (10, 159, 255)  # BGR: Apple-ish system colours
HEARTBEAT = 3.0          # seconds without the browser checking in before a self-driving car stops
OBS_SUBS = ("setup", "photos", "detector", "teach", "drive")


def _jpeg(img, quality=80):
    return bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1])


def _placeholder(text):
    img = np.full((CAPTURE_H, CAPTURE_W, 3), 40, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.6, 1)
    cv2.putText(img, text, ((CAPTURE_W - tw) // 2, (CAPTURE_H + th) // 2), font, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    return img


def _dot(img, uv, color, radius=7, line=True):
    H, W = img.shape[:2]
    c = (int(uv[0] * W), int(uv[1] * H))
    if line:
        cv2.line(img, (W // 2, H), c, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(img, (W // 2, H), c, color, 1, cv2.LINE_AA)
    cv2.circle(img, c, radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, c, radius, color, -1, cv2.LINE_AA)


class LapTimer:
    """The car can't tell where it is on the real track: a student presses L as it crosses the line.
    The first press starts the clock; every press after that ends a lap."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.start, self.laps = None, []

    def mark(self, now=None):
        now = now or time.time()
        if self.start is None:
            self.start = now
            return None
        lap = now - self.start
        self.start = now
        self.laps.append(lap)
        return lap

    def summary(self):
        return {"laps": len(self.laps), "last_lap": self.laps[-1] if self.laps else None,
                "best_lap": min(self.laps) if self.laps else None,
                "timing": None if self.start is None else time.time() - self.start}


class CarApp:
    def __init__(self, workspace, camera: Camera, car: Car, name: str):
        self.workspace = pathlib.Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.camera, self.car = camera, car
        self.model_path = self.workspace / "road_following_model.pth"
        self.settings_path = self.workspace / "road_following_settings.json"
        self.runs_path = self.workspace / "road_following_runs.jsonl"
        self.app_settings_path = self.workspace / "car_app_settings.json"
        self.train_settings = TrainSettings()
        if self.settings_path.exists():
            try:
                self.train_settings.update(json.loads(self.settings_path.read_text()))
            except Exception:
                pass
        self.train_settings.network = "resnet18"
        self.runs = self._read_runs()
        self._model_meta_cache = (None, None)
        self.lock = threading.RLock()
        self.mode = "drive"
        self.dataset_name = "A"
        self.preview = True
        self.auto_step = True      # Collect: after each click, drive a short step toward the clicked point
        self.step_seconds = 0.3    # how long that step drives, at the W A S D speed
        self._stepping = False
        self._step_cancel = threading.Event()
        self.speed_limit = 0.25
        self.settings = DriveSettings(throttle=0.2, smoothing=0.5)
        self.driver: AutoDriver | None = None
        self.trainer: Trainer | None = None
        self.train = {"state": "idle", "progress": 0.0, "epochs": 25, "loss": None, "val_loss": None, "losses": [],
                      "val_losses": [], "lr": None, "started": None, "message": "", "network": None}
        self.model = None
        self.model_mtime = None
        self.snapshot = None
        self.toast = None
        self.camera_jpeg = None
        self.viewers = {"camera": 0}
        self._viewer_lock = threading.Lock()
        self.last_seen = time.time()
        self.laps = LapTimer()
        self._drive_run = None
        # Obstacles: camera setup, photos + detector, taught avoidance
        self.geo = CameraGeometry.load(self.workspace / "camera_setup.json", camera.kind)
        # Delay compensation needs how far the model's x moves per radian the car turns (the camera's view) and,
        # in the simulator (start_car.py --sim), its slower speed per unit of throttle
        self.settings.x_per_rad = 1 / self.geo._a
        if camera.kind == "sim":
            self.settings.speed_per_throttle = 2.3
        self.det_path = self.workspace / "obstacle_detector.pth"
        self.avoid_path = self.workspace / "obstacle_avoidance.pth"
        self.obs_settings_path = self.workspace / "obstacle_settings.json"
        self.det_dataset = DetDataset(self.workspace)
        self.avoid_dataset = AvoidDataset(self.workspace)
        self.det_settings = DetTrainSettings()
        self.avoid = AvoidSettings()
        self.obs_throttle = 0.18
        self.obs = {"show_detections": True, "use_detector": True, "show_avoid": True, "sub": "setup"}
        self._load_obs_settings()
        self._load_app_settings()
        self.det_trainer = None
        self.det_train = {"state": "idle", "progress": 0.0, "epochs": self.det_settings.epochs, "loss": None,
                          "losses": [], "message": "", "arch": None, "started": None}
        self.avoid_trainer = None
        self.avoid_train = {"state": "idle", "progress": 0.0, "message": ""}
        self.detector = None
        self.detector_mtime = None
        self._det_failed = None
        self._det_meta_cache = (None, None)
        self._det_stats = None
        self.avoid_model = None
        self.avoid_mtime = None
        self._avoid_count = None
        self._avoid_last = None
        self.pending = None        # a picture waiting for its boxes: {"id", "det", "frame", "boxes"}
        self._load_dataset()
        self._running = True
        threading.Thread(target=self._render_loop, daemon=True, name="render").start()
        threading.Thread(target=self._monitor_loop, daemon=True, name="monitor").start()

    # ------------------------------------------------------------------ files and models
    def _load_dataset(self):
        self.dataset = Dataset(self.workspace, self.dataset_name)

    def _notify(self, text, kind="info"):
        self.toast = {"text": text, "kind": kind, "id": time.time()}

    def _ensure_model(self):
        if not self.model_path.exists():
            self.model = None
            return None
        mtime = self.model_path.stat().st_mtime
        if self.model is None or mtime != self.model_mtime:
            try:
                self.model = load_model(self.model_path)
            except Exception as ex:
                self.model = None
                self._notify(f"Can't load road_following_model.pth: {ex}", "error")
            self.model_mtime = mtime
        return self.model

    def _model_meta(self):
        if not self.model_path.exists():
            return None
        mtime = self.model_path.stat().st_mtime
        if self._model_meta_cache[0] == mtime:
            return self._model_meta_cache[1]
        meta = {}
        sidecar = self.model_path.with_suffix(".json")
        if sidecar.exists() and sidecar.stat().st_mtime >= mtime - 2:
            try:
                meta = json.loads(sidecar.read_text())
            except Exception:
                meta = {}
        if "network" not in meta:
            try:
                meta = {"network": detect_network(torch.load(self.model_path, map_location="cpu"))}
            except Exception as ex:
                meta = {"network": None, "error": str(ex)}
        net = meta.get("network")
        meta["label"] = NETWORKS[net]["label"] if net in NETWORKS else "unknown model"
        meta["saved"] = time.strftime("%H:%M", time.localtime(mtime))
        self._model_meta_cache = (mtime, meta)
        return meta

    def _read_runs(self):
        runs = []
        if self.runs_path.exists():
            for line in self.runs_path.read_text().splitlines():
                try:
                    runs.append(json.loads(line))
                except ValueError:
                    pass
        return runs

    def _write_runs(self):
        tmp = self.runs_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in self.runs))
        os.replace(tmp, self.runs_path)

    SELF_DRIVE_KEYS = ("throttle", "steering_gain", "steering_bias", "smoothing", "max_steer", "corner_slowdown",
                       "min_speed", "reverse_speed", "reverse_seconds", "delay_comp")

    def _load_app_settings(self):
        try:
            saved = json.loads(self.app_settings_path.read_text())
        except (OSError, ValueError):
            return
        self.speed_limit = float(np.clip(saved.get("speed_limit", self.speed_limit), 0.05, 0.6))
        for k in self.SELF_DRIVE_KEYS:
            if k in saved.get("self_drive", {}):
                setattr(self.settings, k, float(saved["self_drive"][k]))
        collect = saved.get("collect", {})
        self.auto_step = bool(collect.get("auto_step", self.auto_step))
        self.step_seconds = float(np.clip(collect.get("step_seconds", self.step_seconds), 0.1, 1.0))

    def _save_app_settings(self):
        data = {"speed_limit": self.speed_limit, "self_drive": {k: getattr(self.settings, k) for k in self.SELF_DRIVE_KEYS},
                "collect": {"auto_step": self.auto_step, "step_seconds": self.step_seconds}}
        try:
            self.app_settings_path.write_text(json.dumps(data, indent=1))
        except OSError:
            pass

    OBS_OPTIONS = ("show_detections", "use_detector", "show_avoid")

    def _load_obs_settings(self):
        if not self.obs_settings_path.exists():
            return
        try:
            saved = json.loads(self.obs_settings_path.read_text())
            self.det_settings.update({k: v for k, v in saved.get("detector", {}).items() if k != "arch"})
            self.avoid.update(saved.get("avoid", {}))
            if "throttle" in saved:
                self.obs_throttle = float(saved["throttle"])
            for k in self.OBS_OPTIONS:
                if k in saved.get("options", {}):
                    self.obs[k] = bool(saved["options"][k])
        except Exception:
            pass

    def _save_obs_settings(self):
        data = {"detector": self.det_settings.as_dict(), "avoid": self.avoid.as_dict(), "throttle": self.obs_throttle,
                "options": {k: self.obs[k] for k in self.OBS_OPTIONS}}
        try:
            self.obs_settings_path.write_text(json.dumps(data, indent=1))
        except OSError:
            pass

    def _ensure_detector(self):
        if not self.det_path.exists():
            self.detector = None
            return None
        mtime = self.det_path.stat().st_mtime
        if (self.detector is None or mtime != self.detector_mtime) and mtime != self._det_failed:
            try:
                self.detector = Detector(self.det_path)
                self.detector_mtime = mtime
            except Exception as ex:
                self._det_failed = mtime
                self._notify(f"Can't load obstacle_detector.pth: {ex}", "error")
        return self.detector

    def _det_meta(self):
        if not self.det_path.exists():
            return None
        mtime = self.det_path.stat().st_mtime
        if self._det_meta_cache[0] == mtime:
            return self._det_meta_cache[1]
        meta = {}
        sidecar = self.det_path.with_suffix(".json")
        if sidecar.exists():
            try:
                meta = json.loads(sidecar.read_text())
            except Exception:
                meta = {}
        meta["label"] = ARCHS.get(meta.get("arch"), {}).get("label", "detector")
        meta.setdefault("saved", time.strftime("%H:%M", time.localtime(mtime)))
        self._det_meta_cache = (mtime, meta)
        return meta

    def _ensure_avoid_model(self):
        if not self.avoid_path.exists():
            self.avoid_model = None
            return None
        mtime = self.avoid_path.stat().st_mtime
        if self.avoid_model is None or mtime != self.avoid_mtime:
            try:
                self.avoid_model = AvoidModel(self.avoid_path)
            except Exception as ex:
                self.avoid_model = None
                self._notify(f"Can't load obstacle_avoidance.pth: {ex}", "error")
            self.avoid_mtime = mtime
        return self.avoid_model

    def _avoid_meta(self):
        sidecar = self.avoid_path.with_suffix(".json")
        if not self.avoid_path.exists() or not sidecar.exists():
            return None
        try:
            return json.loads(sidecar.read_text())
        except Exception:
            return None

    # ------------------------------------------------------------------ frames
    def _watch(self, delta):
        with self._viewer_lock:
            self.viewers["camera"] += delta

    def _render_loop(self):
        seen = -1
        while self._running:
            t0 = time.time()
            if not self.viewers["camera"]:
                self.camera_jpeg = None
                time.sleep(0.05)
                continue
            try:
                got = self.camera.wait(seen, timeout=0.5)
                if got is None or got[0] is None:
                    self.camera_jpeg = _jpeg(_placeholder(self.camera.error or "Waiting for the camera…"))
                    continue
                frame, seen, _ = got
                self.camera_jpeg = _jpeg(self._compose(frame))
            except Exception:
                traceback.print_exc()
                time.sleep(0.5)
            time.sleep(max(0.0, 1 / DISPLAY_FPS - (time.time() - t0)))

    def _driving(self):
        d = self.driver
        return d is not None and d.running

    def _compose(self, frame):
        d = self.driver
        if self.mode == "obstacles":
            return self._compose_obstacles(frame)
        img = frame.copy()
        uv = None
        if self.mode == "selfdrive" and d is not None and d.running and not isinstance(d, ObstacleDriver):
            uv = (d.state["x"] / 2 + 0.5, d.state["y"] / 2 + 0.5)
        elif self.mode == "collect" and self.preview and not self._training():
            model = self._ensure_model()
            if model is not None:
                x, y = predict(model, main_view(frame))
                uv = (x / 2 + 0.5, y / 2 + 0.5)
        if uv is not None:
            _dot(img, uv, BLUE)
        return img

    def _training(self):
        return any(t is not None and t.thread.is_alive() for t in (self.trainer, self.det_trainer, self.avoid_trainer))

    def _compose_obstacles(self, frame):
        d = self.driver
        k = CAPTURE_W / DET_W
        if isinstance(d, ObstacleDriver) and d.running and d.view is not None:
            show, plan, lane_xy = d.view
            img = cv2.resize(show, (CAPTURE_W, CAPTURE_H)) if show.shape[1] != CAPTURE_W else show.copy()
            return draw_overlay(img, plan, lane_xy, self.geo, k, self.avoid)
        sub = self.obs["sub"]
        img = frame.copy()
        if sub == "setup":
            return self._draw_setup(img)
        if self._training():
            return img
        dets, lane_xy, predicted = None, None, None
        det_img = det_view(frame)
        if sub == "teach" or (self.obs["show_detections"] and sub in ("photos", "detector", "drive")):
            det = self._ensure_detector()
            if det is not None:
                dets = det(det_img, self.avoid.threshold)
        if sub == "teach":
            model = self._ensure_model()
            if model is not None:
                lane_xy = predict(model, main_view(frame))
            am = self._ensure_avoid_model() if self.obs["show_avoid"] else None
            if am is not None and dets is not None:
                obs = [o for o in (locate(dd, DET_W, DET_H, self.geo, FRONT) for dd in dets) if o]
                if any(-0.3 < o["near"] < self.avoid.trigger for o in obs):
                    lane_floor = self.geo.floor_point(lane_xy[0] / 2 + 0.5, lane_xy[1] / 2 + 0.5) if lane_xy else None
                    tx, ty = am(features(lane_floor, obs, self.avoid.lane_width))
                    predicted = (max(tx, 0.6), ty)
        img = draw_overlay(img, None, lane_xy, self.geo, k, detections=dets, predicted=predicted)
        if sub == "teach" and self._avoid_last is not None and time.time() - self._avoid_last[2] < 0.6:
            _dot(img, self._avoid_last[:2], GREEN, 7, line=False)
        return img

    def _draw_setup(self, img):
        """Distance lines on the floor (from the bumper) and the lane edges, from the camera setup."""
        H, W = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        half = self.avoid.lane_width / 2
        for m, color in ((0.5, (200, 200, 200)), (1.0, GREEN), (1.5, (200, 200, 200)), (2.0, (200, 200, 200))):
            pts = [(int(u * W), int(v * H)) for u, v in self.geo.distance_line(m, half_width=half)]
            if len(pts) < 2:
                continue
            arr = np.array(pts, np.int32)
            cv2.polylines(img, [arr], False, (255, 255, 255), 5 if m == 1.0 else 3, cv2.LINE_AA)
            cv2.polylines(img, [arr], False, color, 3 if m == 1.0 else 1, cv2.LINE_AA)
            inside = [q for q in pts if 0 <= q[0] < W and 0 <= q[1] < H]
            if not inside:
                continue
            x, y = max(inside, key=lambda q: q[0])  # label at the right end, inside the picture
            org = (max(6, min(W - 58, x + 6)), max(16, min(H - 6, y + 5)))
            cv2.putText(img, f"{m:.1f} m", org, font, 0.55, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(img, f"{m:.1f} m", org, font, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        for side in (-half, half):
            pts = [self.geo.car_to_image(FRONT + m, side) for m in np.linspace(0.0, 2.5, 20)]
            pts = [(int(p[0] * W), int(p[1] * H)) for p in pts if p is not None]
            if len(pts) >= 2:
                cv2.polylines(img, [np.array(pts, np.int32)], False, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.polylines(img, [np.array(pts, np.int32)], False, ORANGE, 1, cv2.LINE_AA)
        return img

    def _monitor_loop(self):
        """Stop a self-driving car when the browser stops checking in (closed tab, laptop asleep, Wi-Fi drop)."""
        while self._running:
            d = self.driver
            if d is not None and d.running and time.time() - self.last_seen > HEARTBEAT:
                d.stop("lost contact with the browser")
                self.car.stop()
            time.sleep(0.2)

    # ------------------------------------------------------------------ state for the UI
    def state(self):
        self.last_seen = time.time()
        d = self.driver
        tr = self.train
        eta = None
        if tr["state"] == "running" and tr["started"] and tr["progress"] > 0.02:
            eta = (time.time() - tr["started"]) * (1 - tr["progress"]) / tr["progress"]
        driving = bool(d and d.running)
        if driving:
            steer = d.state["steer"]
            throttle = d.state.get("throttle", 0.0)
        else:
            steer, throttle = self.car.steering, self.car.throttle
        return {
            "name": self.name, "mode": self.mode, "dataset": self.dataset_name,
            "datasets": {n: len(Dataset(self.workspace, n)) for n in ("A", "B")},
            "images": len(self.dataset), "preview": self.preview,
            "auto_step": self.auto_step, "step_seconds": self.step_seconds, "stepping": self._stepping,
            "hardware": {"camera": self.camera.label, "camera_ok": self.camera.ok, "camera_error": self.camera.error,
                         "fps": round(self.camera.fps, 1), "car_ok": self.car.ok, "car_error": self.car.error,
                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"},
            "car": {"steering": steer, "throttle": throttle},
            "laps": self.laps.summary(),
            "train": {k: tr[k] for k in ("state", "progress", "epochs", "loss", "val_loss", "lr", "message",
                                         "losses", "val_losses", "network")} | {"eta": eta},
            "train_settings": self.train_settings.as_dict(), "train_defaults": TrainSettings().as_dict(),
            "networks": {"resnet18": NETWORKS["resnet18"]},
            "runs": [r for r in reversed(self.runs)][:12],
            "model": (lambda m: m and {k: m.get(k) for k in ("network", "label", "saved", "run", "val_loss",
                                                             "train_loss", "error")})(self._model_meta()),
            "drive": {"running": driving and not isinstance(d, ObstacleDriver),
                      "mode": d.state["mode"] if d else "stopped", "reason": d.reason if d else "",
                      "recoveries": d.state["recoveries"] if d else 0,
                      "infer_ms": d.state["infer_ms"] if d else None, "fps": d.state["fps"] if d else None},
            "settings": {k: getattr(self.settings, k) for k in self.SELF_DRIVE_KEYS},
            "speed_limit": self.speed_limit,
            "toast": self.toast, "snapshot_id": id(self.snapshot) if self.snapshot else None,
            "obstacles": self._obstacle_state(),
        }

    def _obstacle_state(self):
        d, tr, at = self.driver, self.det_train, self.avoid_train
        od = d if isinstance(d, ObstacleDriver) else None
        eta = None
        if tr["state"] == "running" and tr["started"] and tr["progress"] > 0.02:
            eta = (time.time() - tr["started"]) * (1 - tr["progress"]) / tr["progress"]
        meta = self._det_meta()
        if self._det_stats is None:
            self._det_stats = self.det_dataset.stats()
        if self._avoid_count is None:
            self._avoid_count = len(self.avoid_dataset)
        am = self._avoid_meta()
        return {
            "options": {k: self.obs[k] for k in self.OBS_OPTIONS} | {"sub": self.obs["sub"]},
            "setup": self.geo.setup.as_dict(), "dataset": self._det_stats,
            "pending": self.pending and {"id": self.pending["id"], "boxes": self.pending["boxes"]},
            "train": {k: tr[k] for k in ("state", "progress", "epochs", "loss", "losses", "message", "arch")} | {"eta": eta},
            "settings": self.det_settings.as_dict(), "arch": ARCHS[self.det_settings.arch],
            "detector": meta and {k: meta.get(k) for k in ("arch", "label", "map50", "precision", "recall",
                                                           "images", "saved", "seconds")},
            "teach": {"examples": self._avoid_count, "train": dict(at),
                      "model": am and {k: am.get(k) for k in ("examples", "val_agreement", "train_agreement",
                                                              "val_median_cm", "saved", "seconds")}},
            "avoid": self.avoid.as_dict(), "throttle": self.obs_throttle,
            "drive": {"running": bool(od and od.running), "detector": bool(od and od.detector is not None),
                      "phase": od.state.get("phase") if od else None, "side": od.state.get("side") if od else None,
                      "avoids": od.state.get("avoids", 0) if od else 0, "recoveries": od.state["recoveries"] if od else 0,
                      "mode": od.state["mode"] if od else "stopped", "reason": od.reason if od else "",
                      "det_ms": od.state.get("det_ms") if od else None, "infer_ms": od.state["infer_ms"] if od else None,
                      "fps": od.state["fps"] if od else None},
        }

    # ------------------------------------------------------------------ driving
    def set_mode(self, mode):
        with self.lock:
            if mode == self.mode:
                return
            self.stop_all()
            self.pending = None
            self.mode = mode

    def stop_all(self, reason="stopped"):
        self._step_cancel.set()
        if self.driver is not None:
            self.driver.stop(reason)
        self.car.stop()

    def _need_car(self):
        if not self.car.ok:
            raise ValueError(self.car.error or "servo driver not found")

    def drive(self, throttle, steering):
        if self._stepping:  # a key pressed during a collect step: the keys take over (from the next re-send)
            if throttle or steering:
                self._step_cancel.set()
            return
        if self._driving() or self.pending is not None or not self.car.ok:
            return
        self.car.drive(float(np.clip(throttle, -1, 1)) * self.speed_limit, float(np.clip(steering, -1, 1)))

    def _frame(self):
        frame, _, t = self.camera.latest()
        if frame is None or time.time() - t > 1.0:
            raise ValueError(self.camera.error or "no picture from the camera")
        return frame

    def collect_click(self, u, v):
        with self.lock:
            if self._stepping:
                raise ValueError("the car is still moving: click when it has stopped")
            main = main_view(self._frame())
            px, py = int(np.clip(u, 0, 0.999) * MAIN), int(np.clip(v, 0, 0.999) * MAIN)
            self.dataset.save(main, px, py, {"time": round(time.time(), 2), "car": self.name})
            snap = main.copy()
            cv2.circle(snap, (px, py), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(snap, (px, py), 5, GREEN, -1, cv2.LINE_AA)
            self.snapshot = _jpeg(snap, 90)
            self._start_step(u, v)

    def _start_step(self, u, v):
        """After a click in Collect or Obstacles > Teach: drive a short step, steering as clicked."""
        if self.auto_step and self.car.ok and not self._driving():
            steer = self._steer_to_click(float(np.clip(u, 0, 0.999)), float(np.clip(v, 0, 0.999)))
            self._stepping = True
            self._step_cancel.clear()
            threading.Thread(target=self._collect_step, args=(steer, self.mode), daemon=True, name="collect-step").start()

    @staticmethod
    def _steer_to_click(u, v):
        """The click's place across the picture is the steering (the scale over the Collect camera): centre 0,
        left edge -1 (full left), right edge +1 (full right). The model learns x the same way."""
        return float(np.clip(2 * u - 1, -1, 1))

    def _collect_step(self, steer, mode="collect"):
        """Collect: like the simulator's "move forward after each click", but driven: steering as clicked, for
        step_seconds at the W A S D speed, a short brake, then still. Clicks wait until the picture has settled.
        The wheels stay where they were steered (no return to centre): the next click starts from there, the way
        self-drive carries its steering from one frame to the next. Stop (Esc) and the W A S D keys still take over."""
        try:
            end = time.time() + self.step_seconds
            while time.time() < end and not self._step_cancel.is_set() and self.mode == mode:
                self.car.drive(self.speed_limit, steer)  # also keeps the car's watchdog happy
                time.sleep(0.05)
            if not self._step_cancel.is_set():
                self.car.drive(-self.speed_limit, steer)  # brake (the ESC brakes on reverse while rolling forward)
                time.sleep(0.1)
                self.car.drive(0.0, steer)  # still, wheels kept at the clicked steering
            self._step_cancel.wait(0.35)  # the car comes to rest and the camera catches up
        finally:
            self.car.drive(0.0, self.car.steering)  # never leave the motor on; the steering stays as it is now
            self._stepping = False

    def undo(self):
        with self.lock:
            if self.dataset.undo():
                self.snapshot = None
                self._notify("Removed the last image")

    def clear(self):
        with self.lock:
            n = self.dataset.clear()
            self.snapshot = None
            self._notify(f"Deleted {n} images from dataset {self.dataset_name}")

    # ------------------------------------------------------------------ training
    def set_train_settings(self, values: dict):
        with self.lock:
            if self.train["state"] == "running":
                raise ValueError("wait until training has finished")
            self.train_settings.update({k: v for k, v in values.items() if k != "network"})
            self.settings_path.write_text(json.dumps(self.train_settings.as_dict(), indent=1))

    def reset_train_settings(self):
        with self.lock:
            self.train_settings = TrainSettings()
            self.settings_path.write_text(json.dumps(self.train_settings.as_dict(), indent=1))
        self._notify("Training settings back to the defaults")

    def use_run(self, run_id):
        run = next((r for r in self.runs if r["id"] == run_id), None)
        if run is None:
            raise ValueError(f"no run #{run_id}")
        self.reset_train_settings()
        self.set_train_settings(run["settings"])
        self._notify(f"Settings from run #{run_id} loaded")

    def _gpu_free(self):
        if self._driving():
            raise ValueError("stop the car first: it needs the GPU to drive")
        if self._training():
            raise ValueError("wait until the training that is running has finished")

    def train_start(self, datasets, epochs=None):
        with self.lock:
            if self.trainer is not None and self.trainer.thread.is_alive():
                return
            self._gpu_free()
            if epochs is not None:
                self.set_train_settings({"epochs": epochs})
            cfg = TrainSettings().update(self.train_settings.as_dict())
            names = [n for n in datasets if n in ("A", "B")] or [self.dataset_name]
            self.train.update(state="running", progress=0.0, epochs=cfg.epochs, loss=None, val_loss=None, losses=[],
                              val_losses=[], lr=cfg.lr, started=time.time(), network=cfg.network,
                              message=f"Training {NETWORKS[cfg.network]['label']} on dataset {' + '.join(names)}…")

            def progress(done, total, loss):
                self.train["progress"] = done / total
                self.train["loss"] = loss
                pts = self.train["losses"]
                pts.append((round(done, 3), loss))
                if len(pts) > 400:
                    del pts[1:-1:2]

            def epoch_done(epoch, loss, val_loss, lr):
                self.train["lr"] = lr
                if val_loss is not None:
                    self.train["val_loss"] = val_loss
                    self.train["val_losses"].append((epoch, val_loss))

            def finished(ok, message):
                if ok:
                    res = trainer.result
                    run = {"id": 1 + max((r["id"] for r in self.runs), default=0),
                           "time": time.strftime("%b %d %H:%M"), "datasets": names, **res, "best_lap": None}
                    self.runs.append(run)
                    self._write_runs()
                    res["run"] = run["id"]
                    self.train["val_loss"] = res["val_loss"]
                    self.model_path.with_suffix(".json").write_text(json.dumps(res, indent=1))
                    message = f"Run #{run['id']}: {message}"
                self.train.update(state="done" if ok else "error", message=message,
                                  progress=1.0 if ok else self.train["progress"])
                self._notify("Model ready: try it in Self-Drive" if ok else message, "success" if ok else "error")

            trainer = Trainer([Dataset(self.workspace, n) for n in names], self.model_path, None,
                              progress, finished, settings=cfg, on_epoch=epoch_done)
            self.trainer = trainer.start()

    def train_stop(self):
        if self.trainer is not None:
            self.trainer.stop_requested = True

    # ------------------------------------------------------------------ self-drive
    def selfdrive_start(self):
        with self.lock:
            if self._driving():
                return
            self._need_car()
            self._frame()
            if self._training():
                raise ValueError("wait until training has finished")
            model = self._ensure_model()
            if model is None:
                raise ValueError("no model yet: collect images and train first")
            self.stop_all()
            self.laps.reset()
            self.last_seen = time.time()
            self._drive_run = (self._model_meta() or {}).get("run")
            self.driver = AutoDriver(self.car.racecar, DriveCamera(self.camera), model, self.settings)
            self._record(self.driver, "selfdrive")
            self.driver.start()

    record_dir = None  # jetracer-car --record: save every self-drive run there (staff)

    def _record(self, driver, kind):
        if self.record_dir is None:
            return
        folder = pathlib.Path(self.record_dir) / time.strftime(f"{self.name}-%Y%m%d-%H%M%S-{kind}")
        driver.recorder = Recorder(folder)
        (folder / "settings.json").write_text(json.dumps(asdict(driver.settings), indent=1))
        print(f"recording this run to {folder}", flush=True)

    def lap(self):
        if not self._driving():
            raise ValueError("laps are timed while the car drives itself")
        lap = self.laps.mark()
        if lap is None:
            self._notify("Lap timer started")
            return
        d = self.driver
        if not isinstance(d, ObstacleDriver):  # laps around obstacles aren't road-following records
            run = next((r for r in self.runs if r["id"] == self._drive_run), None)
            if run is not None and (run.get("best_lap") is None or lap < run["best_lap"]):
                run.update(best_lap=round(lap, 2), lap_speed=round(self.settings.throttle, 2))
                self._write_runs()
                self._notify(f"New best lap for run #{run['id']}: {lap:.1f} s", "success")
                return
        self._notify(f"Lap {len(self.laps.laps)}: {lap:.1f} s")

    # ------------------------------------------------------------------ obstacles
    def obstacles_options(self, body):
        for k in self.OBS_OPTIONS:
            if k in body:
                self.obs[k] = bool(body[k])
        if body.get("sub") in OBS_SUBS and body["sub"] != self.obs["sub"]:
            self.stop_all()
            self.pending = None
            self.obs["sub"] = body["sub"]
        self._save_obs_settings()

    def obstacles_setup(self, body):
        self.geo.update({k: body[k] for k in ("pitch", "height") if k in body})
        if "lane_width" in body:
            self.avoid.update({"lane_width": body["lane_width"]})
            self._save_obs_settings()

    def photo_take(self):
        with self.lock:
            if self._driving():
                raise ValueError("stop the car first")
            self.car.stop()
            frame = self._frame()
            det = det_view(frame)
            boxes = []
            detector = self._ensure_detector() if not self._training() else None
            if detector is not None:  # suggestions from the current detector: the student fixes them
                boxes = [[round(v, 4) for v in (x1 / DET_W, y1 / DET_H, x2 / DET_W, y2 / DET_H)]
                         for x1, y1, x2, y2 in (dd["box"] for dd in detector(det, 0.5))]
            self.pending = {"id": uuid.uuid4().hex[:12], "det": det, "frame": frame.copy(), "boxes": boxes}
            return {"id": self.pending["id"], "boxes": boxes}

    def photo_save(self, pid, boxes):
        with self.lock:
            p = self.pending
            if p is None or p["id"] != pid:
                raise ValueError("that picture is gone: take a new one")
            out = []
            for b in boxes:
                u1, v1, u2, v2 = (float(np.clip(x, 0, 1)) for x in b)
                x1, x2 = sorted((u1 * DET_W, u2 * DET_W))
                y1, y2 = sorted((v1 * DET_H, v2 * DET_H))
                if x2 - x1 >= 4 and y2 - y1 >= 4:
                    out.append(([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)], "box"))
            self.det_dataset.save(p["det"], out, {"car": self.name, "time": round(time.time(), 2)})
            self._det_stats = None
            self.pending = None

    def photo_cancel(self):
        self.pending = None

    def photo_jpeg(self, pid):
        p = self.pending
        return _jpeg(p["frame"], 90) if p is not None and p["id"] == pid else None

    def photo_undo(self):
        imgs = self.det_dataset.images
        files = sorted(imgs.glob("*.jpg"), key=os.path.getmtime) if imgs.exists() else []
        if files:
            files[-1].unlink()
            self._det_stats = None
            self._notify("Removed the last picture")

    def photo_clear(self):
        n = self.det_dataset.clear()
        self._det_stats = None
        self._notify(f"Deleted {n} pictures")

    def detector_train(self, body):
        with self.lock:
            if self.det_trainer is not None and self.det_trainer.thread.is_alive():
                return
            self._gpu_free()
            self.det_settings.update({k: body[k] for k in ("epochs",) if k in body})
            self._save_obs_settings()
            cfg = DetTrainSettings().update(self.det_settings.as_dict())
            self.det_train.update(state="running", progress=0.0, epochs=cfg.epochs, loss=None, losses=[], arch=cfg.arch,
                                  started=time.time(), message=f"Training {ARCHS[cfg.arch]['label']}…")

            def progress(done, total, loss):
                self.det_train["progress"] = done / total
                self.det_train["loss"] = loss
                pts = self.det_train["losses"]
                pts.append((round(done, 3), loss))
                if len(pts) > 400:
                    del pts[1:-1:2]

            def finished(ok, message):
                self.det_train.update(state="done" if ok else "error", message=message,
                                      progress=1.0 if ok else self.det_train["progress"])
                self._notify("Detector ready: now teach the avoidance (step 4)" if ok else message,
                             "success" if ok else "error")

            self.det_trainer = DetTrainer(self.det_dataset, self.det_path, cfg, progress, finished).start()

    def detector_settings(self, body):
        if self.det_train["state"] == "running":
            raise ValueError("wait until training has finished")
        self.det_settings.update({k: body[k] for k in ("epochs",) if k in body})
        self._save_obs_settings()

    def detector_stop(self):
        if self.det_trainer is not None:
            self.det_trainer.stop_requested = True

    def teach_click(self, u, v):
        with self.lock:
            if self._stepping:
                raise ValueError("the car is still moving: click when it has stopped")
            u, v = float(np.clip(u, 0, 0.999)), float(np.clip(v, 0, 0.999))
            target = self.geo.floor_point(u, v)
            if target is None or target[0] < FRONT:
                raise ValueError("click on the floor in front of the car, where it should drive")
            frame = self._frame()
            self.avoid_dataset.save(det_view(frame), main_view(frame), u, v, target, self.geo.setup.pitch,
                                    self.avoid.lane_width, {"car": self.name})
            self._avoid_count = None
            self._avoid_last = (u, v, time.time())
            self._start_step(u, v)  # like Collect: the car drives a short step the way you clicked

    def teach_undo(self):
        if self.avoid_dataset.undo():
            self._avoid_count = None
            self._notify("Removed the last click")

    def teach_clear(self):
        n = self.avoid_dataset.clear()
        self._avoid_count = None
        self._notify(f"Deleted {n} clicks")

    def teach_train(self):
        with self.lock:
            if self.avoid_trainer is not None and self.avoid_trainer.thread.is_alive():
                return
            self._gpu_free()
            if not self.model_path.exists():
                raise ValueError("no road-following model yet: train one first (steps 2 and 3)")
            if not self.det_path.exists():
                raise ValueError("no detector yet: take pictures and train one first")
            self.avoid_train = {"state": "running", "progress": 0.0, "message": "Learning from your clicks…"}

            def progress(f):
                self.avoid_train["progress"] = f

            def finished(ok, message):
                self.avoid_train.update(state="done" if ok else "error", message=message, progress=1.0 if ok else 0.0)
                self._notify("Avoidance model ready: try it in Drive" if ok else message, "success" if ok else "error")

            self.avoid_trainer = AvoidTrainer(self.avoid_dataset, self.avoid_path, self.model_path, self.det_path,
                                              self.geo, FRONT, self.avoid.threshold,
                                              on_done=finished, on_progress=progress,
                                              lane_width=self.avoid.lane_width).start()

    def obstacles_drive_start(self, use_detector=None):
        with self.lock:
            if self._driving():
                return
            if use_detector is not None:
                self.obs["use_detector"] = bool(use_detector)
            self._need_car()
            self._frame()
            if self._training():
                raise ValueError("wait until training has finished")
            model = self._ensure_model()
            if model is None:
                raise ValueError("no road-following model yet: train one first (steps 2 and 3)")
            detector = avoider = None
            if self.obs["use_detector"]:
                detector = self._ensure_detector()
                am = self._ensure_avoid_model()
                if detector is None or am is None:
                    raise ValueError("train the detector (step 3) and teach the avoidance (step 4) first")
                avoider = LearnedAvoider(self.geo, WHEELBASE, MAX_STEER_ANGLE, FRONT, am, self.avoid)
            self.stop_all()
            self.laps.reset()
            self.last_seen = time.time()
            cfg = DriveSettings(**asdict(self.settings))
            cfg.throttle = self.obs_throttle
            self.driver = ObstacleDriver(self.car.racecar, DriveCamera(self.camera, dual=True), model, cfg, detector, avoider)
            self._record(self.driver, "obstacles")
            self.driver.start()

    def obstacles_settings(self, body):
        self.avoid.update({k: v for k, v in body.items() if k in self.avoid.as_dict()})
        if "throttle" in body:
            self.obs_throttle = float(np.clip(body["throttle"], 0.05, 0.6))
            if isinstance(self.driver, ObstacleDriver) and self.driver.running:
                self.driver.settings.throttle = self.obs_throttle
        self._save_obs_settings()

    def shutdown(self):
        self._running = False
        self.stop_all("the app stopped")
        for t in (self.trainer, self.det_trainer, self.avoid_trainer):
            if t is not None:
                t.stop_requested = True
        self.car.close()
        self.camera.close()


class Handler(BaseHTTPRequestHandler):
    app: CarApp = None

    def log_message(self, *args):
        pass

    def _json(self, data, status=HTTPStatus.OK):
        body = json.dumps(data, default=float).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _image(self, data):
        if data is None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _stream(self):
        app = self.app
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = None
        app._watch(+1)
        try:
            while app._running:
                frame = app.camera_jpeg
                if frame is not None and frame is not last:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                    last = frame
                time.sleep(1 / (2 * DISPLAY_FPS))
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            app._watch(-1)

    def do_GET(self):
        url = urlparse(self.path)
        path, app = url.path, self.app
        if path == "/stream/camera":
            return self._stream()
        if path == "/api/state":
            return self._json(app.state())
        if path == "/api/snapshot.jpg":
            return self._image(app.snapshot)
        if path == "/api/obstacles/photo.jpg":
            return self._image(app.photo_jpeg(parse_qs(url.query).get("id", [""])[0]))
        file = (STATIC / ("index.html" if path in ("", "/") else path.lstrip("/"))).resolve()
        if STATIC not in file.parents or not file.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = file.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", CONTENT_TYPES.get(file.suffix, mimetypes.guess_type(file.name)[0]
                                                           or "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        app = self.app
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            body = {}
        path = urlparse(self.path).path
        result = None
        try:
            if path == "/api/stop":
                app.stop_all("stopped by you")
                app.pending = None
            elif path == "/api/mode":
                app.set_mode(body["mode"])
            elif path == "/api/drive":
                app.drive(body.get("throttle", 0.0), body.get("steering", 0.0))
            elif path == "/api/speed_limit":
                app.speed_limit = float(np.clip(body["value"], 0.05, 0.6))
                app._save_app_settings()
            elif path == "/api/collect/click":
                app.collect_click(body["u"], body["v"])
            elif path == "/api/collect/undo":
                app.undo()
            elif path == "/api/collect/clear":
                app.clear()
            elif path == "/api/collect/options":
                if "preview" in body:
                    app.preview = bool(body["preview"])
                if "auto_step" in body:
                    app.auto_step = bool(body["auto_step"])
                if "step_seconds" in body:
                    app.step_seconds = float(np.clip(body["step_seconds"], 0.1, 1.0))
                if "auto_step" in body or "step_seconds" in body:
                    app._save_app_settings()
                if body.get("dataset") in ("A", "B"):
                    app.dataset_name = body["dataset"]
                    app._load_dataset()
            elif path == "/api/train/start":
                app.train_start(body.get("datasets", [app.dataset_name]), body.get("epochs"))
            elif path == "/api/train/settings":
                app.set_train_settings(body)
            elif path == "/api/train/defaults":
                app.reset_train_settings()
            elif path == "/api/train/use_run":
                app.use_run(int(body["id"]))
            elif path == "/api/train/stop":
                app.train_stop()
            elif path == "/api/selfdrive/start":
                app.selfdrive_start()
            elif path in ("/api/selfdrive/stop", "/api/obstacles/drive/stop"):
                app.stop_all("stopped by you")
            elif path == "/api/selfdrive/settings":
                for key in CarApp.SELF_DRIVE_KEYS:
                    if key in body:
                        setattr(app.settings, key, float(body[key]))
                app._save_app_settings()
            elif path == "/api/lap":
                app.lap()
            elif path == "/api/obstacles/options":
                app.obstacles_options(body)
            elif path == "/api/obstacles/setup":
                app.obstacles_setup(body)
            elif path == "/api/obstacles/photo/take":
                result = app.photo_take()
            elif path == "/api/obstacles/photo/save":
                app.photo_save(body.get("id"), body.get("boxes", []))
            elif path == "/api/obstacles/photo/cancel":
                app.photo_cancel()
            elif path == "/api/obstacles/photo/undo":
                app.photo_undo()
            elif path == "/api/obstacles/clear":
                app.photo_clear()
            elif path == "/api/obstacles/train":
                app.detector_train(body)
            elif path == "/api/obstacles/detector_settings":
                app.detector_settings(body)
            elif path == "/api/obstacles/train/stop":
                app.detector_stop()
            elif path == "/api/obstacles/teach/click":
                app.teach_click(body["u"], body["v"])
            elif path == "/api/obstacles/teach/undo":
                app.teach_undo()
            elif path == "/api/obstacles/teach/clear":
                app.teach_clear()
            elif path == "/api/obstacles/teach/train":
                app.teach_train()
            elif path == "/api/obstacles/drive/start":
                app.obstacles_drive_start(body.get("use_detector"))
            elif path == "/api/obstacles/settings":
                app.obstacles_settings(body)
            else:
                return self._json({"error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)
            self._json({"ok": True, **(result or {})})
        except ValueError as ex:
            self._json({"error": str(ex)}, HTTPStatus.BAD_REQUEST)
        except Exception as ex:
            traceback.print_exc()
            self._json({"error": str(ex)}, HTTPStatus.BAD_REQUEST)


def _owner() -> str:
    import getpass
    try:
        return getpass.getuser()
    except Exception:
        return ""


def _is_own_app(port) -> bool:
    import urllib.request
    try:
        state = json.loads(urllib.request.urlopen(f"http://localhost:{port}/api/state", timeout=2).read())
        return "hardware" in state
    except Exception:
        return False


def serve(workspace, port=8765, host="127.0.0.1", camera=None, car=None, name=None, record_dir=None, stuck_motion=None):
    import signal
    from ..hardware import car_name
    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError:
        if _is_own_app(port):
            print(f"The JetRacer app is already running: open http://localhost:{port}")
            return
        raise OSError(f"port {port} is already used by another program")
    print("Starting the JetRacer app (loading PyTorch, the camera and the servo driver)…", flush=True)
    camera = camera or Camera()
    car = car or Car()
    app = CarApp(workspace, camera, car, name or car_name())
    app.record_dir = record_dir
    if stuck_motion is not None:  # a camera whose picture changes differently (the simulator's)
        app.settings.stuck_motion = stuck_motion
    Handler.app = app
    server.daemon_threads = True

    def bye(signum, frame):  # SSH logout (SIGHUP) or kill (SIGTERM): stop the car before exiting
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # SIGINT too: a background start ignores Ctrl+C
        signal.signal(sig, bye)
    t0 = time.time()
    while camera.frame is None and not camera.error and time.time() - t0 < 8:
        time.sleep(0.1)
    print(f"  car:     {app.name}" + ("" if car.ok else f"   ({car.error})"))
    print(f"  camera:  {camera.label}" + (f"   ({camera.error})" if camera.error else ""))
    print(f"  GPU:     {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU only)'}")
    print(f"  files:   {app.workspace}")
    if record_dir:
        print(f"  record:  every self-drive run to {record_dir}")
    where = "localhost" if host in ("127.0.0.1", "localhost") else host
    print(f"\nJetRacer app running at http://{where}:{port}\nKeep this terminal open. Ctrl+C stops the app (and the car).",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        server.server_close()
        print("\nStopped. The car is at neutral.")
