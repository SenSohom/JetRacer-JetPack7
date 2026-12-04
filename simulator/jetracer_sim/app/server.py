"""JetRacer Simulator app: a local web server (standard library only) behind a single-page UI.

    python start_simulator.py            # opens http://localhost:8765 in your browser
"""
from __future__ import annotations

import json
import math
import mimetypes
import os
import pathlib
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
import torch

from ..avoidance import (AvoidDataset, AvoidModel, AvoidSettings, AvoidTrainer, DualCamera, LearnedAvoider,
                         ObstacleDriver, draw_overlay, features, locate)
from ..dataset import NETWORKS, Dataset, Trainer, TrainSettings, detect_network, load_model, predict
from ..detection import ARCHS, DET_H, DET_W, DetDataset, Detector, DetTrainer, DetTrainSettings, boxes_from_ids
from ..driver import AutoDriver, DriveSettings
from ..obstacles import CLASSES, KINDS, PATTERNS, default_count, max_count
from ..vehicle import WHEELBASE
from ..jetracer_api import SimCamera, SimRacecar
from ..tracks import DEFAULT_TRACK, TRACK_LABELS, TRACK_NAMES
from ..world import SimWorld

STATIC = pathlib.Path(__file__).resolve().parent / "static"
DISPLAY = 448            # camera shown at 2x the 224 px the model sees
DISPLAY_DET = (896, 504)  # Obstacles tab: the detector's 448 x 252 frame at 2x
MAP_SIZE = 420
# fixed types: on Windows, mimetypes reads the registry, which some installers set wrongly (e.g. .js as text/plain)
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
                 ".jpg": "image/jpeg", ".ico": "image/x-icon", ".json": "application/json"}
GREEN, BLUE, ORANGE = (90, 199, 52), (255, 122, 10), (10, 159, 255)  # BGR: Apple-ish system colours


def torch_load(path):
    return torch.load(path, map_location="cpu")


def _jpeg(img, quality=85):
    return bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1])


class SimApp:
    def __init__(self, track: str = DEFAULT_TRACK, workspace: str | os.PathLike = "workspace"):
        self.workspace = pathlib.Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.model_path = self.workspace / "road_following_model.pth"
        # names start with road_following_ like the images, so packaging leaves a teacher's own files out
        self.settings_path = self.workspace / "road_following_settings.json"
        self.runs_path = self.workspace / "road_following_runs.jsonl"
        self.train_settings = TrainSettings()
        if self.settings_path.exists():
            try:
                self.train_settings.update(json.loads(self.settings_path.read_text()))
            except Exception:
                pass
        self.runs = self._read_runs()
        self._model_meta_cache = (None, None)
        self._laps_seen = 0
        self._drive_run = None
        self.lock = threading.RLock()
        self.mode = "drive"
        self.dataset_name = "A"
        self.auto_advance = True
        self.show_guide = False
        self.preview = True
        self.manual = {"throttle": 0.0, "steering": 0.0}
        self.speed_limit = 0.35
        self.settings = DriveSettings()
        self.driver: AutoDriver | None = None
        self.trainer: Trainer | None = None
        self.train = {"state": "idle", "progress": 0.0, "epochs": 25, "loss": None, "val_loss": None, "losses": [],
                      "val_losses": [], "lr": None, "started": None, "message": "", "network": None}
        self.model = None
        self.model_mtime = None
        self.snapshot = None
        self.toast = None
        self.raw = None
        self.camera_jpeg = None
        self.map_jpeg = None
        self.prediction = None
        # open camera/map streams: with no browser watching, nothing is rendered, so idle simulators
        # leave the GPU to the others (on a shared machine several simulators split its frames)
        self.viewers = {"camera": 0, "map": 0}
        self._viewer_lock = threading.Lock()
        # Obstacles tab: photos + detector, taught avoidance (the road-following files stay as they are)
        self.det_path = self.workspace / "obstacle_detector.pth"
        self.avoid_path = self.workspace / "obstacle_avoidance.pth"
        self.obs_settings_path = self.workspace / "obstacle_settings.json"
        self.det_dataset = DetDataset(self.workspace)
        self.avoid_dataset = AvoidDataset(self.workspace)
        self.det_settings = DetTrainSettings()
        self.avoid = AvoidSettings()
        self.obs_drive = DriveSettings()
        self.obs = {"show_labels": True, "show_detections": True, "use_detector": True, "reshuffle": False,
                    "kinds": list(CLASSES), "count": None, "patterns": list(PATTERNS), "bends": True,
                    "auto_advance": True, "show_guide": False, "show_avoid": True, "sub": "course"}
        self._load_obs_settings()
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
        self._avoid_last = None   # (u, v) of the last click, shown on the camera for a moment
        self._build_world(track)
        self._load_dataset()
        self._running = True
        threading.Thread(target=self._render_loop, daemon=True).start()
        threading.Thread(target=self._map_loop, daemon=True).start()

    # ------------------------------------------------------------------ setup
    def _build_world(self, track):
        self.track = track
        self.world = SimWorld(track=track)
        self.world.renderer.add_view("det", DET_W, DET_H)
        self.world.obstacle_config.update(count=self.obs["count"] or default_count(self.world),
                                          kinds=self.obs["kinds"], reshuffle=self.obs["reshuffle"],
                                          patterns=self.obs["patterns"], bends=self.obs["bends"])
        self.world.obstacle_config["count"] = min(self.world.obstacle_config["count"], max_count(self.world))
        self.world.shuffle_obstacles()
        self.world.obstacles_on = self.mode == "obstacles"
        self.avoid.lane_width = round(2 * self.world.half_width, 2)
        self.car = SimRacecar(world=self.world)
        self.camera = SimCamera(world=self.world, width=224, height=224, capture_fps=60)

    def _load_dataset(self):
        self.dataset = Dataset(self.workspace, self.dataset_name)
        positions = self.dataset.positions()
        self.recovery_total = sum(1 for m in positions if m.get("recovery"))
        # the map only shows images taken on the current track
        self.marks = [(m["x"], m["y"], ORANGE if m.get("recovery") else GREEN)
                      for m in positions if "x" in m and m.get("track", self.track) == self.track]

    def _notify(self, text, kind="info"):
        self.toast = {"text": text, "kind": kind, "id": time.time()}

    def _ensure_model(self):
        if not self.model_path.exists():
            self.model = None
            return None
        mtime = self.model_path.stat().st_mtime
        if self.model is None or mtime != self.model_mtime:
            self.model = load_model(self.model_path)
            self.model_mtime = mtime
        return self.model

    def _model_meta(self):
        """Which network the saved model is and how it was trained (cached until the file changes)."""
        if not self.model_path.exists():
            return None
        mtime = self.model_path.stat().st_mtime
        if self._model_meta_cache[0] == mtime:
            return self._model_meta_cache[1]
        meta = {}
        sidecar = self.model_path.with_suffix(".json")
        if sidecar.exists() and sidecar.stat().st_mtime >= mtime - 2:  # written with this model (not by a notebook)
            try:
                meta = json.loads(sidecar.read_text())
            except Exception:
                meta = {}
        if "network" not in meta:
            try:
                meta = {"network": detect_network(torch_load(self.model_path))}
            except Exception as ex:
                meta = {"network": None, "error": str(ex)}
        net = meta.get("network")
        meta["label"] = NETWORKS[net]["label"] if net in NETWORKS else "unknown model"
        meta["saved"] = time.strftime("%H:%M", time.localtime(mtime))
        self._model_meta_cache = (mtime, meta)
        return meta

    OBS_OPTIONS = ("show_labels", "show_detections", "use_detector", "reshuffle", "bends", "auto_advance", "show_guide", "show_avoid")

    def _load_obs_settings(self):
        if not self.obs_settings_path.exists():
            return
        try:
            saved = json.loads(self.obs_settings_path.read_text())
            self.det_settings.update(saved.get("detector", {}))
            self.avoid.update({k: v for k, v in saved.get("avoid", {}).items() if k != "lane_width"})
            if "throttle" in saved:
                self.obs_drive.throttle = float(saved["throttle"])
            opts = saved.get("options", {})
            for k in self.OBS_OPTIONS:
                if k in opts:
                    self.obs[k] = bool(opts[k])
            for k in ("kinds", "patterns"):
                if isinstance(opts.get(k), list) and opts[k]:
                    self.obs[k] = list(opts[k])
        except Exception:
            pass

    def _save_obs_settings(self):
        opts = {k: self.obs[k] for k in self.OBS_OPTIONS} | {"kinds": self.obs["kinds"], "patterns": self.obs["patterns"]}
        data = {"detector": self.det_settings.as_dict(), "avoid": self.avoid.as_dict(), "throttle": self.obs_drive.throttle,
                "options": opts}
        try:
            self.obs_settings_path.write_text(json.dumps(data, indent=1))
        except OSError:
            pass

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

    def _front(self):
        p = self.world.params
        return p.collision_body_center_x + p.length / 2

    def _ensure_detector(self):
        if not self.det_path.exists():
            self.detector = None
            return None
        mtime = self.det_path.stat().st_mtime
        if (self.detector is None or mtime != self.detector_mtime) and mtime != self._det_failed:
            try:
                self.detector = Detector(self.det_path)
                self.detector_mtime = mtime
            except Exception as ex:  # e.g. a file copied in by hand that isn't a detector: don't retry every frame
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

    def _det_dataset_stats(self):
        if self._det_stats is None:
            self._det_stats = self.det_dataset.stats()
        return self._det_stats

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

    def _track_laps(self):
        """Credit each self-driven lap to the training run that made the current model."""
        stats = self.world.summary()
        if stats["laps"] < self._laps_seen:  # car put back at the start
            self._laps_seen = stats["laps"]
        d = self.driver
        if (stats["laps"] > self._laps_seen and d is not None and d.running and stats["last_lap"]
                and not isinstance(d, ObstacleDriver)):  # laps around obstacles aren't road-following records
            lap = float(stats["last_lap"])
            run = next((r for r in self.runs if r["id"] == self._drive_run), None)
            if run is not None and (run.get("best_lap") is None or lap < run["best_lap"]):
                run.update(best_lap=round(lap, 2), lap_speed=round(self.settings.throttle, 2),
                           lap_track=self.track)
                self._write_runs()
                self._notify(f"New best lap for run #{run['id']}: {lap:.1f} s", "success")
        self._laps_seen = stats["laps"]

    # ------------------------------------------------------------------ frames
    def _watch(self, kind, delta):
        with self._viewer_lock:
            self.viewers[kind] += delta

    def _render_loop(self):
        while self._running:
            t0 = time.time()
            if not self.viewers["camera"]:  # nobody watching (self-drive keeps driving on its own thread)
                self.camera_jpeg = None     # so the next viewer doesn't first see an old frame
                time.sleep(0.05)
                continue
            try:
                if self.mode == "obstacles":
                    self.camera_jpeg = _jpeg(self._compose_obstacles())
                    time.sleep(max(0.0, 1 / 30 - (time.time() - t0)))
                    continue
                driver = self.driver
                if driver is not None and driver.running and driver.last_image is not None:
                    raw = driver.last_image
                    st = driver.state
                    self.prediction = (st["x"], st["y"])
                else:
                    raw = self.world.render()
                    self.prediction = None
                    if self.mode == "collect" and self.preview:
                        model = self._ensure_model()
                        if model is not None:
                            self.prediction = predict(model, raw)
                self.raw = raw
                self.camera_jpeg = _jpeg(self._compose(raw))
            except Exception:
                traceback.print_exc()
                time.sleep(0.5)
            time.sleep(max(0.0, 1 / 30 - (time.time() - t0)))

    def _compose(self, raw):
        img = cv2.resize(raw, (DISPLAY, DISPLAY), interpolation=cv2.INTER_LINEAR)
        k = DISPLAY / 224
        if self.mode == "collect" and self.show_guide:
            uv = self.world.ideal_target()
            if uv is not None:
                c = (int(uv[0] * k), int(uv[1] * k))
                cv2.circle(img, c, 14, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(img, c, 14, GREEN, 1, cv2.LINE_AA)
        if self.prediction is not None and self.mode in ("collect", "selfdrive"):
            x, y = self.prediction
            c = (int((x / 2 + 0.5) * DISPLAY), int((y / 2 + 0.5) * DISPLAY))
            cv2.line(img, (DISPLAY // 2, DISPLAY), c, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.line(img, (DISPLAY // 2, DISPLAY), c, BLUE, 1, cv2.LINE_AA)
            cv2.circle(img, c, 9, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, 7, BLUE, -1, cv2.LINE_AA)
        return img

    def _compose_obstacles(self):
        d = self.driver
        w = self.world
        k = DISPLAY_DET[0] / DET_W
        if isinstance(d, ObstacleDriver) and d.running and d.view is not None:
            det_img, plan, lane_xy = d.view
            self.prediction = lane_xy
            img = cv2.resize(det_img, DISPLAY_DET, interpolation=cv2.INTER_LINEAR)
            return draw_overlay(img, plan, lane_xy, w.renderer, k, self.avoid)
        self.prediction = None
        sub = self.obs["sub"]
        teach = sub == "teach"
        labels_on = self.obs["show_labels"] and sub in ("course", "photos")
        v = w.render_views(0, ("main", "det") if teach else ("det",), ids=labels_on)
        labels = boxes_from_ids(v["det_ids"], v["obstacles"]) if labels_on else None
        dets, lane_xy, guide, predicted = None, None, None, None
        if teach or (self.obs["show_detections"] and sub in ("detector", "drive")):
            det = self._ensure_detector()
            if det is not None:
                dets = det(v["det"], self.avoid.threshold)
        if teach:
            model = self._ensure_model()
            if model is not None:
                lane_xy = predict(model, v["main"])
            if self.obs["show_guide"]:
                g = w.avoid_guide(zone=self.avoid.trigger)
                if g is not None:
                    uv = w.renderer.world_to_pixel(v["pose"], [g])[0]
                    if not np.isnan(uv).any():
                        guide = (uv[0] / w.renderer.cfg.width, uv[1] / w.renderer.cfg.height)
            am = self._ensure_avoid_model() if self.obs["show_avoid"] else None
            if am is not None and dets is not None:
                obs = [o for o in (locate(dd, DET_W, DET_H, w.renderer, self._front()) for dd in dets) if o]
                if any(-0.3 < o["near"] < self.avoid.trigger for o in obs):
                    lane_floor = w.renderer.floor_point(lane_xy[0] / 2 + 0.5, lane_xy[1] / 2 + 0.5) if lane_xy else None
                    tx, ty = am(features(lane_floor, obs, self.avoid.lane_width))
                    predicted = (max(tx, 0.6), ty)
        img = cv2.resize(v["det"], DISPLAY_DET, interpolation=cv2.INTER_LINEAR)
        img = draw_overlay(img, None, lane_xy, w.renderer, k, detections=dets, labels=labels, guide=guide,
                           predicted=predicted)
        if teach and self._avoid_last is not None and time.time() - self._avoid_last[2] < 0.6:
            u, vv, _ = self._avoid_last
            c = (int(u * DISPLAY_DET[0]), int(vv * DISPLAY_DET[1]))
            cv2.circle(img, c, 9, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, 7, (89, 199, 52), -1, cv2.LINE_AA)
        return img

    def _map_loop(self):
        while self._running:
            try:
                target = None
                if self.prediction is not None:
                    x, y = self.prediction
                    target = ((x / 2 + 0.5) * 224, (y / 2 + 0.5) * 224)
                self._track_laps()
                if self.viewers["map"]:
                    marks = self.marks if self.mode in ("collect", "train") else None
                    self.map_jpeg = _jpeg(self.world.minimap(MAP_SIZE, target_uv=target, marks=marks, theme="app",
                                                             info=False), 92)
            except Exception:
                traceback.print_exc()
            time.sleep(0.1)

    # ------------------------------------------------------------------ state for the UI
    def state(self):
        w = self.world
        s, ey, ephi = (float(v) for v in w.frenet[0])
        summary = w.summary()
        images, recovery = len(self.dataset), self.recovery_total
        d = self.driver
        model_info = self._model_meta()
        tr = self.train
        eta = None
        if tr["state"] == "running" and tr["started"] and tr["progress"] > 0.02:
            elapsed = time.time() - tr["started"]
            eta = elapsed * (1 - tr["progress"]) / tr["progress"]
        return {
            "owner": _owner(),  # lets a second launcher tell its own simulator from another user's
            "mode": self.mode, "track": self.track, "tracks": [[t, TRACK_LABELS.get(t, t)] for t in TRACK_NAMES],
            "dataset": self.dataset_name,
            "datasets": {n: len(Dataset(self.workspace, n)) for n in ("A", "B")},
            "images": images, "recovery": recovery,
            "auto_advance": self.auto_advance, "show_guide": self.show_guide, "preview": self.preview,
            "car": {"s": s, "lap": w.lap_length, "offset": ey, "heading": math.degrees(ephi),
                    "speed": summary["speed"], "esc": summary["esc"], "steering": self.car.steering,
                    "throttle": self.car.throttle, "contact": bool(w.colliding[0])},
            "stats": {k: summary[k] for k in ("laps", "last_lap", "best_lap", "collisions", "mean_offset_cm")},
            "train": {k: tr[k] for k in ("state", "progress", "epochs", "loss", "val_loss", "lr", "message",
                                         "losses", "val_losses", "network")} | {"eta": eta},
            "train_settings": self.train_settings.as_dict(), "train_defaults": TrainSettings().as_dict(),
            "networks": NETWORKS,
            "runs": [r for r in reversed(self.runs)][:12],
            "model": model_info and {k: model_info.get(k) for k in ("network", "label", "saved", "run", "val_loss",
                                                                    "train_loss", "error")},
            "drive": {"running": bool(d and d.running), "mode": d.state["mode"] if d else "stopped",
                      "reason": d.reason if d else "", "recoveries": d.state["recoveries"] if d else 0,
                      "infer_ms": d.state["infer_ms"] if d else None, "fps": d.state["fps"] if d else None},
            "settings": {"throttle": self.settings.throttle, "steering_gain": self.settings.steering_gain,
                         "smoothing": self.settings.smoothing, "max_steer": self.settings.max_steer,
                         "corner_slowdown": self.settings.corner_slowdown},
            "speed_limit": self.speed_limit,
            "faults": {"camera": w.faults.camera_freeze_rate > 0, "i2c": w.faults.i2c_error_rate > 0},
            "toast": self.toast, "snapshot_id": id(self.snapshot) if self.snapshot else None,
            "obstacles": self._obstacle_state(),
        }

    def _obstacle_state(self):
        w, d, tr, at = self.world, self.driver, self.det_train, self.avoid_train
        od = d if isinstance(d, ObstacleDriver) else None
        eta = None
        if tr["state"] == "running" and tr["started"] and tr["progress"] > 0.02:
            eta = (time.time() - tr["started"]) * (1 - tr["progress"]) / tr["progress"]
        meta = self._det_meta()
        if self._avoid_count is None:
            self._avoid_count = len(self.avoid_dataset)
        am = self._avoid_meta()
        return {
            "count": w.obstacle_config["count"], "max": max_count(w),
            "placed": len({o.group for o in w.obstacles}), "pieces": len(w.obstacles),
            "kinds": w.obstacle_config["kinds"] or list(CLASSES), "classes": [[k, KINDS[k]["label"]] for k in CLASSES],
            "patterns": self.obs["patterns"], "pattern_names": [[k, v] for k, v in PATTERNS.items()],
            "options": {k: self.obs[k] for k in self.OBS_OPTIONS},
            "stats": dict(w.obstacle_stats), "dataset": self._det_dataset_stats(),
            "train": {k: tr[k] for k in ("state", "progress", "epochs", "loss", "losses", "message", "arch")} | {"eta": eta},
            "settings": self.det_settings.as_dict(), "archs": ARCHS,
            "detector": meta and {k: meta.get(k) for k in ("arch", "label", "map50", "ap", "precision", "recall",
                                                           "images", "saved", "seconds")},
            "teach": {"examples": self._avoid_count, "train": dict(at),
                      "model": am and {k: am.get(k) for k in ("examples", "val_agreement", "train_agreement",
                                                              "val_median_cm", "saved", "seconds")}},
            "avoid": self.avoid.as_dict(), "throttle": self.obs_drive.throttle,
            "lane_width_measured": round(2 * w.half_width, 2),
            "drive": {"running": bool(od and od.running), "detector": bool(od and od.detector is not None),
                      "phase": od.state.get("phase") if od else None, "side": od.state.get("side") if od else None,
                      "mode": od.state["mode"] if od else "stopped", "reason": od.reason if od else "",
                      "det_ms": od.state.get("det_ms") if od else None, "infer_ms": od.state["infer_ms"] if od else None,
                      "fps": od.state["fps"] if od else None},
        }

    # ------------------------------------------------------------------ actions
    def set_mode(self, mode):
        with self.lock:
            if mode == self.mode:
                return
            self._stop_motion()
            self.mode = mode
            self.world.obstacles_on = mode == "obstacles"

    def _stop_motion(self):
        if self.driver is not None:
            self.driver.stop("stopped")
        self.car.throttle = 0.0
        self.car.steering = 0.0
        self.manual = {"throttle": 0.0, "steering": 0.0}

    def drive(self, throttle, steering):
        if self.driver is not None and self.driver.running:
            return
        self.car.throttle = float(np.clip(throttle, -1, 1)) * self.speed_limit
        self.car.steering = float(np.clip(steering, -1, 1))

    def collect_click(self, u, v):
        with self.lock:
            raw = self.raw
            if raw is None:
                return
            px, py = int(np.clip(u, 0, 0.999) * 224), int(np.clip(v, 0, 0.999) * 224)
            w = self.world
            x, y, yaw = (float(q) for q in w.poses[0])
            s, ey, ephi = (float(q) for q in w.frenet[0])
            room = w.room_at(s)
            recovery = abs(ey) > 0.35 * room or abs(ephi) > 0.14  # near a wall or pointing >8° off the lane
            self.dataset.save(raw, px, py, {"x": x, "y": y, "yaw": yaw, "s": s, "offset": ey, "heading": ephi,
                                            "recovery": recovery, "track": self.track})
            self.marks.append((x, y, ORANGE if recovery else GREEN))
            self.recovery_total += bool(recovery)
            snap = raw.copy()
            cv2.circle(snap, (px, py), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(snap, (px, py), 5, GREEN, -1, cv2.LINE_AA)
            self.snapshot = _jpeg(snap, 90)
            if self.auto_advance:
                w.advance(0.15)

    def undo(self):
        with self.lock:
            if self.dataset.undo():
                self._load_dataset()
                self.snapshot = None
                self._notify("Removed the last image")

    def clear(self):
        with self.lock:
            n = self.dataset.clear()
            self._load_dataset()
            self.snapshot = None
            self._notify(f"Deleted {n} images from dataset {self.dataset_name}")

    def move(self, forward=0.0, slide=0.0, turn=0.0):
        w = self.world
        s, ey, ephi = (float(q) for q in w.frenet[0])
        room = w.room_at(s + forward, margin=0.04)
        w.place(0, s=s + forward, offset=float(np.clip(ey + slide, -room, room)),
                heading=float(np.clip(ephi + math.radians(turn), -1.2, 1.2)))

    def set_train_settings(self, values: dict):
        with self.lock:
            if self.train["state"] == "running":
                raise ValueError("wait until training has finished")
            self.train_settings.update(values)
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

    def train_start(self, datasets, epochs=None):
        with self.lock:
            if self.trainer is not None and self.trainer.thread.is_alive():
                return
            if epochs is not None:
                self.set_train_settings({"epochs": epochs})
            cfg = TrainSettings().update(self.train_settings.as_dict())  # a copy: the form may change meanwhile
            names = [n for n in datasets if n in ("A", "B")] or [self.dataset_name]
            self.train.update(state="running", progress=0.0, epochs=cfg.epochs, loss=None, val_loss=None, losses=[],
                              val_losses=[], lr=cfg.lr, started=time.time(), network=cfg.network,
                              message=f"Training {NETWORKS[cfg.network]['label']} on dataset {' + '.join(names)}…")

            def progress(done, total, loss):
                self.train["progress"] = done / total
                self.train["loss"] = loss
                pts = self.train["losses"]
                pts.append((round(done, 3), loss))
                if len(pts) > 400:  # keep the chart light: drop every other point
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
                    self.train["val_loss"] = res["val_loss"]  # the saved epoch's, not the last one's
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

    def selfdrive_start(self):
        with self.lock:
            model = self._ensure_model()
            if model is None:
                self._notify("No model yet: collect images and train first", "error")
                return
            if self.driver is not None and self.driver.running:
                return
            self._stop_motion()
            self.world.place(0)  # time laps from here, so every timed lap is driven by this model
            self._laps_seen = self.world.summary()["laps"]
            self._drive_run = (self._model_meta() or {}).get("run")
            self.driver = AutoDriver(self.car, self.camera, model, self.settings)
            self.driver.start()

    def selfdrive_stop(self):
        if self.driver is not None:
            self.driver.stop("stopped by you")

    # ------------------------------------------------------------------ Obstacles tab
    def obstacles_options(self, body):
        w = self.world
        for k in self.OBS_OPTIONS:
            if k in body:
                self.obs[k] = bool(body[k])
        if body.get("sub") in ("course", "photos", "detector", "teach", "drive"):
            self.obs["sub"] = body["sub"]
        w.obstacle_config["reshuffle"] = self.obs["reshuffle"]
        changed = "bends" in body
        for key, allowed in (("kinds", KINDS), ("patterns", PATTERNS)):
            if key in body:
                chosen = [k for k in body[key] if k in allowed]
                if not chosen:
                    raise ValueError(f"pick at least one of the {key}")
                self.obs[key] = chosen
                changed = True
        if "count" in body:
            self.obs["count"] = int(np.clip(int(body["count"]), 1, max_count(w)))
            changed = True
        if changed:
            w.shuffle_obstacles(count=self.obs["count"] or w.obstacle_config["count"], kinds=self.obs["kinds"],
                                patterns=self.obs["patterns"], bends=self.obs["bends"])
        self._save_obs_settings()

    def obstacles_shuffle(self):
        w = self.world
        w.shuffle_obstacles()
        placed = len({o.group for o in w.obstacles})
        if placed < w.obstacle_config["count"]:
            self._notify(f"Placed {placed} of {w.obstacle_config['count']}: no more room on this track")

    def obstacles_spot(self):
        if self.driver is not None and self.driver.running:
            return
        if not self.world.spot_before_obstacle():
            self._notify("No obstacles on the track: make a new layout", "error")

    def _advance(self):
        if self.obs["auto_advance"]:
            self.world.advance(0.15)

    def obstacles_photo(self):
        """Take a picture for the detector: the simulator adds a box around each obstacle in it."""
        with self.lock:
            v = self.world.render_views(0, ("det",), ids=True)
            boxes = boxes_from_ids(v["det_ids"], v["obstacles"])
            x, y, yaw = (float(q) for q in v["pose"])
            self.det_dataset.save(v["det"], boxes, {"track": self.track, "pose": [x, y, yaw]})
            self._det_stats = None
            self._advance()

    def obstacles_photo_undo(self):
        files = sorted(self.det_dataset.images.glob("*.jpg"), key=os.path.getmtime) if self.det_dataset.images.exists() else []
        if files:
            files[-1].unlink()
            self._det_stats = None
            self._notify("Removed the last picture")

    def obstacles_clear(self):
        n = self.det_dataset.clear()
        self._det_stats = None
        self._notify(f"Deleted {n} pictures")

    def obstacles_teach_click(self, u, v):
        """The student clicked where the car should drive: save the camera frames with that spot on the floor."""
        with self.lock:
            w = self.world
            u, v = float(np.clip(u, 0, 0.999)), float(np.clip(v, 0, 0.999))
            target = w.renderer.floor_point(u, v)
            if target is None or target[0] < 0.3:
                self._notify("Click on the floor, where the car should drive", "error")
                return
            views = w.render_views(0, ("main", "det"))
            x, y, yaw = (float(q) for q in views["pose"])
            self.avoid_dataset.save(views["det"], views["main"], u, v, target, w.renderer.appearance["pitch"],
                                    self.avoid.lane_width, {"track": self.track, "pose": [x, y, yaw]})
            self._avoid_count = None
            self._avoid_last = (u, v, time.time())
            self._advance()

    def obstacles_teach_undo(self):
        if self.avoid_dataset.undo():
            self._avoid_count = None
            self._notify("Removed the last click")

    def obstacles_teach_clear(self):
        n = self.avoid_dataset.clear()
        self._avoid_count = None
        self._notify(f"Deleted {n} clicks")

    def obstacles_teach_train(self):
        with self.lock:
            if self.avoid_trainer is not None and self.avoid_trainer.thread.is_alive():
                return
            if not self.model_path.exists():
                raise ValueError("no road-following model yet: train one on the empty track first (steps 2 and 3)")
            if not self.det_path.exists():
                raise ValueError("no detector yet: take pictures and train one first")
            self.avoid_train = {"state": "running", "progress": 0.0, "message": "Learning from your clicks…"}

            def progress(f):
                self.avoid_train["progress"] = f

            def finished(ok, message):
                self.avoid_train.update(state="done" if ok else "error", message=message, progress=1.0 if ok else 0.0)
                self._notify("Avoidance model ready: try it in Drive" if ok else message, "success" if ok else "error")

            self.avoid_trainer = AvoidTrainer(self.avoid_dataset, self.avoid_path, self.model_path, self.det_path,
                                              self.world.renderer, self._front(), self.avoid.threshold,
                                              on_done=finished, on_progress=progress).start()

    def obstacles_train(self, body):
        with self.lock:
            if self.det_trainer is not None and self.det_trainer.thread.is_alive():
                return
            self.det_settings.update({k: body[k] for k in ("arch", "epochs") if k in body})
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

    def obstacles_detector_settings(self, body):
        if self.det_train["state"] == "running":
            raise ValueError("wait until training has finished")
        if "arch" in body and "epochs" not in body and body["arch"] in ARCHS and body["arch"] != self.det_settings.arch:
            body = {**body, "epochs": ARCHS[body["arch"]]["epochs"]}  # each detector's usual number of epochs
        self.det_settings.update({k: body[k] for k in ("arch", "epochs") if k in body})
        self._save_obs_settings()

    def obstacles_train_stop(self):
        if self.det_trainer is not None:
            self.det_trainer.stop_requested = True

    def obstacles_drive_start(self, use_detector=None):
        with self.lock:
            if use_detector is not None:
                self.obs["use_detector"] = bool(use_detector)
            model = self._ensure_model()
            if model is None:
                self._notify("No road-following model yet: train one on the empty track first (steps 2 and 3)", "error")
                return
            detector = avoider = None
            if self.obs["use_detector"]:
                detector = self._ensure_detector()
                am = self._ensure_avoid_model()
                if detector is None or am is None:
                    self._notify("Train the detector (step 3) and teach the avoidance (step 4) first", "error")
                    return
            if self.driver is not None and self.driver.running:
                return
            self._stop_motion()
            w = self.world
            w.place(0)
            w.reset_obstacle_stats()
            self._laps_seen = w.summary()["laps"]
            if detector is not None:
                avoider = LearnedAvoider(w.renderer, WHEELBASE, w.params.s_max, self._front(), am, self.avoid)
            self.driver = ObstacleDriver(self.car, DualCamera(w), model, self.obs_drive, detector, avoider)
            self.driver.start()

    def obstacles_settings(self, body):
        self.avoid.update({k: v for k, v in body.items() if k in self.avoid.as_dict()})
        for k in ("throttle", "corner_slowdown"):
            if k in body:
                setattr(self.obs_drive, k, float(body[k]))
        self._save_obs_settings()

    def set_track(self, track):
        with self.lock:
            if track == self.track or track not in TRACK_NAMES:
                return
            self._stop_motion()
            old = self.world
            self._build_world(track)
            old.close()
            self._load_dataset()
            self._notify(f"Track: {TRACK_LABELS.get(track, track)}")


class Handler(BaseHTTPRequestHandler):
    app: SimApp = None

    def log_message(self, *args):  # keep the terminal quiet
        pass

    def _json(self, data, status=HTTPStatus.OK):
        body = json.dumps(data, default=float).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, getter, fps, kind):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = None
        self.app._watch(kind, +1)
        try:
            while True:
                frame = getter()
                if frame is not None and frame is not last:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                    last = frame
                time.sleep(1 / fps)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.app._watch(kind, -1)

    def do_GET(self):
        path = urlparse(self.path).path
        app = self.app
        if path == "/stream/camera":
            return self._stream(lambda: app.camera_jpeg, 30, "camera")
        if path == "/stream/map":
            return self._stream(lambda: app.map_jpeg, 10, "map")
        if path == "/api/state":
            return self._json(app.state())
        if path == "/api/snapshot.jpg":
            data = app.snapshot
            if data is None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        file = (STATIC / ("index.html" if path in ("", "/") else path.lstrip("/"))).resolve()
        if STATIC not in file.parents or not file.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = file.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", CONTENT_TYPES.get(file.suffix, mimetypes.guess_type(file.name)[0]
                                                           or "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        app = self.app
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        path = urlparse(self.path).path
        try:
            if path == "/api/mode":
                app.set_mode(body["mode"])
            elif path == "/api/drive":
                app.drive(body.get("throttle", 0.0), body.get("steering", 0.0))
            elif path == "/api/speed_limit":
                app.speed_limit = float(np.clip(body["value"], 0.15, 1.0))
            elif path == "/api/collect/click":
                app.collect_click(body["u"], body["v"])
            elif path == "/api/collect/undo":
                app.undo()
            elif path == "/api/collect/clear":
                app.clear()
            elif path == "/api/collect/options":
                for key in ("auto_advance", "show_guide", "preview"):
                    if key in body:
                        setattr(app, key, bool(body[key]))
                if body.get("dataset") in ("A", "B"):
                    app.dataset_name = body["dataset"]
                    app._load_dataset()
            elif path == "/api/car/move":
                app.move(body.get("forward", 0.0), body.get("slide", 0.0), body.get("turn", 0.0))
            elif path == "/api/car/random":
                app.world.random_pose(recovery=bool(body.get("recovery")))
            elif path == "/api/car/reset":
                app._stop_motion()
                app.world.reset()
            elif path == "/api/car/place":
                app.world.minimap(MAP_SIZE, theme="app", info=False)  # make sure the map geometry matches
                x, y = app.world.map_to_world(body["u"] * body["w"], body["v"] * body["h"], MAP_SIZE)
                app.world.place_near(x, y)
            elif path == "/api/lighting":
                app.world.renderer.randomize()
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
            elif path == "/api/selfdrive/stop":
                app.selfdrive_stop()
            elif path == "/api/selfdrive/settings":
                for key in ("throttle", "steering_gain", "smoothing", "max_steer", "corner_slowdown"):
                    if key in body:
                        setattr(app.settings, key, float(body[key]))
            elif path == "/api/faults":
                if "camera" in body:
                    app.world.faults.camera_freeze_rate = 0.1 if body["camera"] else 0.0
                if "i2c" in body:
                    app.world.faults.i2c_error_rate = 0.01 if body["i2c"] else 0.0
            elif path == "/api/track":
                app.set_track(body["track"])
            elif path == "/api/obstacles/options":
                app.obstacles_options(body)
            elif path == "/api/obstacles/shuffle":
                app.obstacles_shuffle()
            elif path == "/api/obstacles/spot":
                app.obstacles_spot()
            elif path == "/api/obstacles/photo":
                app.obstacles_photo()
            elif path == "/api/obstacles/photo/undo":
                app.obstacles_photo_undo()
            elif path == "/api/obstacles/clear":
                app.obstacles_clear()
            elif path == "/api/obstacles/train":
                app.obstacles_train(body)
            elif path == "/api/obstacles/detector_settings":
                app.obstacles_detector_settings(body)
            elif path == "/api/obstacles/train/stop":
                app.obstacles_train_stop()
            elif path == "/api/obstacles/teach/click":
                app.obstacles_teach_click(body["u"], body["v"])
            elif path == "/api/obstacles/teach/undo":
                app.obstacles_teach_undo()
            elif path == "/api/obstacles/teach/clear":
                app.obstacles_teach_clear()
            elif path == "/api/obstacles/teach/train":
                app.obstacles_teach_train()
            elif path == "/api/obstacles/drive/start":
                app.obstacles_drive_start(body.get("use_detector"))
            elif path == "/api/obstacles/drive/stop":
                app.selfdrive_stop()
            elif path == "/api/obstacles/settings":
                app.obstacles_settings(body)
            elif path == "/api/obstacles/stats/reset":
                app.world.reset_obstacle_stats()
            else:
                return self._json({"error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)
            self._json({"ok": True})
        except Exception as ex:
            traceback.print_exc()
            self._json({"error": str(ex)}, HTTPStatus.BAD_REQUEST)


def _remote_session() -> bool:
    """True over SSH or on a Linux machine without a desktop: no browser to open here, so print how to connect."""
    import sys
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return True
    return sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _print_remote_help(port, host):
    import getpass
    ssh = os.environ.get("SSH_CONNECTION", "").split()
    server = ssh[2] if len(ssh) >= 3 else "<this-machine>"
    print("\nRemote session: open the simulator from your own computer with an SSH tunnel.\n"
          f"  1. On your computer run:   ssh -N -L {port}:localhost:{port} {getpass.getuser()}@{server}\n"
          f"  2. Then open in your browser:   http://localhost:{port}")
    if host not in ("127.0.0.1", "localhost"):
        print(f"  (listening on {host}: on a trusted network you can also open http://{server}:{port} directly)")
    print()


def _owner() -> str:
    import getpass
    try:
        return getpass.getuser()
    except Exception:
        return ""


def _is_own_simulator(port) -> bool:
    """Is this user's simulator listening on `port`? (On a shared machine it may be another user's.)"""
    import urllib.request
    try:
        state = json.loads(urllib.request.urlopen(f"http://localhost:{port}/api/state", timeout=2).read())
        return state.get("owner") == _owner()
    except Exception:
        return False


def _bind(port, host="127.0.0.1", scan=True):
    """Listen on `port`, or (scan=True) the next free one. Returns (server, port), or (None, port) if this
    user's simulator already runs there. Ports used by other programs or other users are skipped."""
    for p in range(port, port + 20) if scan else [port]:
        try:
            return ThreadingHTTPServer((host, p), Handler), p
        except OSError:
            if _is_own_simulator(p):
                return None, p
    if scan:
        raise OSError(f"no free port between {port} and {port + 19}")
    raise OSError(f"port {port} is already used by another program or another user's simulator")


def serve(track=DEFAULT_TRACK, workspace="workspace", port=8765, open_browser=True, host="127.0.0.1",
          scan_ports=True):
    import webbrowser
    remote = _remote_session()
    open_browser = open_browser and not remote  # over SSH, webbrowser would open nothing (or a text browser) here
    server, port = _bind(port, host, scan_ports)
    url = f"http://localhost:{port}"
    if server is None:
        print(f"The JetRacer Simulator is already running at {url}" + (": opening it in your browser." if open_browser else "."))
        if remote:
            _print_remote_help(port, host)
        if open_browser:
            webbrowser.open(url)
        return
    print("Starting the JetRacer Simulator...")
    app = SimApp(track=track, workspace=workspace)
    Handler.app = app
    server.daemon_threads = True
    print(f"JetRacer Simulator running at {url}  (workspace: {app.workspace})\nPress Ctrl+C to quit.")
    if remote:
        _print_remote_help(port, host)
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app._running = False
        app._stop_motion()
        server.server_close()
