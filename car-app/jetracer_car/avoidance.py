"""Obstacle avoidance taught by the students, on top of the road-following model.

Every camera frame:
  1. lane centre: the road-following model's point (x, y) -> where that is on the floor (camera geometry)
  2. obstacles:   the student's detector boxes -> bottom corners -> distance and left / right edge on the floor
                  (the floor is flat, so a box's bottom edge is where the obstacle stands)
  3. free space:  a profile across the road in front of the car: obstacles (closer = stronger) and the lane
                  edges (lane centre +- lane width / 2)
  4. where to go: a small network, trained on the students' clicks ("drive here to get past"), turns that
                  profile into a point on the floor; pure pursuit steers there
  5. hand back:   when no obstacle is near any more, the road-following model steers again at once; for a short
                  while ("Careful after passing") it may turn back toward the side the box was on only gently,
                  so the car doesn't clip a box that has left the camera's view but is still beside it
The avoidance network never sees the camera image, only what the detector found, so it works wherever the
obstacles are. Distances are in the car's frame: x forward of the rear axle, y to the left, in metres.

Copied from the simulator (jetracer_sim/avoidance.py). On the real car the camera geometry comes from
geometry.CameraGeometry (set up in Obstacles > Setup), and "straight on after passing" is a time, not a distance
(the car has no speedometer).
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import threading
import time
import uuid
from dataclasses import dataclass, fields

import cv2
import numpy as np
import torch

from .driver import AutoDriver
from .detection import LABEL_COLORS_BGR

BINS, Y_RANGE, Z_NORM = 32, 1.6, 2.5   # profile: 32 strips of 10 cm from 1.6 m right to 1.6 m left; distances / 2.5 m
CENTRES = (np.arange(BINS) + 0.5) / BINS * 2 * Y_RANGE - Y_RANGE


@dataclass
class AvoidSettings:
    threshold: float = 0.5      # detector score needed to count a box
    trigger: float = 1.2        # the avoidance model takes over when an obstacle is this close to the bumper (m)
    confirm: int = 2            # ... seen in this many frames in a row
    avoid_speed: float = 0.8    # throttle x this while avoiding
    hold: float = 0.1           # seconds after the last obstacle has left the camera's view: the lane model steers,
                                # but toward the box's side at most PASS_TOWARD_BOX
    blend: float = 0.2          # seconds to hand the steering back to the road-following model
    lane_width: float = 1.2     # measured on the track (m): the ECE track between the ducts

    RANGES = {"threshold": (0.1, 0.95), "trigger": (0.5, 2.5), "confirm": (1, 6), "avoid_speed": (0.3, 1.0),
              "hold": (0.0, 2.0), "blend": (0.1, 1.5), "lane_width": (0.4, 4.0)}

    def update(self, values: dict) -> "AvoidSettings":
        for f in fields(self):
            if f.name in values:
                lo, hi = self.RANGES[f.name]
                v = min(hi, max(lo, float(values[f.name])))
                setattr(self, f.name, int(round(v)) if f.name == "confirm" else v)
        return self

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# ---------------------------------------------------------------------------------------------- geometry
def locate(det: dict, W: int, H: int, geo, front: float, pitch=None):
    """Where a detected obstacle stands: distance from the bumper ("near"), left and right edge (car frame)."""
    x1, y1, x2, y2 = det["box"]
    vn = y2 / H
    left = geo.floor_point(x1 / W, vn, pitch)
    right = geo.floor_point(x2 / W, vn, pitch)
    if left is None or right is None:
        return None
    x = min(left[0], right[0])
    cut_bottom = y2 >= H - 2 or vn > 0.9   # bottom behind the bumper: closer than it looks
    cut_side = x1 <= 1 or x2 >= W - 2      # partly out of the picture: beside the car
    return dict(det, x=x, near=x - front, left=left[1], right=right[1], cut=cut_bottom or cut_side, cut_side=cut_side)


def features(lane_floor, obstacles, lane_width: float) -> np.ndarray:
    """What the avoidance network sees, as three rows of 32 strips (10 cm each) across the road:
    the nearest row of obstacles and the obstacles further ahead (0 = free, closer = up to 1), and what is outside
    the lane; plus the lane centre and how far the nearest obstacle is."""
    ly = lane_floor[1] if lane_floor is not None else 0.0
    near_row, further = np.zeros(BINS, np.float32), np.zeros(BINS, np.float32)
    wall = ((CENTRES > ly + lane_width / 2) | (CENTRES < ly - lane_width / 2)).astype(np.float32)
    seen = [o for o in obstacles if -0.3 < o["near"] < Z_NORM]
    nearest = min((max(0.0, o["near"]) for o in seen), default=Z_NORM)
    for o in seen:
        d = max(0.0, o["near"])
        layer = near_row if d - nearest < 0.4 else further
        strip = (CENTRES >= o["right"] - 0.05) & (CENTRES <= o["left"] + 0.05)
        layer[strip] = np.maximum(layer[strip], 1.0 - d / Z_NORM)
    return np.concatenate([near_row, further, wall, [ly, nearest / Z_NORM]]).astype(np.float32)


N_IN = 3 * BINS + 2


def mirror(f: np.ndarray, target):
    """The same situation seen in a mirror (left <-> right): doubles the examples and keeps the network fair."""
    g = f.copy()
    for c in range(3):
        g[c * BINS:(c + 1) * BINS] = f[c * BINS:(c + 1) * BINS][::-1]
    g[3 * BINS] = -f[3 * BINS]
    return g, (target[0], -target[1])


def strip_of(y: float) -> int:
    return int(np.clip(np.floor((y + Y_RANGE) / (2 * Y_RANGE) * BINS), 0, BINS - 1))


class AvoidNet(torch.nn.Module):
    """Free-space rows -> a score for each strip across the road (where to drive through) and how far ahead."""

    def __init__(self, n_in: int = N_IN, hidden: int = 96):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                                       torch.nn.ReLU(), torch.nn.Linear(hidden, BINS + 1))

    def forward(self, x):
        return self.net(x)


def choose(out: torch.Tensor, prefer=None):
    """Turn the network's output into a point: the best-scoring strip (not an average of two ways around an
    obstacle, which would be the obstacle itself). prefer: keep to the side already chosen (no zig-zag)."""
    logits = out[:BINS].clone()
    if prefer is not None:
        logits += torch.from_numpy(1.5 * np.exp(-((CENTRES - prefer) / 0.3) ** 2).astype(np.float32))
    k = int(torch.argmax(logits))
    lo, hi = max(0, k - 2), min(BINS, k + 3)
    w = torch.softmax(logits[lo:hi], 0).numpy()
    return float(out[BINS]) * 2.0, float((w * CENTRES[lo:hi]).sum())


class AvoidModel:
    """A trained avoidance network: model(features, prefer) -> (x, y) on the floor in the car's frame."""

    def __init__(self, path):
        ck = torch.load(path, map_location="cpu")
        self.net = AvoidNet()
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()

    @torch.no_grad()
    def __call__(self, f: np.ndarray, prefer=None):
        return choose(self.net(torch.from_numpy(f)[None])[0], prefer)


# ---------------------------------------------------------------------------------------------- teaching data
class AvoidDataset:
    """The students' clicks: obstacle_avoidance/<id>_det.jpg (448 x 252), <id>_main.jpg (224 x 224), examples.jsonl."""

    def __init__(self, root):
        self.dir = pathlib.Path(root) / "obstacle_avoidance"
        self.file = self.dir / "examples.jsonl"
        self._lock = threading.Lock()

    def entries(self) -> list[dict]:
        if not self.file.exists():
            return []
        out = []
        for line in self.file.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if (self.dir / f"{e['id']}_det.jpg").exists():
                out.append(e)
        return out

    def __len__(self):
        return len(self.entries())

    def save(self, det_img, main_img, u: float, v: float, target, pitch: float, lane_width: float, meta=None):
        self.dir.mkdir(parents=True, exist_ok=True)
        i = uuid.uuid1().hex
        cv2.imwrite(str(self.dir / f"{i}_det.jpg"), det_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(self.dir / f"{i}_main.jpg"), main_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        e = {"id": i, "u": u, "v": v, "target": [float(target[0]), float(target[1])], "pitch": float(pitch),
             "lane_width": float(lane_width), "time": time.time(), **(meta or {})}
        with self._lock, open(self.file, "a") as f:
            f.write(json.dumps(e) + "\n")
        return e

    def undo(self) -> bool:
        es = self.entries()
        if not es:
            return False
        last = max(es, key=lambda e: e.get("time", 0))
        for suffix in ("_det.jpg", "_main.jpg"):
            p = self.dir / f"{last['id']}{suffix}"
            if p.exists():
                p.unlink()
        return True

    def clear(self) -> int:
        n = len(self.entries())
        if self.dir.exists():
            for p in self.dir.glob("*.jpg"):
                p.unlink()
            if self.file.exists():
                self.file.unlink()
        return n


class AvoidTrainer:
    """Turns every click into (what the detector and lane model see -> where the student clicked) and fits the
    network. Uses the current detector and lane model, so retrain after changing either."""

    def __init__(self, dataset: AvoidDataset, model_path, lane_model_path, detector_path, geo, front: float,
                 threshold: float, on_done=None, on_progress=None, epochs: int = 150, lane_width: float | None = None):
        self.dataset, self.model_path = dataset, pathlib.Path(model_path)
        self.lane_width = lane_width  # the track's width now (Setup); None: the width saved with each click
        self.lane_model_path, self.detector_path = lane_model_path, detector_path
        self.geo, self.front, self.threshold = geo, front, threshold
        self.on_done, self.on_progress, self.epochs = on_done, on_progress, epochs
        self.stop_requested = False
        self.result: dict = {}
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def examples(self, entries):
        from .dataset import load_model, predict
        from .detection import Detector
        lane, det = load_model(self.lane_model_path), Detector(self.detector_path)
        raw = []
        for n, e in enumerate(entries):
            img = cv2.imread(str(self.dataset.dir / f"{e['id']}_det.jpg"))
            main = cv2.imread(str(self.dataset.dir / f"{e['id']}_main.jpg"))
            if img is None or main is None:
                continue
            x, y = predict(lane, main)
            lane_floor = self.geo.floor_point(x / 2 + 0.5, y / 2 + 0.5, e["pitch"])
            obs = [o for o in (locate(d, img.shape[1], img.shape[0], self.geo, self.front, e["pitch"])
                               for d in det(img, self.threshold)) if o is not None]
            # the lane width belongs to the track, not to the click: a corrected width in Setup applies to old clicks
            raw.append((lane_floor, obs, self.lane_width or e["lane_width"], tuple(e["target"])))
            if self.on_progress:
                self.on_progress(0.5 * (n + 1) / len(entries))
        return raw

    @staticmethod
    def augment(example, shifts=(-0.15, -0.075, 0.0, 0.075, 0.15)):
        """The same situation with the car a little to the left or right (everything moves sideways together,
        the target too), each also mirrored: 10 examples from one click."""
        lane_floor, obs, lane_w, (tx, ty) = example
        out = []
        for d in shifts:
            lf = None if lane_floor is None else (lane_floor[0], lane_floor[1] + d)
            moved = [dict(o, left=o["left"] + d, right=o["right"] + d) for o in obs]
            f = features(lf, moved, lane_w)
            out.append((f, (tx, ty + d)))
            out.append(mirror(f, (tx, ty + d)))
        return out

    @staticmethod
    def fit(raw, epochs: int = 150, should_stop=lambda: False, progress=None):
        """Train on [(lane_floor, obstacles, lane_width, (x, y) clicked)]; every 7th click is held back to test."""
        X = np.array([features(lf, obs, lw) for lf, obs, lw, _ in raw], np.float32)
        Y = np.array([t for *_, t in raw], np.float32)
        idx = np.arange(len(X))
        val = idx[idx % 7 == 3] if len(X) >= 35 else idx[:0]
        tr = np.setdiff1d(idx, val)
        aug = [a for i in tr for a in AvoidTrainer.augment(raw[i])]
        Xt = torch.from_numpy(np.array([a[0] for a in aug], np.float32))
        tx = torch.tensor([a[1][0] / 2.0 for a in aug], dtype=torch.float32)
        k = torch.tensor([strip_of(a[1][1]) for a in aug])
        soft = torch.exp(-((torch.arange(BINS)[None] - k[:, None]) ** 2) / 2.0)   # neighbouring strips are nearly right
        soft = soft / soft.sum(1, keepdim=True)
        torch.manual_seed(0)
        net = AvoidNet()
        opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(epochs):
            if should_stop():
                break
            perm = torch.randperm(len(Xt))
            for b in range(0, len(Xt), 64):
                j = perm[b:b + 64]
                out = net(Xt[j])
                loss = -(soft[j] * torch.log_softmax(out[:, :BINS], 1)).sum(1).mean() + torch.nn.functional.mse_loss(out[:, BINS], tx[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            if progress and ep % 10 == 0:
                progress(ep / epochs)
        net.eval()

        def agreement(rows):  # share of clicks where the network picks a point within 20 cm (sideways) of the click
            if not len(rows):
                return None, None
            with torch.no_grad():
                pred = np.array([choose(net(torch.from_numpy(X[i])[None])[0])[1] for i in rows])
            err = np.abs(pred - Y[rows][:, 1])
            return float(np.mean(err <= 0.2)), float(100 * np.median(err))
        (acc_tr, _), (acc_val, med_val) = agreement(tr), agreement(val)
        return net, dict(examples=len(X), val_examples=len(val), train_agreement=acc_tr, val_agreement=acc_val,
                         val_median_cm=med_val)

    def _run(self):
        try:
            entries = self.dataset.entries()
            if len(entries) < 20:
                raise ValueError(f"only {len(entries)} clicks: teach at least 20 (better 100+) first")
            t0 = time.time()
            raw = self.examples(entries)
            net, metrics = self.fit(raw, self.epochs, lambda: self.stop_requested,
                                    (lambda f: self.on_progress(0.5 + 0.5 * f)) if self.on_progress else None)
            tmp = self.model_path.with_suffix(".tmp")
            torch.save({"state_dict": net.state_dict(), "bins": BINS, "y_range": Y_RANGE, "z_norm": Z_NORM}, tmp)
            os.replace(tmp, self.model_path)
            self.result = dict(metrics, seconds=round(time.time() - t0, 1), saved=time.strftime("%H:%M"))
            self.model_path.with_suffix(".json").write_text(json.dumps(self.result, indent=1))
            if self.on_done:
                a = metrics["val_agreement"]
                self.on_done(True, f"learned from {len(raw)} clicks" + (
                    f": agrees with {100 * a:.0f}% of the clicks it didn't train on (within 20 cm)" if a is not None else ""))
        except Exception as ex:
            import traceback
            traceback.print_exc()
            if self.on_done:
                self.on_done(False, f"training failed: {ex}")


# ---------------------------------------------------------------------------------------------- driving
PASS_TOWARD_BOX = 0.3  # while "careful after passing": the most the car may steer back toward the passed box


class LearnedAvoider:
    """Frame by frame: follow the lane, or let the avoidance network steer while an obstacle is close."""

    def __init__(self, geometry, wheelbase: float, max_angle: float, front: float, model: AvoidModel,
                 settings: AvoidSettings | None = None):
        self.geo, self.wheelbase, self.max_angle, self.front, self.model = geometry, wheelbase, max_angle, front, model
        self.settings = settings or AvoidSettings()
        self.reset()

    def reset(self):
        self.phase, self.target, self.lane_floor = "cruise", None, None
        self.box_side = None  # while passing: which side of the car the box is on
        self.confirm_n, self.pass_dist, self.t_last = 0, 0.0, None
        self.t_phase = time.time()

    def _set(self, phase, now):
        self.phase, self.t_phase = phase, now

    def step(self, now: float, lane_xy, detections, size) -> dict:
        s = self.settings
        W, H = size
        dt = 0.0 if self.t_last is None else min(0.5, max(0.0, now - self.t_last))
        self.t_last = now
        lp = self.geo.floor_point(lane_xy[0] / 2 + 0.5, lane_xy[1] / 2 + 0.5) if lane_xy is not None else None
        if lp is not None:
            self.lane_floor = lp
        obs = [o for o in (locate(d, W, H, self.geo, self.front) for d in detections) if o is not None]
        for o in obs:
            o["in_zone"] = -0.3 < o["near"] < s.trigger
        near = any(o["in_zone"] for o in obs)
        self.confirm_n = self.confirm_n + 1 if near else 0
        steer, throttle, blend = None, 1.0, 1.0
        if near and (self.phase == "avoid" or self.confirm_n >= s.confirm):
            if self.phase != "avoid":
                self._set("avoid", now)
            prefer = self.target[1] if self.phase == "avoid" and self.target is not None else None
            tx, ty = self.model(features(self.lane_floor, obs, s.lane_width), prefer)
            tx = max(tx, 0.6, abs(ty) / math.tan(math.radians(35)))  # never aim steeper than 35 degrees: no dive at the wall
            self.target = (tx, ty)
            delta = math.atan2(2 * self.wheelbase * ty, tx * tx + ty * ty)  # pure pursuit through (tx, ty)
            steer = float(np.clip(-delta / self.max_angle, -1, 1))       # + = right, like the lane model
            throttle = s.avoid_speed
        elif self.phase == "avoid":
            self._set("pass", now)
            self.pass_dist = 0.0
            # the car went around the box on the target's side, so the box is on the other side
            self.box_side = "right" if self.target is not None and self.target[1] > 0 else "left"
        if self.phase == "pass":
            throttle = s.avoid_speed  # steer stays None: the lane model steers, limited toward box_side (driver)
            self.pass_dist += dt  # seconds: the real car has no speedometer
            if self.pass_dist >= s.hold:
                self._set("return", now)
        if self.phase == "return":
            blend = min(1.0, (now - self.t_phase) / max(1e-3, s.blend))
            throttle = s.avoid_speed + (1 - s.avoid_speed) * blend
            if blend >= 1.0:
                self._set("cruise", now)
        side = None
        if self.phase == "avoid" and self.target is not None:
            side = "left" if self.target[1] > 0 else "right"
        return dict(steer=steer, throttle=throttle, blend=blend, phase=self.phase, side=side, obstacles=obs,
                    lane_floor=self.lane_floor, target=self.target if self.phase == "avoid" else None,
                    box_side=self.box_side if self.phase == "pass" else None)


class ObstacleDriver(AutoDriver):
    """The road-following self-driver plus the detector and the taught avoidance (detector=None: lane model only)."""

    def __init__(self, car, camera, model, settings, detector=None, avoider: LearnedAvoider | None = None):
        super().__init__(car, camera, model, settings)
        self.detector, self.avoider = detector, avoider
        self.view = None            # (448 x 252 frame, plan, (x, y)) for the app to draw
        self.state.update(phase="cruise", side=None, det_ms=0.0, avoids=0)
        self._from_steer = 0.0

    def _back_up(self):
        super()._back_up()
        if self.avoider is not None:
            self.avoider.reset()

    def _control(self, image, extra, steer, now):
        cfg = self.settings
        x, y, lane = self._lane_steer(image, steer)
        corner = 1 - cfg.corner_slowdown * min(1.0, abs(lane))
        show = extra.get("frame", extra["det"]) if extra is not None else None  # the sharper frame for the screen
        if self.detector is None or extra is None or self.avoider is None:
            self.view = (show, None, (x, y)) if extra is not None else None
            return lane, cfg.throttle * corner, x, y
        det_img = extra["det"]
        t0 = time.perf_counter()
        dets = self.detector(det_img, self.avoider.settings.threshold)
        ms = 1000 * (time.perf_counter() - t0)
        self.state["det_ms"] = ms if not self.state["det_ms"] else 0.9 * self.state["det_ms"] + 0.1 * ms
        before = self.avoider.phase
        plan = self.avoider.step(now, (x, y), dets, (det_img.shape[1], det_img.shape[0]))
        if plan["phase"] == "avoid" and before != "avoid":
            self.state["avoids"] += 1
        if plan["steer"] is not None:
            out = 0.4 * steer + 0.6 * plan["steer"]
            self._from_steer = out
        elif plan["phase"] == "pass":
            # just past a box: follow the lane at once (a turn right after the box is taken), but turn back toward
            # the box's side only gently, in case it is still beside the car
            if plan.get("box_side") == "right":
                out = min(lane, PASS_TOWARD_BOX)
            elif plan.get("box_side") == "left":
                out = max(lane, -PASS_TOWARD_BOX)
            else:
                out = lane
            self._from_steer = out
        elif plan["phase"] == "return":
            out = plan["blend"] * lane + (1 - plan["blend"]) * self._from_steer
        else:
            out = lane
        self.view = (show, plan, (x, y))
        self.state.update(phase=plan["phase"], side=plan["side"])
        return out, cfg.throttle * plan["throttle"] * (corner if plan["phase"] == "cruise" else 1.0), x, y


# ---------------------------------------------------------------------------------------------- drawing
PHASE_TEXT = {"cruise": "Following the lane", "avoid": "Avoiding: steering {side}", "pass": "Passing",
              "return": "Back to the lane"}


def draw_overlay(img, plan, lane_xy, geo, scale: float, settings: AvoidSettings | None = None,
                 detections=None, labels=None, guide=None, predicted=None):
    """Draw what the car sees and decides on a display copy of the 448 x 252 frame (scale = display / 448).

    plan: LearnedAvoider.step() output (or None); detections: raw detector output to draw without a plan;
    labels: the simulator's boxes [(box, kind)]; guide: normalized (u, v) of a good place to steer (Teach);
    predicted: (x, y) on the floor where the avoidance network would steer (Teach).
    """
    H, W = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    def label(text, org, color):
        (tw, th), _ = cv2.getTextSize(text, font, 0.5, 1)
        x, y = int(org[0]), int(max(th + 4, org[1]))
        cv2.rectangle(img, (x, y - th - 6), (x + tw + 8, y + 2), color, -1)
        cv2.putText(img, text, (x + 4, y - 3), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def to_px(fx, fy):
        p = geo.car_to_image(fx, fy)
        return None if p is None else (int(p[0] * W), int(p[1] * H))

    def target_dot(p, color):
        cv2.line(img, (W // 2, H), p, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.line(img, (W // 2, H), p, color, 2, cv2.LINE_AA)
        cv2.circle(img, p, 10, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, p, 8, color, -1, cv2.LINE_AA)

    for box, kind in labels or ():
        x1, y1, x2, y2 = (int(v * scale) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (89, 199, 52), 2, cv2.LINE_AA)
        label(kind, (x1, y1 - 2), (60, 160, 40))
    for d in detections or ():
        x1, y1, x2, y2 = (int(v * scale) for v in d["box"])
        color = LABEL_COLORS_BGR.get(d["kind"], (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label(f"{d['kind']} {d['score']:.2f}", (x1, y1 - 2), color)
    if lane_xy is not None:
        c = (int((lane_xy[0] / 2 + 0.5) * W), int((lane_xy[1] / 2 + 0.5) * H))
        cv2.line(img, (W // 2, H), c, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(img, (W // 2, H), c, (255, 122, 10), 1, cv2.LINE_AA)
        cv2.circle(img, c, 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, c, 6, (255, 122, 10), -1, cv2.LINE_AA)
    if guide is not None:
        g = (int(guide[0] * W), int(guide[1] * H))
        cv2.circle(img, g, 16, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(img, g, 16, (89, 199, 52), 2, cv2.LINE_AA)
    if predicted is not None:
        p = to_px(*predicted)
        if p:
            target_dot(p, (89, 199, 52))
    if plan is None:
        return img
    for o in plan["obstacles"]:
        x1, y1, x2, y2 = (int(v * scale) for v in o["box"])
        color = (10, 159, 255) if o["in_zone"] else (160, 160, 160)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label(f"{o['kind']} {o['score']:.2f} | {max(0.0, o['near']):.2f} m", (x1, y1 - 2), color)
    lf = plan["lane_floor"]
    s = settings or AvoidSettings()
    if lf is not None:  # lane edges where the lane model points
        for y_ in (lf[1] + s.lane_width / 2, lf[1] - s.lane_width / 2):
            p, q = to_px(lf[0], y_), to_px(lf[0] + 0.25, y_)
            if p and q:
                cv2.line(img, p, q, (255, 255, 255), 4, cv2.LINE_AA)
                cv2.line(img, p, q, (120, 120, 120), 2, cv2.LINE_AA)
    if plan["target"] is not None:
        p = to_px(*plan["target"])
        if p:
            target_dot(p, (89, 199, 52))
    text = PHASE_TEXT[plan["phase"]].format(side=plan["side"] or "")
    (tw, th), _ = cv2.getTextSize(text, font, 0.6, 1)
    cv2.rectangle(img, (W // 2 - tw // 2 - 12, 8), (W // 2 + tw // 2 + 12, 16 + th + 10), (30, 30, 30), -1)
    cv2.putText(img, text, (W // 2 - tw // 2, 16 + th), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img
