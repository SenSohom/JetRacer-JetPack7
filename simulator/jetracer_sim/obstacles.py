"""Obstacles for the object-detection challenge: cones, boxes and barrels at random spots on the track.

Three patterns, each placed across the middle of the lane, so a car that only follows the lane (the
road-following model, trained on the empty track) drives into it:
    single   one obstacle near the lane centre; at least one side has room to drive past
    gap      a row of obstacles across the road with one gap, on a random side, wide enough for the car
    chicane  two rows 2.5-3.5 m apart with their gaps on opposite sides: dodge one way, then the other
In bends, singles move toward the inside (where lane followers cut the corner) and gaps go to the outside.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

KINDS = {  # sizes in metres, colours RGB 0..1
    "cone": dict(label="Cone", color=(0.98, 0.40, 0.06), width=(0.15, 0.19), height=(0.20, 0.26), top=0.18),
    "box": dict(label="Box", color=(0.66, 0.48, 0.30), width=(0.14, 0.22), length=(0.16, 0.26), height=(0.12, 0.22)),
    "barrel": dict(label="Barrel", color=(0.12, 0.36, 0.82), width=(0.15, 0.20), height=(0.18, 0.25)),
}
CLASSES = list(KINDS)            # the detector's class k + 1 (0 is background)
PATTERNS = {"single": "Single", "gap": "Gap", "chicane": "Chicane"}
LABEL_COLORS_BGR = {"cone": (20, 120, 255), "box": (60, 120, 170), "barrel": (220, 110, 30)}


@dataclass
class Obstacle:
    kind: str
    x: float
    y: float
    yaw: float
    s: float           # distance along the centreline
    offset: float      # metres left of the centreline
    width: float       # diameter (cone, barrel) or width (box)
    length: float      # box length along yaw (= width for round obstacles)
    height: float
    color: tuple
    top: float = 1.0   # cone: top radius / bottom radius
    group: int = 0     # obstacles of one single / gap / chicane share a group

    def as_dict(self) -> dict:
        return asdict(self)

    def across(self, lane_yaw: float) -> float:
        """Half the obstacle's extent across a lane heading lane_yaw."""
        if self.kind != "box":
            return self.width / 2
        a = self.yaw - lane_yaw
        return 0.5 * (abs(self.length * math.sin(a)) + abs(self.width * math.cos(a)))


def rect_sdf(px, py, cx, cy, yaw, half_l, half_w):
    """Signed distance from points to an oriented rectangle (negative inside)."""
    c, s = math.cos(yaw), math.sin(yaw)
    lx = (px - cx) * c + (py - cy) * s
    ly = -(px - cx) * s + (py - cy) * c
    qx, qy = np.abs(lx) - half_l, np.abs(ly) - half_w
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    return outside + np.minimum(np.maximum(qx, qy), 0)


def gap_to_car(ob: Obstacle, car_rect, outline_xy) -> float:
    """Smallest gap (m) between an obstacle and a car body; negative = overlapping.
    car_rect = (cx, cy, yaw, half_l, half_w); outline_xy = points on the car's outline (world)."""
    cx, cy, cyaw, hl, hw = car_rect
    if ob.kind != "box":
        return float(rect_sdf(np.array([ob.x]), np.array([ob.y]), cx, cy, cyaw, hl, hw)[0]) - ob.width / 2
    px, py = outline_xy
    g1 = rect_sdf(px, py, ob.x, ob.y, ob.yaw, ob.length / 2, ob.width / 2).min()
    c, s = math.cos(ob.yaw), math.sin(ob.yaw)
    pts = [(a * ob.length / 2, b * ob.width / 2) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    qx = np.array([ob.x + lx * c - ly * s for lx, ly in pts])
    qy = np.array([ob.y + lx * s + ly * c for lx, ly in pts])
    g2 = rect_sdf(qx, qy, cx, cy, cyaw, hl, hw).min()
    return float(min(g1, g2))


def _curvature(world, s: float, before: float, after: float):
    """Largest |curvature| from `before` m before s to `after` m after it, and the turn direction at s (+ = left)."""
    cl = world.track.centerline
    ss, ks = np.asarray(cl.ss, float), np.asarray(cl.ks, float)
    lap = world.lap_length
    d = (ss - s + lap / 2) % lap - lap / 2      # signed distance along the lap, + = after s
    win = ks[(d >= -before) & (d <= after)]
    k_here = ks[np.argmin(np.abs(d))]
    return (float(np.abs(win).max()) if win.size else 0.0), float(k_here)


def _make(world, rng, kind, s, offset, yaw_rel=None, width=None):
    spec = KINDS[kind]
    width = float(width if width is not None else rng.uniform(*spec["width"]))
    length = float(rng.uniform(*spec["length"])) if kind == "box" else width
    height = float(rng.uniform(*spec["height"]))
    _, _, lane_yaw = world.frenet_to_pose(s, 0.0, 0.0)
    if yaw_rel is None:
        yaw_rel = rng.uniform(-math.pi, math.pi) if kind == "box" else 0.0
    jitter = rng.uniform(0.85, 1.12) * rng.uniform(0.95, 1.05, 3)
    color = tuple(float(np.clip(ch * j, 0, 1)) for ch, j in zip(spec["color"], jitter))
    ob = Obstacle(kind, 0.0, 0.0, float(lane_yaw + yaw_rel), s, offset, width, length, height, color, spec.get("top", 1.0))
    return ob, lane_yaw


def _put(world, ob):
    ob.x, ob.y, _ = (float(v) for v in world.frenet_to_pose(ob.s, ob.offset, 0.0))
    return ob


def _single(world, rng, s, kinds, turn, margin):
    """One obstacle across the lane centre (toward the inside of a bend)."""
    car_w = world.params.width
    ob, lane_yaw = _make(world, rng, str(rng.choice(kinds)), s, 0.0)
    r = ob.across(lane_yaw)
    max_off = max(0.0, min(0.08, car_w / 2 + r - 0.10))   # a car up to 10 cm off the centre still hits it
    inside = float(np.sign(turn)) * min(0.12, 0.15 * abs(turn) / 0.8)
    ob.offset = float(inside + rng.uniform(-max_off, max_off))
    half = world.half_width_at(s)
    left_room, right_room = half - (ob.offset + r), half + (ob.offset - r)
    if max(left_room, right_room) < car_w + 2 * margin or min(left_room, right_room) < 0.02:
        return None
    return [_put(world, ob)]


def _row(world, rng, s, kinds, gap_side, margin, reach: float = 0.25):
    """Obstacles side by side across the road from the gap to the far wall; gaps between them (and to the
    far wall) are too narrow for the car. gap_side: +1 = gap on the left, -1 = on the right."""
    car_w = world.params.width
    half = world.half_width_at(s)
    g = gap_side
    need = car_w + 2 * margin
    lo, hi = -0.05, min(reach, half - need - 0.02)  # how far the row reaches past the centre into the gap side
    if hi < lo:
        return None
    edge = g * float(rng.uniform(lo, hi))            # the row's edge on the gap side
    obs = []
    for _ in range(8):
        kind = str(rng.choice(kinds))
        room = half + g * edge - 0.02                 # from this edge to the far wall
        ob, lane_yaw = _make(world, rng, kind, s + float(rng.uniform(-0.05, 0.05)), 0.0,
                             yaw_rel=float(rng.choice([0.0, math.pi / 2]) + rng.uniform(-0.15, 0.15)))
        r = ob.across(lane_yaw)
        if 2 * r > room:                              # squeeze a smaller one in, or stop if even that won't fit
            if room < 0.11:
                break
            ob, lane_yaw = _make(world, rng, kind if kind != "box" else "cone", ob.s, 0.0, width=room - 0.005)
            r = ob.across(lane_yaw)
        ob.offset = edge - g * r
        obs.append(_put(world, ob))
        far = ob.offset - g * r                       # the row's edge toward the far wall
        left = half + g * far                         # space between it and the far wall
        if left < car_w - 0.03:
            return obs
        hi_gap = min(car_w - 0.07, left - 0.15)          # too narrow for the car, and room left for one more
        lo_gap = min(0.03, max(0.0, hi_gap))
        edge = far - g * float(rng.uniform(lo_gap, max(lo_gap, hi_gap)))
    return None


def _pattern(world, rng, pattern, s, kinds, turn, margin):
    """(obstacles, span along the track) or None if it doesn't fit here."""
    in_bend = abs(turn) > 0.3
    if pattern == "single":
        obs = _single(world, rng, s, kinds, turn, margin)
        return (obs, 0.0) if obs else None
    if pattern == "gap":
        side = -float(np.sign(turn)) if in_bend else float(rng.choice([-1.0, 1.0]))  # gap on the outside of a bend
        obs = _row(world, rng, s, kinds, side, margin)
        return (obs, 0.0) if obs else None
    if pattern == "chicane":
        d = float(rng.uniform(2.5, 3.5))   # rows close to the centre: the swing from one gap to the other is doable
        side = float(rng.choice([-1.0, 1.0]))
        a = _row(world, rng, s, kinds, side, margin, reach=0.10)
        b = _row(world, rng, s + d, kinds, -side, margin, reach=0.10)
        return (a + b, d) if a and b else None
    raise ValueError(pattern)


def random_layout(world, count: int, kinds=None, rng=None, keep_clear=None, min_gap: float = 2.5,
                  margin: float = 0.07, patterns=None, bends: bool = True) -> list[Obstacle]:
    """Up to `count` obstacle spots (each a single, a gap row or a chicane) at random places along the lap.

    keep_clear = (s, behind, ahead): nothing from `behind` metres behind s to `ahead` metres in front (the car).
    bends=False keeps them on straights. Obstacles of one spot share Obstacle.group.
    """
    rng = rng or np.random.default_rng()
    kinds = [k for k in (kinds or CLASSES) if k in KINDS] or CLASSES
    patterns = [p for p in (patterns or PATTERNS) if p in PATTERNS] or list(PATTERNS)
    lap = world.lap_length
    # spread out: time for the car to settle back on the lane centre before the next one
    min_gap = max(min_gap, 0.4 * lap / max(1, count))
    spans: list[tuple[float, float]] = []
    placed: list[Obstacle] = []
    for _ in range(6000):
        if len(spans) >= count:
            break
        s = float(rng.uniform(0, lap))
        pattern = str(rng.choice(patterns))
        length = 3.5 if pattern == "chicane" else 0.0
        if keep_clear is not None:
            s0, behind, ahead = keep_clear
            if (s - s0) % lap < ahead or (s + length - s0) % lap > lap - behind:
                continue
        def apart(a, b):  # free distance between [s, s + length] and the spot [a, b] around the lap
            d = (a - s) % lap
            return min(d - length, (lap - d) - (b - a) % lap)
        if any(apart(a, b) < min_gap for a, b in spans):
            continue
        k_max, turn = _curvature(world, s, 1.0, length + 0.7)
        if k_max > (0.8 if bends else 0.3):        # tight corners: no room to swerve with the car's turning circle
            continue
        got = _pattern(world, rng, pattern, s, kinds, turn if bends else 0.0, margin)
        if got is None:
            continue
        obs, span = got
        for ob in obs:
            ob.group = len(spans)
            ob.s %= lap
        spans.append((s % lap, (s + span) % lap))
        placed.extend(obs)
    return sorted(placed, key=lambda o: o.s)


def max_count(world, min_gap: float = 2.5) -> int:
    return max(1, min(30, int(world.lap_length // min_gap) - 1))


def default_count(world) -> int:
    return 3 if world.lap_length < 30 else min(12, int(world.lap_length // 15))
