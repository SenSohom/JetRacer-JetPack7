"""Built-in tracks, written in the standard F1TENTH map format (occupancy PNG + YAML + centerline CSV).

Any F1TENTH map works too: pass a race track name (e.g. "Spielberg", downloaded by the gym) or the
path to your own map's ``<name>`` (the folder must hold <name>_map.yaml, the image and
<name>_centerline.csv).
"""
from __future__ import annotations

import json
import math
import pathlib

import cv2
import numpy as np
from scipy import ndimage

TRACK_DIR = pathlib.Path(__file__).resolve().parent / "track_files"
FORMAT_VERSION = 2


def fillet(vertices, radius: float, step: float = 0.02) -> np.ndarray:
    """Closed polyline through `vertices` (counter-clockwise) with every corner rounded by `radius`.

    Starts at the middle of the first edge, so the default start pose is on a straight.
    """
    v = np.asarray(vertices, dtype=float)
    n = len(v)
    pieces = []
    for i in range(n):
        p_prev, p, p_next = v[i - 1], v[i], v[(i + 1) % n]
        a = (p - p_prev) / np.linalg.norm(p - p_prev)
        b = (p_next - p) / np.linalg.norm(p_next - p)
        turn = math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)  # + left, - right
        d = radius * math.tan(abs(turn) / 2)
        start, end = p - a * d, p + b * d
        normal = np.array([-a[1], a[0]]) * (1 if turn > 0 else -1)
        center = start + normal * radius
        ang0 = math.atan2(start[1] - center[1], start[0] - center[0])
        k = max(2, int(abs(turn) * radius / step))
        arc = [center + radius * np.array([math.cos(ang0 + turn * t), math.sin(ang0 + turn * t)])
               for t in np.linspace(0, 1, k)]
        pieces.append((start, np.array(arc), end))
    pts = []
    for i in range(n):
        _, arc, end = pieces[i]
        nxt_start = pieces[(i + 1) % n][0]
        pts.extend(arc)
        seg = np.linalg.norm(nxt_start - end)
        m = max(1, int(seg / step))
        pts.extend(end + (nxt_start - end) * t for t in np.linspace(0, 1, m, endpoint=False)[1:])
    pts = np.array(pts)
    # start in the middle of the first straight (edge v0 -> v1)
    mid = (v[0] + v[1]) / 2
    start = int(np.argmin(np.linalg.norm(pts - mid, axis=1)))
    return np.roll(pts, -start, axis=0)


def write_track(name: str, centerline: np.ndarray, lane_width: float, outer_box: bool = False,
                resolution: float = 0.02, margin: float = 0.6, out_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Write F1TENTH map files for a closed centerline. Walls run along both lane edges.

    outer_box=True makes the outside wall a plain rectangle (like boxes or walls in a room)
    instead of following the lane.
    """
    out = pathlib.Path(out_dir or TRACK_DIR / name)
    out.mkdir(parents=True, exist_ok=True)
    half = lane_width / 2
    lo = centerline.min(axis=0) - half - margin
    hi = centerline.max(axis=0) + half + margin
    w, h = (np.ceil((hi - lo) / resolution)).astype(int)

    def to_px(p):
        return np.round((p - lo) / resolution).astype(int)  # (col, row) with row = y (y-up)

    # distance from every map cell to the centerline
    dense = []
    for p, q in zip(centerline, np.roll(centerline, -1, axis=0)):
        m = max(2, int(np.linalg.norm(q - p) / (resolution / 3)))
        dense.append(p + (q - p) * np.linspace(0, 1, m, endpoint=False)[:, None])
    dense = np.concatenate(dense)
    line = np.ones((h, w), bool)
    px = to_px(dense)
    line[px[:, 1].clip(0, h - 1), px[:, 0].clip(0, w - 1)] = False
    dist = ndimage.distance_transform_edt(line) * resolution

    free = dist <= half
    if outer_box:
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [to_px(centerline).astype(np.int32)], 1)
        box = np.zeros((h, w), bool)
        b_lo, b_hi = to_px(centerline.min(axis=0) - half), to_px(centerline.max(axis=0) + half)
        box[b_lo[1]:b_hi[1] + 1, b_lo[0]:b_hi[0] + 1] = True
        free = box & ~((inside > 0) & (dist > half))

    image = np.where(free, 255, 0).astype(np.uint8)
    cv2.imwrite(str(out / f"{name}.png"), np.flipud(image))  # map images are stored top row = max y
    (out / f"{name}_map.yaml").write_text(
        f"image: {name}.png\nresolution: {resolution}\norigin: [{lo[0]:.4f}, {lo[1]:.4f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )
    # centerline every ~10 cm (the gym fits a spline through it)
    keep = [0]
    for i in range(1, len(centerline)):
        if np.linalg.norm(centerline[i] - centerline[keep[-1]]) >= 0.1:
            keep.append(i)
    cl = centerline[keep]
    rows = "\n".join(f"{x:.4f},{y:.4f},{half:.4f},{half:.4f}" for x, y in cl)
    (out / f"{name}_centerline.csv").write_text("# x_m,y_m,w_tr_right_m,w_tr_left_m\n" + rows + "\n")
    (out / "track.json").write_text(json.dumps({"lane_width": lane_width, "format": FORMAT_VERSION}))
    return out / name


def _order_loop(skeleton: np.ndarray) -> np.ndarray:
    """Walk a one-pixel-wide closed skeleton and return its pixels (row, col) in order."""
    sk = skeleton.copy()
    kernel = np.ones((3, 3), int)
    while True:  # prune spurs: repeatedly remove end points
        nbrs = ndimage.convolve(sk.astype(int), kernel, mode="constant") - sk
        ends = sk & (nbrs <= 1)
        if not ends.any():
            break
        sk &= ~ends
    lab, n = ndimage.label(sk, structure=np.ones((3, 3)))
    if n == 0:
        raise ValueError("no closed loop found in the lane: is the track closed?")
    sizes = ndimage.sum(sk, lab, range(1, n + 1))
    sk = lab == (int(np.argmax(sizes)) + 1)
    pts = set(zip(*np.nonzero(sk)))
    start = min(pts)
    path, visited = [start], {start}
    direction = None
    while True:
        r, c = path[-1]
        cand = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and (r + dr, c + dc) in pts and (r + dr, c + dc) not in visited]
        if not cand:
            break
        if direction is None or len(cand) == 1:
            nxt = min(cand, key=lambda p: abs(p[0] - r) + abs(p[1] - c))  # prefer 4-neighbours
        else:  # keep going the same way
            nxt = max(cand, key=lambda p: (p[0] - r) * direction[0] + (p[1] - c) * direction[1]
                      - 0.1 * (abs(p[0] - r) + abs(p[1] - c)))
        direction = (nxt[0] - r, nxt[1] - c)
        path.append(nxt)
        visited.add(nxt)
    path = np.array(path, float)
    if np.hypot(*(path[-1] - path[0])) > 3 or len(path) < 0.8 * len(pts):
        raise ValueError("could not trace the centerline as one closed loop")
    return path


def import_map(name: str, yaml_path: str | pathlib.Path, scale: float = 1.0, reverse: bool = False,
               resolution: float = 0.02, min_blob_m2: float = 0.5, out_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Turn an F1TENTH/ROS map (YAML + image of walls) into a simulator track with a computed centerline.

    - Small isolated dark blobs (grid dots, specks) under `min_blob_m2` are removed.
    - The lane is the largest free region not touching the image border; everything else becomes solid.
    - `scale` resizes the track (0.5 = half size). The centerline runs counter-clockwise unless `reverse`.
    """
    import yaml as _yaml

    yaml_path = pathlib.Path(yaml_path)
    spec = _yaml.safe_load(yaml_path.read_text())
    img = cv2.imread(str(yaml_path.parent / spec["image"]), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(yaml_path.parent / spec["image"])
    occ_prob = (img.astype(float) / 255.0) if spec.get("negate", 0) else (255.0 - img) / 255.0
    res0 = float(spec["resolution"])
    dark = occ_prob > float(spec.get("occupied_thresh", 0.65))
    # small thick blobs sitting on wall lines (e.g. grid markers): remove them but keep the thin wall line
    from skimage.morphology import disk, skeletonize
    r = max(2, int(round(0.15 / res0)))
    thick = ndimage.binary_opening(dark, structure=disk(r))
    tl, tn = ndimage.label(thick)
    t_areas = ndimage.sum(thick, tl, range(1, tn + 1)) * res0 ** 2
    dots = ndimage.binary_dilation(np.isin(tl, [i + 1 for i, a in enumerate(t_areas) if a < min_blob_m2]), iterations=2)
    if dots.any():
        line = ndimage.binary_dilation(skeletonize(dark) & dots, iterations=1)
        dark = (dark & ~dots) | line
    lab, n = ndimage.label(dark, structure=np.ones((3, 3)))
    areas = ndimage.sum(dark, lab, range(1, n + 1)) * res0 ** 2
    for i, a in enumerate(areas):
        if a < min_blob_m2:
            dark[lab == i + 1] = False
    free = ~dark
    flab, fn = ndimage.label(free)
    border = set(np.unique(np.concatenate([flab[0], flab[-1], flab[:, 0], flab[:, -1]]))) - {0}
    sizes = ndimage.sum(free, flab, range(1, fn + 1))
    inner = [(s, i + 1) for i, s in enumerate(sizes) if (i + 1) not in border]
    if not inner:
        raise ValueError("no enclosed lane found (walls must form a closed track)")
    lane = flab == max(inner)[1]

    # resample to the simulator's resolution, smoothing the pixel steps of the walls
    factor = res0 * scale / resolution
    h, w = (int(round(d * factor)) for d in lane.shape)
    soft = cv2.resize(lane.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    soft = cv2.GaussianBlur(soft, (0, 0), max(0.5, factor * 0.6))
    lane = soft > 0.5
    lane = ndimage.binary_opening(lane, iterations=1)
    lab2, n2 = ndimage.label(lane)
    lane = lab2 == (np.argmax(ndimage.sum(lane, lab2, range(1, n2 + 1))) + 1)

    # centerline = skeleton of the lane, ordered, smoothed and resampled every 10 cm
    from skimage.morphology import skeletonize
    path = _order_loop(skeletonize(lane))
    ox, oy = (float(v) * scale for v in spec["origin"][:2])
    xy = np.stack([ox + (path[:, 1] + 0.5) * resolution, oy + (h - path[:, 0] - 0.5) * resolution], 1)
    k = max(3, int(0.6 / resolution)) | 1  # ~0.6 m moving average, circular
    pad = np.concatenate([xy[-k:], xy, xy[:k]])
    kern = np.ones(k) / k
    xy = np.stack([np.convolve(pad[:, j], kern, mode="same")[k:-k] for j in range(2)], 1)
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    if (area < 0) != reverse:
        xy = xy[::-1]
    seg = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    s_new = np.arange(0, total, 0.1)
    loop = np.vstack([xy, xy[:1]])
    xy = np.stack([np.interp(s_new, s, loop[:, 0]), np.interp(s_new, s, loop[:, 1])], 1)

    # start on the straightest stretch (smallest heading change over ~3 m)
    heading = np.unwrap(np.arctan2(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T[::-1]))
    turn = np.abs(np.diff(np.concatenate([heading, heading[:1] + (heading[-1] - heading[0]) + (heading[1] - heading[0])])))
    win = max(5, int(3.0 / 0.1))
    score = np.convolve(np.concatenate([turn, turn[:win]]), np.ones(win), mode="valid")[: len(turn)]
    xy = np.roll(xy, -(int(np.argmin(score)) + win // 2), axis=0)

    edt = ndimage.distance_transform_edt(lane) * resolution
    out = pathlib.Path(out_dir or TRACK_DIR / name)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{name}.png"), np.where(lane, 255, 0).astype(np.uint8))  # already top row = max y
    (out / f"{name}_map.yaml").write_text(
        f"image: {name}.png\nresolution: {resolution}\norigin: [{ox:.4f}, {oy:.4f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    cols = ((xy[:, 0] - ox) / resolution - 0.5).round().astype(int).clip(0, w - 1)
    rows = (h - (xy[:, 1] - oy) / resolution - 0.5).round().astype(int).clip(0, h - 1)
    half = edt[rows, cols]
    rows_txt = "\n".join(f"{x:.4f},{y:.4f},{hw:.4f},{hw:.4f}" for (x, y), hw in zip(xy, half))
    (out / f"{name}_centerline.csv").write_text("# x_m,y_m,w_tr_right_m,w_tr_left_m\n" + rows_txt + "\n")
    (out / "track.json").write_text(json.dumps({
        "lane_width": float(2 * np.median(half)), "min_lane_width": float(2 * half.min()), "format": FORMAT_VERSION,
        "source": str(yaml_path.name), "scale": scale, "lap_length": float(total)}))
    return out / name


def _rectangle():
    # 5.0 x 3.6 m room-style circuit: square outer walls, rounded island, 0.8 m lane
    return fillet([(0, 0), (4.2, 0), (4.2, 2.8), (0, 2.8)], radius=0.8), 0.8, True


def _oval():
    return fillet([(0, 0), (4.6, 0), (4.6, 2.6), (0, 2.6)], radius=1.3), 0.8, False


def _l_shape():
    # counter-clockwise L: five left turns and one right turn
    verts = [(0, 0), (4.6, 0), (4.6, 2.0), (2.4, 2.0), (2.4, 4.0), (0, 4.0)]
    return fillet(verts, radius=0.8), 0.8, False


BUILTIN_TRACKS = {"rectangle": _rectangle, "oval": _oval, "l_shape": _l_shape}

# real race maps, converted on first use with import_map (path relative to the repository)
REPO = pathlib.Path(__file__).resolve().parent.parent
IMPORTED_TRACKS = {
    "iros2026": dict(yaml_path=REPO / "third_party" / "maps_src" / "IROS2026" / "IROS2026.yaml", scale=1.0),
}
TRACK_NAMES = list(IMPORTED_TRACKS) + list(BUILTIN_TRACKS)
DEFAULT_TRACK = "iros2026"  # what the app and notebooks open with
TRACK_LABELS = {"rectangle": "Rectangle", "oval": "Oval", "l_shape": "L‑shape", "iros2026": "IROS 2026 (race track)"}


def resolve(track: str) -> str:
    """Map a track name or path to what the F1TENTH gym loads (a name or a path without extension)."""
    if track in IMPORTED_TRACKS:
        meta = TRACK_DIR / track / "track.json"
        if not meta.exists() or json.loads(meta.read_text()).get("format") != FORMAT_VERSION:
            import_map(track, **IMPORTED_TRACKS[track])
        return str(TRACK_DIR / track / track)
    if track in BUILTIN_TRACKS:
        meta = TRACK_DIR / track / "track.json"
        if not meta.exists() or json.loads(meta.read_text()).get("format") != FORMAT_VERSION:
            centerline, lane, box = BUILTIN_TRACKS[track]()
            write_track(track, centerline, lane, outer_box=box)
        return str(TRACK_DIR / track / track)
    p = pathlib.Path(track)
    if p.suffix in (".yaml", ".png", ".pgm", ".csv"):
        stem = p.stem.removesuffix("_map").removesuffix("_centerline")
        return str(p.parent / stem)
    return track  # an official F1TENTH track name, downloaded by the gym


def lane_half_width(track_path: str) -> float | None:
    meta = pathlib.Path(track_path).parent / "track.json"
    if meta.exists():
        return json.loads(meta.read_text())["lane_width"] / 2
    return None
