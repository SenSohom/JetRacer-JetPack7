"""Simulated CSI camera (IMX219 on the JetRacer), rendered from the F1TENTH occupancy map.

Every pixel is a ray from the camera: it hits the floor, a wall (the map's occupied cells,
extruded to `wall_height`), another car, or the room behind the walls. Ray casting runs in
PyTorch, on the GPU when there is one.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


@dataclass
class CameraConfig:
    width: int = 224
    height: int = 224
    hfov_deg: float = 140.0          # wide-angle IMX219 lens, 1280x720 capture
    sensor_aspect: float = 16 / 9    # captured 16:9, then squeezed to width x height like jetcam
    distortion: float = 0.3          # barrel distortion (0 = ideal pinhole)
    mount_x: float = 0.22            # metres forward of the rear axle
    mount_y: float = 0.0
    mount_z: float = 0.14            # metres above the floor
    pitch_deg: float = 20.0          # tilted down
    max_range: float = 30.0
    show_bumper: bool = True
    noise: float = 1.2               # sensor noise, std on the 0-255 scale (matches the real IMX219: still-frame difference ~1.8)
    blur: float = 0.6                # optical blur, pixels
    tint_bgr: tuple = (1.06, 0.93, 1.10)  # purple cast of the IMX219 without ISP tuning
    randomize: bool = True           # vary lighting, colours and textures (sim-to-real robustness)


@dataclass
class TrackStyle:
    wall_height: float = 0.30
    wall_color: tuple = (0.93, 0.93, 0.92)        # RGB, 0..1
    floor_color: tuple = (0.80, 0.79, 0.76)
    floor_texture: float = 0.10                   # terrazzo speckle strength
    tape_at_walls: bool = True                    # dark tape along the base of every wall
    tape_width: float = 0.05
    tape_color: tuple = (0.10, 0.10, 0.11)
    center_line: str = "none"                     # "none", "dashed" or "solid"
    center_line_width: float = 0.04
    center_line_color: tuple = (0.10, 0.10, 0.11)
    dash_length: float = 0.25
    glare: float = 0.5                            # reflections of ceiling lights on a shiny floor
    light_spacing: float = 2.5
    room_color: tuple = (0.70, 0.68, 0.64)
    car_colors: tuple = field(default_factory=lambda: ((0.75, 0.12, 0.10), (0.10, 0.25, 0.75), (0.10, 0.55, 0.20)))


def _smoothstep(edge0, edge1, x):
    t = ((x - edge0) / (edge1 - edge0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


class CameraRenderer:
    def __init__(self, track, camera: CameraConfig | None = None, style: TrackStyle | None = None,
                 device: str | None = None, seed: int = 0, car_length: float = 0.40,
                 car_width: float = 0.19, car_center_x: float = 0.14):
        self.cfg = camera or CameraConfig()
        self.style = style or TrackStyle()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)
        self.lock = threading.Lock()
        self.car_box = (car_length, car_width, 0.16, car_center_x)
        self._build_map(track)
        self._build_textures()
        self.appearance = dict(exposure=1.0, wb=(1.0, 1.0, 1.0), floor=self.style.floor_color,
                               wall=self.style.wall_color, tape=self.style.tape_color, glare=self.style.glare,
                               texture=self.style.floor_texture, tex_offset=(0.0, 0.0), light_offset=(0.0, 0.0),
                               noise=self.cfg.noise, blur=self.cfg.blur, pitch=self.cfg.pitch_deg,
                               room_phase=0.0, light_dir=(0.6, 0.8))
        self._build_rays()
        if self.cfg.randomize:
            self.randomize()

    # ------------------------------------------------------------------ setup
    def _t(self, a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)

    def _build_map(self, track) -> None:
        occ = np.asarray(track.occupancy_map)
        free = occ > 128
        self.res = float(track.spec.resolution)
        self.ox, self.oy = float(track.spec.origin[0]), float(track.spec.origin[1])
        self.map_h, self.map_w = free.shape
        self.edt_np = ndimage.distance_transform_edt(free) * self.res  # metres to the nearest wall
        self.edt = self._t(self.edt_np)
        self.edt_flat = self.edt.flatten()
        self.cl_dist = self.cl_s = None
        cl = getattr(track, "centerline", None)
        if cl is not None:
            ss = np.asarray(cl.ss, float)
            xs, ys = np.asarray(cl.xs, float), np.asarray(cl.ys, float)
            total = float(cl.s_frame_max)
            s_dense = np.arange(0.0, total, self.res / 3)
            loop_s = np.append(ss, total)
            x_d = np.interp(s_dense, loop_s, np.append(xs, xs[0]))
            y_d = np.interp(s_dense, loop_s, np.append(ys, ys[0]))
            col = np.clip(((x_d - self.ox) / self.res).astype(int), 0, self.map_w - 1)
            row = np.clip(((y_d - self.oy) / self.res).astype(int), 0, self.map_h - 1)
            mask = np.ones(free.shape, bool)
            mask[row, col] = False
            s_grid = np.zeros(free.shape, np.float32)
            s_grid[row, col] = s_dense
            dist, (ir, ic) = ndimage.distance_transform_edt(mask, return_indices=True)
            self.cl_dist = self._t(dist * self.res)
            self.cl_s = self._t(s_grid[ir, ic])

    def _build_textures(self) -> None:
        rng = np.random.default_rng(7)
        n = 512
        tex = np.zeros((n, n), np.float32)
        for sigma, weight in ((0.8, 0.5), (3.0, 0.3), (12.0, 0.4)):
            tex += weight * ndimage.gaussian_filter(rng.standard_normal((n, n)).astype(np.float32), sigma, mode="wrap") * sigma ** 0.5
        chips = rng.random((n, n)) > 0.996
        tex += ndimage.gaussian_filter(chips.astype(np.float32) * rng.choice([-6, 6], (n, n)), 1.2, mode="wrap") * 2
        tex = (tex - tex.mean()) / (tex.std() + 1e-6)
        self.floor_tex = self._t(np.clip(tex / 3, -1, 1))[None, None]
        wall_tex = ndimage.gaussian_filter(rng.standard_normal((256, 256)).astype(np.float32), 6, mode="wrap")
        self.wall_tex = self._t(wall_tex / (np.abs(wall_tex).max() + 1e-6))[None, None]

    def _ray_dirs(self, uu, vv, pitch=None):
        """Unnormalized ray directions (vehicle frame: x forward, y left, z up) through normalized image
        coordinates uu, vv in -1..1 (left/top = -1). Same lens model for every view size."""
        c = self.cfg
        xd, yd = uu * self._a, vv * self._b
        r2 = (xd / self._a) ** 2 + (yd / self._a) ** 2
        k = 1 + c.distortion * r2
        xu, yu = xd * k, yd * k
        th = math.radians(self.appearance["pitch"] if pitch is None else pitch)
        x, y, z = np.ones_like(xu), -xu, -yu
        xr = x * math.cos(th) + z * math.sin(th)
        zr = -x * math.sin(th) + z * math.cos(th)
        return xr, y, zr

    def _make_view(self, W, H):
        """Rays, bumper silhouette and vignette for a W x H picture of the same camera (same field of view)."""
        c = self.cfg
        u = (np.arange(W) + 0.5) / W * 2 - 1
        v = (np.arange(H) + 0.5) / H * 2 - 1
        uu, vv = np.meshgrid(u, v)
        xr, y, zr = self._ray_dirs(uu, vv)
        hl = np.sqrt(xr ** 2 + y ** 2)
        # front bumper silhouette at the bottom of the frame, as on the real car
        mask = np.zeros((H, W), np.float32)
        if c.show_bumper:
            cv2.ellipse(mask, (W // 2, int(H * 1.13)), (int(W * 0.36), int(H * 0.2)), 0, 0, 360, 1.0, -1)
            k = max(3, int(round(5 * W / c.width)) | 1)
            mask = cv2.GaussianBlur(mask, (k, k), 1.2 * W / c.width)
        yy, xx = np.mgrid[0:H, 0:W]
        rr = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        return dict(W=W, H=H, cx=self._t((xr / hl).ravel()), cy=self._t((y / hl).ravel()),
                    slope=self._t((zr / hl).ravel()), np=(xr / hl, y / hl, zr / hl), bumper=self._t(mask.ravel()),
                    bumper_np=mask, vignette=self._t((1 - 0.18 * rr).ravel()))

    def add_view(self, name: str, width: int, height: int) -> None:
        """An extra picture size rendered in the same pass as the main one, e.g. a sharper 16:9 frame for
        an object detector (the real camera captures 1280 x 720 before it is shrunk to 224 x 224)."""
        with self.lock:
            self._extra_views[name] = (int(width), int(height))
            self._build_rays()

    def _build_rays(self) -> None:
        c = self.cfg
        self._a = math.tan(math.radians(c.hfov_deg) / 2) / (1 + c.distortion)
        self._b = self._a / c.sensor_aspect
        if not hasattr(self, "_extra_views"):
            self._extra_views = {}
        self.views = {"main": self._make_view(c.width, c.height)}
        for name, (W, H) in self._extra_views.items():
            self.views[name] = self._make_view(W, H)
        self._ray_sets = {}
        main = self.views["main"]
        self.ray_cx, self.ray_cy, self.ray_slope = main["cx"], main["cy"], main["slope"]  # rise per horizontal metre
        self._ray_np = main["np"]
        self.bumper, self.vignette = main["bumper"], main["vignette"]

    def _rays_for(self, names):
        key = tuple(names)
        if key not in self._ray_sets:
            vs = [self.views[n] for n in key]
            self._ray_sets[key] = tuple(torch.cat([v[f] for v in vs]) for f in ("cx", "cy", "slope", "bumper", "vignette"))
        return self._ray_sets[key]

    def randomize(self) -> None:
        """New lighting, colours, textures and small camera-mount differences (domain randomization)."""
        r = self.rng
        s = self.style

        def jitter(rgb, amount):
            g = r.uniform(1 - amount, 1 + amount)
            return tuple(float(np.clip(ch * g * r.uniform(0.96, 1.04), 0, 1)) for ch in rgb)

        with self.lock:
            self.appearance.update(
                exposure=float(r.uniform(0.8, 1.2)),
                wb=tuple(float(x) for x in r.uniform(0.93, 1.07, 3)),
                floor=jitter(s.floor_color, 0.12), wall=jitter(s.wall_color, 0.06),
                tape=jitter(s.tape_color, 0.6), glare=float(s.glare * r.uniform(0.3, 1.5)),
                texture=float(s.floor_texture * r.uniform(0.5, 1.6)),
                tex_offset=tuple(float(x) for x in r.uniform(0, 10, 2)),
                light_offset=tuple(float(x) for x in r.uniform(0, s.light_spacing, 2)),
                noise=float(self.cfg.noise * r.uniform(0.6, 1.6)), blur=float(self.cfg.blur * r.uniform(0.6, 1.5)),
                pitch=float(self.cfg.pitch_deg + r.uniform(-2.0, 2.0)), room_phase=float(r.uniform(0, 2 * math.pi)),
                light_dir=tuple(np.array([r.uniform(-1, 1), r.uniform(-1, 1)]) / math.sqrt(2)),
            )
            self._build_rays()

    # ------------------------------------------------------------------ sampling helpers
    def _edt_nearest(self, x, y):
        col = ((x - self.ox) / self.res).floor().long()
        row = ((y - self.oy) / self.res).floor().long()
        inside = (col >= 0) & (col < self.map_w) & (row >= 0) & (row < self.map_h)
        idx = (row.clamp(0, self.map_h - 1) * self.map_w + col.clamp(0, self.map_w - 1))
        return torch.where(inside, self.edt_flat[idx], torch.zeros_like(x))

    def _bilinear(self, field_, x, y):
        gx = (x - self.ox) / (self.res * self.map_w) * 2 - 1
        gy = (y - self.oy) / (self.res * self.map_h) * 2 - 1
        grid = torch.stack([gx, gy], -1).view(1, 1, -1, 2)
        return F.grid_sample(field_[None, None], grid, align_corners=False, padding_mode="border").view(-1)

    def _tex(self, tex, x, y, period):
        gx = torch.remainder(x / period, 1.0) * 2 - 1
        gy = torch.remainder(y / period, 1.0) * 2 - 1
        grid = torch.stack([gx, gy], -1).view(1, 1, -1, 2)
        return F.grid_sample(tex, grid, align_corners=False, padding_mode="reflection").view(-1)

    # ------------------------------------------------------------------ rendering
    @torch.no_grad()
    def render(self, pose, others=(), obstacles=()) -> np.ndarray:
        """Camera image (H x W x 3, uint8, BGR like OpenCV/jetcam) for a car at pose (x, y, yaw)."""
        with self.lock:
            return self._render(pose, others, obstacles, ("main",), False)["main"]

    @torch.no_grad()
    def render_views(self, pose, others=(), obstacles=(), views=("main",), ids=False) -> dict:
        """Several picture sizes of the same moment in one pass: {name: BGR image}. With ids=True also
        {name + "_ids": H x W int16}, the obstacle seen in each pixel (index + 1, 0 = none): exact labels."""
        with self.lock:
            return self._render(pose, others, obstacles, tuple(views), ids)

    @staticmethod
    def _ray_box(X0, Y0, Z0, dx, dy, slope, bx, by, yaw, L, Wd, Hb):
        """Upright box on the floor (centre bx, by; L along yaw, Wd across, Hb tall): does each ray enter it,
        where (horizontal metres), through which face (1: front/back, 2: sides, 3: top), and the ray in box axes."""
        co, so = math.cos(yaw), math.sin(yaw)
        px, py = X0 - bx, Y0 - by
        lx0, ly0 = px * co + py * so, -px * so + py * co
        ldx, ldy = dx * co + dy * so, -dx * so + dy * co
        tmin = torch.full_like(slope, -1e9)
        tmax = torch.full_like(slope, 1e9)
        face = torch.zeros_like(slope)
        for o, dvec, lo, hi, fid in ((lx0, ldx, -L / 2, L / 2, 1), (ly0, ldy, -Wd / 2, Wd / 2, 2), (Z0, slope, 0.0, Hb, 3)):
            inv = 1.0 / torch.where(dvec.abs() < 1e-9, torch.full_like(dvec, 1e-9), dvec)
            t1 = (lo - o) * inv
            t2 = (hi - o) * inv
            near = torch.minimum(t1, t2)
            far = torch.maximum(t1, t2)
            face = torch.where(near > tmin, torch.full_like(face, fid), face)
            tmin = torch.maximum(tmin, near)
            tmax = torch.minimum(tmax, far)
        return (tmin <= tmax) & (tmin > 0), tmin, face, ldx, ldy

    @staticmethod
    def _ray_round(X0, Y0, Z0, dx, dy, slope, cx_, cy_, r0, r1, h):
        """Upright cylinder or cone frustum on the floor (radius r0 at the floor, r1 at the top, height h).
        Returns hit, distance (horizontal metres), hit height, offset of the hit point from the axis, top-cap hit."""
        a, b = X0 - cx_, Y0 - cy_
        k = (r0 - r1) / h
        c0 = r0 - k * Z0
        c1 = -k * slope
        A = 1.0 - c1 * c1
        B = 2 * (a * dx + b * dy) - 2 * c0 * c1
        C = a * a + b * b - c0 * c0
        disc = B * B - 4 * A * C
        ok = (disc >= 0) & (A > 1e-4)
        t = (-B - torch.sqrt(disc.clamp(min=0))) / (2 * A.clamp(min=1e-4))
        z = Z0 + t * slope
        side = ok & (t > 0) & (z >= 0) & (z <= h)
        inf = torch.full_like(slope, float("inf"))
        t_hit = torch.where(side, t, inf)
        cap = torch.zeros_like(side)
        if Z0 > h:  # a low object seen from above: its top
            tc = (h - Z0) / torch.where(slope < -1e-6, slope, torch.full_like(slope, -1e-6))
            cap = (~side) & (slope < -1e-6) & ((a + tc * dx) ** 2 + (b + tc * dy) ** 2 <= r1 * r1)
            t_hit = torch.where(cap, tc, t_hit)
        t_safe = torch.where(side | cap, t_hit, torch.zeros_like(t_hit))
        return side | cap, t_hit, Z0 + t_safe * slope, a + t_safe * dx, b + t_safe * dy, cap

    def _obstacles(self, obstacles, X0, Y0, Z0, dx, dy, slope, t_near):
        """Hit mask, distance, colour and obstacle index (1-based) of the nearest obstacle along each ray."""
        dev = self.device
        n = slope.shape[0]
        hit_any = torch.zeros(n, dtype=torch.bool, device=dev)
        rgb = torch.zeros(n, 3, device=dev)
        ids = torch.zeros(n, dtype=torch.int16, device=dev)
        ldx_, ldy_ = self.appearance["light_dir"]
        for idx, ob in obstacles:
            base = torch.tensor(ob.color, device=dev)
            if ob.kind == "box":
                hit, t, face, rdx, rdy = self._ray_box(X0, Y0, Z0, dx, dy, slope, ob.x, ob.y, ob.yaw,
                                                       ob.length, ob.width, ob.height)
                co, so = math.cos(ob.yaw), math.sin(ob.yaw)
                nlx = torch.where(face == 1, -torch.sign(rdx), torch.zeros_like(rdx))
                nly = torch.where(face == 2, -torch.sign(rdy), torch.zeros_like(rdy))
                lam = (nlx * co - nly * so) * ldx_ + (nlx * so + nly * co) * ldy_
                shade = torch.where(face == 3, torch.full_like(lam, 1.12), 0.74 + 0.2 * lam)
                col = base[None] * shade[:, None]
                # packing tape across the top
                hx = X0 + t.clamp(-50, 50) * dx - ob.x
                hy = Y0 + t.clamp(-50, 50) * dy - ob.y
                across = -hx * so + hy * co
                tape = (face == 3) & (across.abs() < ob.width * 0.12)
                col = torch.where(tape[:, None], col * 1.25 + 0.05, col)
            else:
                r1 = ob.width / 2 * (ob.top if ob.kind == "cone" else 1.0)
                hit, t, z, px, py, cap = self._ray_round(X0, Y0, Z0, dx, dy, slope, ob.x, ob.y, ob.width / 2, r1,
                                                         ob.height)
                nl = torch.sqrt(px * px + py * py).clamp(min=1e-6)
                lam = (px * ldx_ + py * ldy_) / nl
                shade = torch.where(cap, torch.full_like(lam, 1.1), 0.72 + 0.26 * lam + (0.08 if ob.kind == "cone" else 0.0))
                col = base[None] * shade[:, None]
                zf = z / ob.height
                if ob.kind == "cone":  # reflective white collar
                    band = (~cap) & (zf > 0.5) & (zf < 0.68)
                    col = torch.where(band[:, None], torch.full_like(col, 0.93) * shade[:, None], col)
                else:  # ribs of a plastic drum
                    rib = (~cap) & (((zf > 0.3) & (zf < 0.35)) | ((zf > 0.65) & (zf < 0.7)))
                    col = torch.where(rib[:, None], col * 0.72, col)
            hit = hit & (t < t_near)
            t_near = torch.where(hit, t, t_near)
            rgb = torch.where(hit[:, None], col, rgb)
            ids = torch.where(hit, torch.full_like(ids, idx + 1), ids)
            hit_any |= hit
        return hit_any, t_near, rgb, ids

    def _contact_shadow(self, obstacles, gx, gy, X0, Y0):
        """Darkening of the floor right around each obstacle (light from the ceiling is blocked there)."""
        f = torch.ones_like(gx)
        for ob in obstacles:
            if math.hypot(ob.x - X0, ob.y - Y0) > self.cfg.max_range:
                continue
            if ob.kind == "box":
                co, so = math.cos(ob.yaw), math.sin(ob.yaw)
                lx = (gx - ob.x) * co + (gy - ob.y) * so
                ly = -(gx - ob.x) * so + (gy - ob.y) * co
                qx, qy = lx.abs() - ob.length / 2, ly.abs() - ob.width / 2
                d = torch.sqrt(qx.clamp(min=0) ** 2 + qy.clamp(min=0) ** 2)
            else:
                d = (torch.sqrt((gx - ob.x) ** 2 + (gy - ob.y) ** 2) - ob.width / 2).clamp(min=0)
            f = f * (1 - 0.45 * torch.exp(-d / 0.03))
        return f

    def _render(self, pose, others, obstacles, views, want_ids) -> dict:
        c, s_, ap = self.cfg, self.style, self.appearance
        dev = self.device
        x, y, yaw = (float(v) for v in pose)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        X0 = x + c.mount_x * cy_ - c.mount_y * sy_
        Y0 = y + c.mount_x * sy_ + c.mount_y * cy_
        Z0 = c.mount_z
        ray_cx, ray_cy, slope, bumper_all, vignette_all = self._rays_for(views)
        dx = ray_cx * cy_ - ray_cy * sy_
        dy = ray_cx * sy_ + ray_cy * cy_
        # only obstacles that can show up: within range and not far behind the camera
        obstacles = [(i, ob) for i, ob in enumerate(obstacles)
                     if math.hypot(ob.x - X0, ob.y - Y0) < 8.0 and (ob.x - X0) * cy_ + (ob.y - Y0) * sy_ > -0.6]
        inf = torch.full_like(slope, float("inf"))
        t_ground = torch.where(slope < -1e-6, Z0 / (-slope).clamp(min=1e-9), inf)
        t_limit = torch.minimum(t_ground, torch.full_like(slope, c.max_range))

        # walls: sphere tracing through the distance field
        t = torch.zeros_like(slope)
        t_prev = torch.zeros_like(slope)
        active = torch.ones_like(slope, dtype=torch.bool)
        hit = torch.zeros_like(active)
        eps, min_step = self.res * 0.6, self.res * 1.2
        for i in range(96):
            d = self._edt_nearest(X0 + t * dx, Y0 + t * dy)
            newly = active & (d < eps)
            hit |= newly
            active &= ~newly
            t_prev = torch.where(active, t, t_prev)
            t = torch.where(active, t + d.clamp(min=min_step), t)
            active &= t < t_limit
            if i % 8 == 7 and not bool(active.any()):
                break
        # a ray that reached the floor may have stepped over the very bottom of a wall on the way
        surface = self.res * 0.5
        end = torch.minimum(t, t_limit)
        crossed = (~hit) & (self._bilinear(self.edt, X0 + end * dx, Y0 + end * dy) < surface)
        hit |= crossed
        t = torch.where(crossed, end, t)
        # refine each hit to sub-pixel accuracy: bisect where the smooth distance field crosses the wall surface
        lo, hi = t_prev, t
        for _ in range(6):
            mid = (lo + hi) / 2
            inside = self._bilinear(self.edt, X0 + mid * dx, Y0 + mid * dy) < surface
            hi = torch.where(inside, mid, hi)
            lo = torch.where(inside, lo, mid)
        t_wall = torch.where(hit, hi, inf)
        z_wall = Z0 + slope * t_wall
        wall_first = hit & (t_wall < t_ground)
        is_wall = wall_first & (z_wall <= s_.wall_height)
        is_ground = (~wall_first) & (t_ground <= c.max_range)
        t_near = torch.where(is_wall, t_wall, torch.where(is_ground, t_ground, inf))

        # other cars: boxes
        car_hit = torch.zeros_like(active)
        car_rgb = torch.zeros(slope.shape[0], 3, device=dev)
        L, Wd, Hc, cx_off = self.car_box
        for k, other in enumerate(others):
            ox_, oy_, oyaw = (float(v) for v in other)
            co, so = math.cos(oyaw), math.sin(oyaw)
            hit_c, tmin, face, _, _ = self._ray_box(X0, Y0, Z0, dx, dy, slope, ox_ + cx_off * co, oy_ + cx_off * so,
                                                    oyaw, L, Wd, Hc)
            hit_c = hit_c & (tmin < t_near)
            base = torch.tensor(s_.car_colors[k % len(s_.car_colors)], device=dev)
            shade = torch.where(face == 3, 1.15, torch.where(face == 1, 0.85, 0.65))
            car_rgb = torch.where(hit_c[:, None], base[None] * shade[:, None], car_rgb)
            car_hit |= hit_c
            t_near = torch.where(hit_c, tmin, t_near)
        # obstacles: cones, boxes, barrels
        obs_hit, t_near, obs_rgb, obs_ids = self._obstacles(obstacles, X0, Y0, Z0, dx, dy, slope, t_near)
        car_hit &= ~obs_hit
        is_wall &= ~(car_hit | obs_hit)
        is_ground &= ~(car_hit | obs_hit)

        img = torch.zeros(slope.shape[0], 3, device=dev)

        # floor
        gx = X0 + t_ground * dx
        gy = Y0 + t_ground * dy
        gx = torch.where(is_ground, gx, torch.zeros_like(gx))
        gy = torch.where(is_ground, gy, torch.zeros_like(gy))
        tox, toy = ap["tex_offset"]
        tex = 0.7 * self._tex(self.floor_tex, gx + tox, gy + toy, 1.3) + 0.3 * self._tex(self.floor_tex, gx * 0.21 + toy, gy * 0.21 + tox, 1.3)
        floor = torch.tensor(ap["floor"], device=dev)[None] * (1 + ap["texture"] * tex)[:, None]
        d_wall = self._bilinear(self.edt, gx, gy)
        pix = (t_ground * 0.004).clamp(min=self.res * 0.5)  # soften edges with distance
        if s_.tape_at_walls:
            a = 1 - _smoothstep(s_.tape_width - pix, s_.tape_width + pix, d_wall)
            floor = torch.lerp(floor, torch.tensor(ap["tape"], device=dev)[None].expand_as(floor), a[:, None])
        if s_.center_line != "none" and self.cl_dist is not None:
            dcl = self._bilinear(self.cl_dist, gx, gy)
            a = 1 - _smoothstep(s_.center_line_width / 2 - pix, s_.center_line_width / 2 + pix, dcl)
            if s_.center_line == "dashed":
                scl = self._bilinear(self.cl_s, gx, gy)
                a = a * (torch.remainder(scl, 2 * s_.dash_length) < s_.dash_length).float()
            floor = torch.lerp(floor, torch.tensor(s_.center_line_color, device=dev)[None].expand_as(floor), a[:, None])
        floor = floor * (1 - 0.25 * torch.exp(-d_wall / 0.07))[:, None]  # soft shadow at the base of walls
        if obstacles:
            floor = floor * self._contact_shadow([ob for _, ob in obstacles], gx, gy, X0, Y0)[:, None]
        if ap["glare"] > 0:
            ls = s_.light_spacing
            lox, loy = ap["light_offset"]
            lx = torch.round((gx - lox) / ls) * ls + lox
            ly = torch.round((gy - loy) / ls) * ls + loy
            l = torch.stack([lx - gx, ly - gy, torch.full_like(gx, 2.6)], -1)
            vw = torch.stack([X0 - gx, Y0 - gy, torch.full_like(gx, Z0)], -1)
            hvec = F.normalize(F.normalize(l, dim=-1) + F.normalize(vw, dim=-1), dim=-1)
            spec = hvec[:, 2].clamp(0, 1) ** 400 * ap["glare"]
            floor = floor + spec[:, None]
        img = torch.where(is_ground[:, None], floor, img)

        # walls
        hx = X0 + t_wall.clamp(max=c.max_range) * dx
        hy = Y0 + t_wall.clamp(max=c.max_range) * dy
        bx = hx - dx * self.res * 2
        by = hy - dy * self.res * 2
        e = self.res
        gxn = self._bilinear(self.edt, bx + e, by) - self._bilinear(self.edt, bx - e, by)
        gyn = self._bilinear(self.edt, bx, by + e) - self._bilinear(self.edt, bx, by - e)
        nlen = torch.sqrt(gxn ** 2 + gyn ** 2).clamp(min=1e-6)
        ldx_, ldy_ = ap["light_dir"]
        lam = (gxn * ldx_ + gyn * ldy_) / nlen
        zw = z_wall.clamp(0, s_.wall_height)
        shade = (0.78 + 0.22 * lam) * (1 - 0.28 * torch.exp(-zw / 0.05))
        wt = self._tex(self.wall_tex, hx + hy, zw * 3, 2.0)
        wall = torch.tensor(ap["wall"], device=dev)[None] * (shade * (1 + 0.03 * wt))[:, None]
        img = torch.where(is_wall[:, None], wall, img)

        # room behind the walls: far walls, doors/panels, ceiling
        is_bg = ~(is_wall | is_ground | car_hit)
        az = torch.atan2(dy, dx) + ap["room_phase"]
        elev = torch.atan(slope)
        panels = (torch.sin(az * 7) > 0.75).float() * 0.18 + (torch.sin(az * 23 + 1.0) > 0.92).float() * 0.1
        room = torch.tensor(s_.room_color, device=dev)[None] * (1 - panels)[:, None]
        ceiling = _smoothstep(0.62, 0.68, elev)[:, None]
        room = room * (1 - ceiling) + torch.tensor((0.80, 0.80, 0.78), device=dev)[None] * ceiling
        img = torch.where(is_bg[:, None], room, img)
        img = torch.where(car_hit[:, None], car_rgb, img)

        img = torch.where(obs_hit[:, None], obs_rgb, img)

        # bumper, exposure, white balance, vignette, tint (all views at once)
        bump = bumper_all[:, None]
        img = img * (1 - bump) + 0.10 * bump
        img = img * ap["exposure"] * torch.tensor(ap["wb"], device=dev)[None] * vignette_all[:, None]
        img = img.clamp(0, 1) ** (1 / 1.1)
        img = img[:, [2, 1, 0]] * torch.tensor(self.cfg.tint_bgr, device=dev)[None]  # RGB -> BGR
        # then each view on its own: optical blur (in its own pixels), sensor noise
        out, start = {}, 0
        for name in views:
            v = self.views[name]
            W, H = v["W"], v["H"]
            n = W * H
            part = img[start:start + n].T.reshape(1, 3, H, W)
            if ap["blur"] > 0.05:
                for axis, scale in ((3, W / c.width), (2, H / c.height)):
                    sig = ap["blur"] * scale
                    r = max(2, int(math.ceil(2.5 * sig)))
                    kk = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
                    g = torch.exp(-(kk ** 2) / (2 * sig ** 2))
                    g = g / g.sum()
                    if axis == 3:
                        part = F.conv2d(F.pad(part, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
                    else:
                        part = F.conv2d(F.pad(part, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
            part = part * 255 + torch.randn_like(part) * ap["noise"]
            out[name] = part.clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).contiguous().cpu().numpy()
            if want_ids:
                ids = torch.where(bumper_all[start:start + n] > 0.5, torch.zeros_like(obs_ids[start:start + n]),
                                  obs_ids[start:start + n])
                out[name + "_ids"] = ids.view(H, W).cpu().numpy()
            start += n
        return out

    # ------------------------------------------------------------------ geometry helpers
    def world_to_pixel(self, pose, points):
        """Image pixel (u, v) of floor points (N x 2, world metres) seen from pose; NaN when not visible."""
        c = self.cfg
        pts = np.atleast_2d(np.asarray(points, float))
        x, y, yaw = (float(v) for v in pose)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        X0 = x + c.mount_x * cy_ - c.mount_y * sy_
        Y0 = y + c.mount_x * sy_ + c.mount_y * cy_
        rx, ry, rz = pts[:, 0] - X0, pts[:, 1] - Y0, -c.mount_z * np.ones(len(pts))
        vx, vy = rx * cy_ + ry * sy_, -rx * sy_ + ry * cy_
        th = math.radians(self.appearance["pitch"])
        xc = vx * math.cos(th) - rz * math.sin(th)
        zc = vx * math.sin(th) + rz * math.cos(th)
        with np.errstate(divide="ignore", invalid="ignore"):
            xu, yu = -vy / xc, -zc / xc
            ru = np.hypot(xu / self._a, yu / self._a)
            rd = ru.copy()
            k = c.distortion
            for _ in range(20):  # solve rd * (1 + k rd^2) = ru
                rd = rd - (rd * (1 + k * rd ** 2) - ru) / (1 + 3 * k * rd ** 2)
            scale = np.where(ru > 1e-9, rd / ru, 1.0)
            u = (xu * scale / self._a + 1) / 2 * c.width
            v = (yu * scale / self._b + 1) / 2 * c.height
        ok = (xc > 0) & (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
        return np.where(ok[:, None], np.stack([u, v], -1), np.nan)

    def floor_point(self, un: float, vn: float, pitch=None):
        """Floor point seen at normalized image coordinates (0..1 across and down, any view size), in the
        car's frame: (metres forward of the rear axle, metres to the left). None at or above the horizon.
        This is what a calibrated camera gives on the real car: a box's bottom edge -> where it stands.
        pitch: the camera tilt (degrees) when the picture was taken, if not now."""
        c = self.cfg
        xr, y, zr = (float(a) for a in self._ray_dirs(np.array(un * 2 - 1.0), np.array(vn * 2 - 1.0), pitch))
        if zr >= -1e-9:
            return None
        lam = c.mount_z / -zr
        return c.mount_x + lam * xr, c.mount_y + lam * y

    def car_to_image(self, fx: float, fy: float, fz: float = 0.0, pitch=None):
        """Normalized image coordinates (0..1) of a point in the car's frame (forward of the rear axle, left,
        up), or None when it is behind the camera."""
        c = self.cfg
        vx, vy, rz = fx - c.mount_x, fy - c.mount_y, fz - c.mount_z
        th = math.radians(self.appearance["pitch"] if pitch is None else pitch)
        xc = vx * math.cos(th) - rz * math.sin(th)
        zc = vx * math.sin(th) + rz * math.cos(th)
        if xc <= 1e-6:
            return None
        xu, yu = -vy / xc, -zc / xc
        ru = math.hypot(xu / self._a, yu / self._a)
        rd = ru
        for _ in range(20):  # solve rd * (1 + k rd^2) = ru
            rd = rd - (rd * (1 + c.distortion * rd ** 2) - ru) / (1 + 3 * c.distortion * rd ** 2)
        scale = rd / ru if ru > 1e-9 else 1.0
        return (xu * scale / self._a + 1) / 2, (yu * scale / self._b + 1) / 2

    def pixel_to_world(self, pose, u, v):
        """Floor point (x, y) seen at image pixel (u, v), or None above the horizon."""
        c = self.cfg
        col = int(np.clip(u, 0, c.width - 1))
        row = int(np.clip(v, 0, c.height - 1))
        rcx, rcy, rsl = (a[row, col] for a in self._ray_np)
        if rsl >= -1e-6:
            return None
        x, y, yaw = (float(q) for q in pose)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        X0 = x + c.mount_x * cy_ - c.mount_y * sy_
        Y0 = y + c.mount_x * sy_ + c.mount_y * cy_
        tg = c.mount_z / -rsl
        dx, dy = rcx * cy_ - rcy * sy_, rcx * sy_ + rcy * cy_
        return X0 + tg * dx, Y0 + tg * dy
