"""Camera geometry for the obstacle step: where on the floor a pixel is, and where a floor point appears.

The floor is flat, so a detected box's bottom edge tells how far away it stands. That needs the camera's tilt
and height, which the students set once in Obstacles > Setup (a box 1 m in front of the bumper, then move the
tilt until the 1 m line touches its bottom). The lens model is the simulator's: a pinhole with radial
distortion. Coordinates: car frame, x forward of the rear axle, y to the left, in metres; image coordinates
normalized to 0..1 across and down (any view size, all views are the full 16:9 frame).
"""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import asdict, dataclass, fields

import numpy as np

WHEELBASE = 0.257          # Tamiya TT-02
MAX_STEER_ANGLE = 0.42     # rad, wheels at full lock
FRONT = 0.34               # front bumper, metres forward of the rear axle
MOUNT_X = 0.22             # camera, metres forward of the rear axle
SENSOR_ASPECT = 16 / 9

LENSES = {  # horizontal field of view of the 16:9 frame and barrel distortion
    "usb": dict(hfov=52.0, distortion=0.02, pitch=12.0),   # Logitech Brio 105 (58 degrees diagonal)
    "csi": dict(hfov=140.0, distortion=0.3, pitch=20.0),   # IMX219 with the JetRacer's wide-angle lens
    "sim": dict(hfov=140.0, distortion=0.3, pitch=20.0),   # start_car.py --sim: the simulator's camera is that lens
}


@dataclass
class CameraSetup:
    pitch: float = 20.0        # degrees, tilted down
    height: float = 0.14       # metres above the floor
    hfov: float = 52.0
    distortion: float = 0.02

    RANGES = {"pitch": (0.0, 60.0), "height": (0.05, 0.40), "hfov": (30.0, 170.0), "distortion": (0.0, 0.6)}

    def update(self, values: dict) -> "CameraSetup":
        for f in fields(self):
            if f.name in values:
                lo, hi = self.RANGES[f.name]
                setattr(self, f.name, float(min(hi, max(lo, float(values[f.name])))))
        return self

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class CameraGeometry:
    """floor_point(u, v) -> (x, y) on the floor; car_to_image(x, y) -> (u, v). Same interface as the
    simulator's renderer, so the avoidance code works unchanged."""

    def __init__(self, setup: CameraSetup, path: str | pathlib.Path | None = None):
        self.setup = setup
        self.path = pathlib.Path(path) if path else None

    @classmethod
    def load(cls, path, kind: str = "usb") -> "CameraGeometry":
        setup = CameraSetup(**LENSES.get(kind, LENSES["usb"]))
        path = pathlib.Path(path)
        if path.exists():
            try:
                setup.update(json.loads(path.read_text()))
            except (ValueError, OSError):
                pass
        return cls(setup, path)

    def save(self):
        if self.path is not None:
            self.path.write_text(json.dumps(self.setup.as_dict(), indent=1))

    def update(self, values: dict):
        self.setup.update(values)
        self.save()

    # lens: normalized image coordinates (-1..1) <-> undistorted ray slopes
    @property
    def _a(self):
        return math.tan(math.radians(self.setup.hfov) / 2) / (1 + self.setup.distortion)

    @property
    def _b(self):
        return self._a / SENSOR_ASPECT

    def _ray(self, uu: float, vv: float, pitch=None):
        a, b, k = self._a, self._b, self.setup.distortion
        xd, yd = uu * a, vv * b
        r2 = (xd / a) ** 2 + (yd / a) ** 2
        xu, yu = xd * (1 + k * r2), yd * (1 + k * r2)
        th = math.radians(self.setup.pitch if pitch is None else pitch)
        x, y, z = 1.0, -xu, -yu
        return x * math.cos(th) + z * math.sin(th), y, -x * math.sin(th) + z * math.cos(th)

    def floor_point(self, un: float, vn: float, pitch=None):
        """Floor point seen at (un, vn) (0..1), as (metres forward of the rear axle, metres left); None at or
        above the horizon."""
        xr, y, zr = self._ray(un * 2 - 1.0, vn * 2 - 1.0, pitch)
        if zr >= -1e-9:
            return None
        lam = self.setup.height / -zr
        return MOUNT_X + lam * xr, lam * y

    def car_to_image(self, fx: float, fy: float, fz: float = 0.0, pitch=None):
        """Normalized image coordinates (0..1) of a point in the car's frame, or None behind the camera."""
        k = self.setup.distortion
        vx, vy, rz = fx - MOUNT_X, fy, fz - self.setup.height
        th = math.radians(self.setup.pitch if pitch is None else pitch)
        xc = vx * math.cos(th) - rz * math.sin(th)
        zc = vx * math.sin(th) + rz * math.cos(th)
        if xc <= 1e-6:
            return None
        xu, yu = -vy / xc, -zc / xc
        ru = math.hypot(xu / self._a, yu / self._a)
        rd = ru
        for _ in range(20):  # solve rd * (1 + k rd^2) = ru
            rd = rd - (rd * (1 + k * rd ** 2) - ru) / (1 + 3 * k * rd ** 2)
        scale = rd / ru if ru > 1e-9 else 1.0
        return (xu * scale / self._a + 1) / 2, (yu * scale / self._b + 1) / 2

    def distance_line(self, metres: float, half_width: float = 0.6, n: int = 24):
        """Points (u, v) of a line across the floor `metres` in front of the bumper (for drawing)."""
        out = []
        for y in np.linspace(-half_width, half_width, n):
            p = self.car_to_image(FRONT + metres, float(y))
            if p is not None and -0.2 < p[0] < 1.2 and -0.2 < p[1] < 1.2:
                out.append(p)
        return out
