"""Jupyter widgets for the simulator: live top-down map, car placement for data collection, keyboard driving."""
from __future__ import annotations

import math
import threading
import time

import ipywidgets
from ipyevents import Event

from .jetracer_api import bgr8_to_jpeg
from .world import SimWorld


class MapView:
    """Top-down map refreshed in the background. Set `target_uv` to a camera pixel to draw it on the floor."""

    def __init__(self, world: SimWorld | None = None, agent: int = 0, size: int = 360, fps: float = 10.0,
                 show_ideal: bool = False):
        self.world = world or SimWorld.shared()
        self.agent, self.size, self.fps = agent, size, fps
        self.show_ideal = show_ideal
        self.target_uv = None
        self.widget = ipywidgets.Image(format="jpeg", width=size)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            try:
                target = self.target_uv
                if target is None and self.show_ideal:
                    target = self.world.ideal_target(self.agent)
                self.widget.value = bgr8_to_jpeg(self.world.minimap(self.size, self.agent, target))
            except Exception:  # never let a drawing error kill the view
                pass
            time.sleep(1.0 / self.fps)

    def stop(self):
        self._running = False


class PoseControls:
    """Buttons and sliders to place the car on the track while collecting images (the car never moves itself)."""

    def __init__(self, world: SimWorld | None = None, agent: int = 0, step: float = 0.2):
        self.world = world or SimWorld.shared()
        self.agent, self.step = agent, step
        w = self.world
        room = max(0.05, w.half_width - w.params.width / 2 - 0.04)  # typical lane; clamped per spot when placing
        layout = ipywidgets.Layout(width="auto")
        self.back = ipywidgets.Button(description=f"◀ back {int(step * 100)} cm", layout=layout)
        self.fwd = ipywidgets.Button(description=f"forward {int(step * 100)} cm ▶", layout=layout)
        self.rand = ipywidgets.Button(description="random spot", layout=layout)
        self.recover = ipywidgets.Button(description="random recovery spot", button_style="warning", layout=layout)
        self.light = ipywidgets.Button(description="new lighting", layout=layout)
        self.start = ipywidgets.Button(description="back to start", layout=layout)
        self.offset = ipywidgets.FloatSlider(value=0.0, min=-room, max=room, step=0.01, description="offset (m)",
                                             continuous_update=False, readout_format=".2f")
        self.heading = ipywidgets.FloatSlider(value=0.0, min=-60, max=60, step=1, description="heading (°)",
                                              continuous_update=False, readout_format=".0f")
        self.info = ipywidgets.Label()
        self._syncing = False
        self.back.on_click(lambda _: self._move(-step))
        self.fwd.on_click(lambda _: self._move(step))
        self.rand.on_click(lambda _: self._random(False))
        self.recover.on_click(lambda _: self._random(True))
        self.light.on_click(lambda _: self.world.renderer.randomize())
        self.start.on_click(lambda _: self._place(s=0.0, offset=0.0, heading=0.0))
        self.offset.observe(lambda c: self._sliders(), names="value")
        self.heading.observe(lambda c: self._sliders(), names="value")
        self.widget = ipywidgets.VBox([
            ipywidgets.HTML("<b>Move the car</b> (offset: + is left of the lane centre; heading: + points left)"),
            ipywidgets.HBox([self.back, self.fwd, self.start]),
            ipywidgets.HBox([self.rand, self.recover, self.light]),
            self.offset, self.heading, self.info,
        ])
        self._sync()

    def _place(self, **kw):
        self.world.place(self.agent, **kw)
        self._sync()

    def _move(self, ds):
        self.world.advance(ds, self.agent)
        self._sync()

    def _random(self, recovery):
        self.world.random_pose(self.agent, recovery=recovery)
        self._sync()

    def _sliders(self):
        if not self._syncing:
            self._place(offset=self.offset.value, heading=math.radians(self.heading.value))

    def _sync(self):
        s, ey, ephi = (float(v) for v in self.world.frenet[self.agent])
        self._syncing = True
        self.offset.value = max(self.offset.min, min(self.offset.max, ey))
        self.heading.value = max(-60, min(60, math.degrees(ephi)))
        self._syncing = False
        self.info.value = f"{s:.2f} m along the lap ({100 * s / self.world.lap_length:.0f}%)"


class KeyboardDrive:
    """Drive with the arrow keys or W/A/S/D while the mouse is over the box. Release a key to centre/coast;
    moving the mouse off the box stops the car.

    Like the real Tamiya ESC, pressing back while moving forward brakes; release and press again to reverse.
    """

    def __init__(self, car, throttle: float = 0.35, steering: float = 0.8):
        self.car, self.throttle, self.steering = car, throttle, steering
        self.keys = set()
        self.widget = ipywidgets.HTML(
            "<div style='border:2px dashed #888;padding:14px;width:320px;text-align:center'>"
            "Keep the mouse here and drive with ↑ ↓ ← → or W A S D</div>")
        self._event = Event(source=self.widget, watched_events=["keydown", "keyup", "mouseleave"],
                            prevent_default_action=True)
        self._event.on_dom_event(self._handle)

    def _handle(self, event):
        if event["type"] == "mouseleave":
            self.keys.clear()
        else:
            key = {"w": "ArrowUp", "s": "ArrowDown", "a": "ArrowLeft", "d": "ArrowRight"}.get(
                event.get("key", "").lower(), event.get("key"))
            (self.keys.add if event["type"] == "keydown" else self.keys.discard)(key)
        self.car.throttle = self.throttle * (("ArrowUp" in self.keys) - ("ArrowDown" in self.keys))
        self.car.steering = self.steering * (("ArrowRight" in self.keys) - ("ArrowLeft" in self.keys))
