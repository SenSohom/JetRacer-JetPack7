"""Staff tool: record what self-driving sees and does, to find out why a car misbehaves on the track.

Started with `jetracer-car --record`. Each self-drive run (Self-Drive or Obstacles -> Drive) gets a folder
~/jetracer/recordings/<car>-<date>-<time>/ with
    frames/00001.jpg ...   the model's 224 x 224 view, every frame the driver used
    log.csv                per frame: time, model target x/y, aim (x after delay compensation), steering, throttle sent, motion (stuck check),
                           mode, back-ups; plus event rows (back-up, camera stall, stop)
Frames are written by a background thread; if the disk can't keep up, frames are dropped (counted in the
last row), never the driving.
"""
from __future__ import annotations

import csv
import pathlib
import queue
import threading
import time

import cv2

FIELDS = ("t", "frame", "x", "y", "aim", "steer", "throttle", "motion", "mode", "phase", "recoveries", "event")


class Recorder:
    def __init__(self, folder):
        self.folder = pathlib.Path(folder)
        (self.folder / "frames").mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.n = 0
        self.dropped = 0
        self._q: queue.Queue = queue.Queue(maxsize=600)
        self._file = open(self.folder / "log.csv", "w", newline="")
        self._csv = csv.writer(self._file)
        self._csv.writerow(FIELDS)
        self._thread = threading.Thread(target=self._write, daemon=True, name="recorder")
        self._thread.start()

    def frame(self, image, **row):
        self.n += 1
        row["t"] = round(time.time() - self.t0, 3)
        try:
            self._q.put_nowait((self.n, image.copy(), row))
        except queue.Full:
            self.dropped += 1

    def event(self, text, **row):
        row.update(t=round(time.time() - self.t0, 3), event=text)
        try:
            self._q.put_nowait((None, None, row))
        except queue.Full:
            self.dropped += 1

    def _write(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            n, image, row = item
            if image is not None:
                cv2.imwrite(str(self.folder / "frames" / f"{n:05d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                row["frame"] = n
            self._csv.writerow([_fmt(row.get(k, "")) for k in FIELDS])

    def close(self):
        self.event(f"end: {self.n} frames, {self.dropped} dropped")
        self._q.put(None)
        self._thread.join(timeout=15)
        self._file.close()


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else v
