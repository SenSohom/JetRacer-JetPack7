#!/usr/bin/env python3
"""Staff tool: how long does the car take to react? Measures the delays between the camera and the wheels.

Stop the app first (the tests need the camera). On the car, in the car-app folder:

    ~/jr/bin/python tools/latency_test.py pipeline
        On the desk, nothing moves. Camera frame rate, inference time, servo-driver writes.
    ~/jr/bin/python tools/latency_test.py screen
        Camera pointed at a screen that runs tools/screen_flasher.py (on the PC at the other end of the USB cable).
        Camera delay: the screen turns white -> the first frame that shows it (includes the screen's own delay).
    ~/jr/bin/python tools/latency_test.py steer --wait 20
        On an open floor (3 m ahead, 1 m to each side). After --wait seconds the car drives slowly and swings
        the steering left/right a few times. Delay: steering command -> the picture starts turning.
    ~/jr/bin/python tools/latency_test.py trim --wait 5
        On an open floor (3-4 m ahead). Drives slowly at a few steering values and measures how fast the picture
        turns at each: the steering that drives straight (the wheels' true centre).

Each test writes ~/jetracer/latency/<test>-<time>/summary.txt and its raw data.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import socket
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from jetracer_car.hardware import Camera, Car, main_view  # noqa: E402

OUT = pathlib.Path("~/jetracer/latency").expanduser()


def out_dir(test):
    d = OUT / f"{test}-{time.strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def report(d, lines):
    text = "\n".join(lines)
    print(text, flush=True)
    (d / "summary.txt").write_text(text + "\n")


def open_camera():
    cam = Camera()
    t0 = time.time()
    while not cam.ok:
        if time.time() - t0 > 15:
            sys.exit(f"no camera picture ({cam.error or 'timeout'}); is the app still running?")
        time.sleep(0.1)
    time.sleep(1.0)  # let auto exposure settle
    return cam


def camera_controls(cam):
    if cam.kind != "usb":
        return f"camera: {cam.label}"
    try:
        out = subprocess.run(["v4l2-ctl", "-d", f"/dev/video{cam.device}", "-C",
                              "auto_exposure,exposure_time_absolute,exposure_dynamic_framerate"],
                             capture_output=True, text=True, timeout=5).stdout.strip().replace("\n", ", ")
    except Exception as ex:
        out = f"(v4l2-ctl: {ex})"
    return f"camera: {cam.label}; {out}"


def ms(a):
    a = 1000 * np.asarray(a, float)
    return f"median {np.median(a):5.1f} ms, p90 {np.percentile(a, 90):5.1f}, max {a.max():5.1f}"


# ------------------------------------------------------------------------------------------------ pipeline
def pipeline(args):
    from jetracer_car.dataset import load_model, new_model, device, predict
    d = out_dir("pipeline")
    cam = open_camera()
    path = pathlib.Path(args.workspace).expanduser() / "road_following_model.pth"
    model = load_model(path) if path.exists() else new_model(pretrained=False).to(device()).eval()
    car = Car()
    rc = car.racecar
    for _ in range(20):  # warm up the GPU
        predict(model, main_view(cam.latest()[0]))
    rows = []
    seen = cam.latest()[1]
    t_end = time.time() + args.seconds
    while time.time() < t_end:
        got = cam.wait(seen, 1.0)
        if got is None:
            continue
        frame, count, t_pub = got
        t_got = time.time()
        missed = count - seen - 1
        seen = count
        img = main_view(frame)
        t_resize = time.time()
        predict(model, img)
        t_pred = time.time()
        if rc is not None:  # what the driver does every frame: one steering write (centre: nothing moves)
            rc.steering_motor.throttle = rc.steering_offset
        t_write = time.time()
        rows.append((t_pub, t_got, t_resize, t_pred, t_write, missed))
    car.close()
    cam.close()
    a = np.array(rows)
    np.savetxt(d / "frames.csv", a, delimiter=",", fmt="%.6f",
               header="t_publish,t_picked_up,t_resized,t_predicted,t_servo_written,missed_frames")
    gaps = np.diff(a[:, 0])
    pwm = None
    try:
        pwm = rc.kit._pca.frequency
    except Exception:
        pass
    report(d, [
        f"pipeline test, {len(a)} frames in {args.seconds:.0f} s ({path.name if path.exists() else 'untrained model'})",
        camera_controls(cam),
        f"camera frame interval:          {ms(gaps)}  -> {1 / np.median(gaps):.1f} fps",
        f"   intervals > 50 ms:           {(gaps > 0.05).sum()} of {len(gaps)}  (frames the loop missed: {int(a[:, 5].sum())})",
        f"frame ready -> loop has it:     {ms(a[:, 1] - a[:, 0])}",
        f"resize to 224 x 224:            {ms(a[:, 2] - a[:, 1])}",
        f"model (preprocess + ResNet-18): {ms(a[:, 3] - a[:, 2])}",
        f"servo-driver write (I2C):       {ms(a[:, 4] - a[:, 3])}",
        f"frame ready -> steering sent:   {ms(a[:, 4] - a[:, 0])}",
        f"PCA9685 PWM: {pwm:.0f} Hz -> the servo gets a new command within {1000 / pwm:.0f} ms (on average {500 / pwm:.0f})"
        if pwm else "PCA9685 PWM frequency: unknown",
    ])


# ------------------------------------------------------------------------------------------------ screen
def screen(args):
    d = out_dir("screen")
    cam = open_camera()
    flips = []  # (t_received, seq, 'W' or 'B')
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.listen, args.port))
    sock.settimeout(0.5)
    stop = threading.Event()

    def listen():
        while not stop.is_set():
            try:
                data, _ = sock.recvfrom(64)
            except socket.timeout:
                continue
            t = time.time()
            seq, level = data.decode().split()
            flips.append((t, int(seq), level))

    threading.Thread(target=listen, daemon=True).start()
    print(f"listening on {args.listen}:{args.port}; start tools/screen_flasher.py on the PC now "
          f"(recording {args.seconds:.0f} s)", flush=True)
    rows = []
    seen = cam.latest()[1]
    t_end = time.time() + args.seconds
    while time.time() < t_end:
        got = cam.wait(seen, 1.0)
        if got is None:
            continue
        frame, seen, t_pub = got
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        rows.append((t_pub, float(g[h // 4: 3 * h // 4, w // 4: 3 * w // 4].mean())))
    stop.set()
    cam.close()
    fr = np.array(rows)
    np.savetxt(d / "frames.csv", fr, delimiter=",", fmt="%.6f", header="t_publish,brightness")
    np.savetxt(d / "flips.csv", np.array([(t, s, lv == "W") for t, s, lv in flips], float), delimiter=",",
               fmt="%.6f", header="t_received,seq,white")
    lat = []
    for t, _, _ in flips:
        pre = fr[(fr[:, 0] > t - 0.25) & (fr[:, 0] <= t), 1]
        post = fr[(fr[:, 0] > t + 0.4) & (fr[:, 0] < t + 0.6), 1]
        if len(pre) < 3 or len(post) < 3 or abs(np.median(post) - np.median(pre)) < 25:
            continue
        mid = (np.median(pre) + np.median(post)) / 2
        after = fr[fr[:, 0] > t]
        rising = np.median(post) > np.median(pre)
        hit = np.nonzero(after[:, 1] > mid if rising else after[:, 1] < mid)[0]
        if len(hit):
            lat.append(after[hit[0], 0] - t)
    lines = [f"screen test: {len(flips)} flips received, {len(lat)} measured", camera_controls(cam)]
    if lat:
        lat = np.array(lat)
        lines += [f"screen change -> first frame that shows it: mean {1000 * lat.mean():.0f} ms "
                  f"(min {1000 * lat.min():.0f}, max {1000 * lat.max():.0f})",
                  "includes the screen's own delay (typically 15-40 ms), so the camera alone is a little less"]
    else:
        lines.append("no flips measured: is the camera pointed at the flashing screen, and did the flasher run?")
    report(d, lines)


# ------------------------------------------------------------------------------------------------ steer
def phase_shifts(frames):
    """Horizontal picture shift between consecutive frames (pixels), upper part of the picture (far away)."""
    win = None
    out = [np.nan]
    for a, b in zip(frames[:-1], frames[1:]):
        a = a[: a.shape[0] * 45 // 100].astype(np.float32)
        b = b[: b.shape[0] * 45 // 100].astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
        (dx, _), resp = cv2.phaseCorrelate(a, b, win)
        out.append(dx if resp > 0.03 else np.nan)
    return np.array(out)


def analyse_steer(d, t_f, small, cmds, schedule):
    dx = phase_shifts(small)
    dt = np.diff(t_f, prepend=np.nan)
    rate = dx / dt  # picture turning speed (px/s), as the program sees it at t_f
    good = ~np.isnan(rate)
    np.savetxt(d / "frames.csv", np.c_[t_f, dx, rate], delimiter=",", fmt="%.6f",
               header="t_publish,shift_px,rate_px_per_s")
    lines = []
    res10, res50 = [], []
    for t_c, before, after, hold in schedule:
        if before == after:
            continue
        pre = rate[good & (t_f > t_c - 0.2) & (t_f <= t_c)]
        post = rate[good & (t_f > t_c + hold - 0.25) & (t_f <= t_c + hold)]
        if len(pre) < 3 or len(post) < 3:
            continue
        r0, r1 = np.median(pre), np.median(post)
        if abs(r1 - r0) < 30:
            lines.append(f"   step at {t_c - schedule[0][0]:4.1f} s: the picture hardly turned ({r0:.0f} -> {r1:.0f} px/s)")
            continue
        sign = np.sign(r1 - r0)
        win = good & (t_f > t_c) & (t_f <= t_c + hold)
        tt, rr = t_f[win], (rate[win] - r0) * sign / abs(r1 - r0)  # 0 = old turning, 1 = new turning
        got = {}
        for frac, store in ((0.1, res10), (0.5, res50)):
            k = np.nonzero(rr >= frac)[0]
            k = [i for i in k if i + 1 < len(rr) and rr[i + 1] >= frac] or list(k)  # not a single noisy frame
            if len(k):
                got[frac] = tt[k[0]] - t_c
                store.append(got[frac])
        lines.append(f"   step {before:+.2f} -> {after:+.2f} at {t_c - schedule[0][0]:4.1f} s: turning {r0:+5.0f} -> "
                     f"{r1:+5.0f} px/s; starts {1000 * got.get(0.1, np.nan):.0f} ms, "
                     f"half {1000 * got.get(0.5, np.nan):.0f} ms")
    head = ["steer test: steering command -> the program sees the picture turning (camera, servo, car together)"]
    if res10:
        head.append(f"starts to turn (10%): mean {1000 * np.mean(res10):.0f} ms; half the turn (50%): "
                    f"mean {1000 * np.mean(res50):.0f} ms  ({len(res50)} steps)")
    else:
        head.append("no usable steps: did the car drive? (see frames.csv / commands.csv)")
    return head + lines


def steer(args):
    d = out_dir("steer")
    cam = open_camera()
    car = Car()
    rc = car.racecar
    if rc is None:
        sys.exit("no servo driver")
    frames, t_f = [], []
    stop = threading.Event()

    def collect():
        seen = cam.latest()[1]
        while not stop.is_set():
            got = cam.wait(seen, 0.5)
            if got is None:
                continue
            frame, seen, t_pub = got
            frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA))
            t_f.append(t_pub)

    cmds = []

    def send(s, th):
        rc.steering_motor.throttle = max(-1.0, min(1.0, s * rc.steering_gain + rc.steering_offset))
        rc.throttle_motor.throttle = max(-1.0, min(1.0, th * rc.throttle_gain))
        cmds.append((time.time(), s, th))

    print(f"starting in {args.wait:.0f} s: unplug the cable and put the car on the open floor", flush=True)
    time.sleep(args.wait)
    collector = threading.Thread(target=collect, daemon=True)
    collector.start()
    # steering plan: straight, then left/right swings of --amp
    plan = [(0.0, args.straight)]
    for i in range(2 * args.cycles):
        plan.append((args.amp if i % 2 == 0 else -args.amp, args.half))
    schedule, why = [], "done"
    t0 = time.time()
    try:
        prev = 0.0
        tick = t0
        for s, hold in plan:
            send(s, args.speed)
            schedule.append((cmds[-1][0], prev, s, hold))
            prev = s
            end = tick + hold
            while time.time() < end:
                time.sleep(0.005)
                # blocked? (the picture stops changing)
                if time.time() - t0 > 1.5 and len(frames) > 30:
                    a, b = frames[-1], frames[-16]
                    if float(np.abs(a.astype(np.int16) - b).mean()) < 1.0:
                        why = "stopped early: the picture stopped changing (blocked?)"
                        raise StopIteration
            tick = end
    except StopIteration:
        pass
    finally:
        send(0.0, 0.0)
        time.sleep(0.5)
        stop.set()
        collector.join(timeout=2)
        car.close()
        cam.close()
    n = min(len(frames), len(t_f))
    frames, t_f = frames[:n], t_f[:n]
    np.savetxt(d / "commands.csv", np.array(cmds), delimiter=",", fmt="%.6f", header="t_sent,steer,throttle")
    np.savez_compressed(d / "frames.npz", t=np.array(t_f), frames=np.array(frames))
    lines = analyse_steer(d, np.array(t_f), frames, cmds, schedule)
    report(d, lines + [f"run: {why}; speed {args.speed}, swings ±{args.amp} for {args.half} s; {camera_controls(cam)}"])


def trim(args):
    """Drive at a few steering values; the picture's turning rate at each -> the steering that drives straight."""
    d = out_dir("trim")
    cam = open_camera()
    car = Car()
    rc = car.racecar
    if rc is None:
        sys.exit("no servo driver")
    values = [float(v) for v in args.values.split(",")]
    frames, t_f = [], []
    stop = threading.Event()

    def collect():
        seen = cam.latest()[1]
        while not stop.is_set():
            got = cam.wait(seen, 0.5)
            if got is None:
                continue
            frame, seen, t_pub = got
            frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA))
            t_f.append(t_pub)

    def send(s, th):
        rc.steering_motor.throttle = max(-1.0, min(1.0, s * rc.steering_gain + rc.steering_offset))
        rc.throttle_motor.throttle = max(-1.0, min(1.0, th * rc.throttle_gain))

    print(f"starting in {args.wait:.0f} s; steering offset now {rc.steering_offset:+.3f}", flush=True)
    time.sleep(args.wait)
    collector = threading.Thread(target=collect, daemon=True)
    collector.start()
    segs, why = [], "done"
    try:
        send(values[len(values) // 2], args.speed)
        time.sleep(args.runup)  # get rolling (at the middle value: about straight)
        for s in values:
            send(s, args.speed)
            t0 = time.time()
            segs.append((s, t0 + args.hold - args.measure, t0 + args.hold))
            while time.time() < t0 + args.hold:
                time.sleep(0.01)
                if len(frames) > 20 and float(np.abs(frames[-1].astype(np.int16) - frames[-16]).mean()) < 1.0:
                    why = "stopped early: the picture stopped changing (blocked?)"
                    raise StopIteration
    except StopIteration:
        pass
    finally:
        send(0.0, 0.0)
        time.sleep(0.4)
        stop.set()
        collector.join(timeout=2)
        car.close()
        cam.close()
    n = min(len(frames), len(t_f))
    frames, t = frames[:n], np.array(t_f[:n])
    dx = phase_shifts(frames)
    rate = dx / np.diff(t, prepend=np.nan)
    move = [np.nan] + [float(np.abs(a.astype(np.int16) - b).mean()) for a, b in zip(frames[:-1], frames[1:])]
    np.savetxt(d / "frames.csv", np.c_[t, dx, rate, move], delimiter=",", fmt="%.6f",
               header="t_publish,shift_px,rate_px_per_s,picture_change")
    rows = []
    for s, a, b in segs:
        m = (t >= a) & (t <= b) & ~np.isnan(rate)
        if m.sum() >= 5:
            rows.append((s, float(np.median(rate[m])), float(np.median(np.array(move)[m]))))
    lines = [f"trim test: speed {args.speed}, {args.hold} s at each steering, measured over the last {args.measure} s; {why}",
             "   steering   picture turns (px/s, + = the car turns left)   picture change"]
    lines += [f"   {s:+.2f}      {r:+7.0f}                                      {mv:5.1f}" for s, r, mv in rows]
    if len(rows) >= 2:
        sv = np.array([r[0] for r in rows]); rv = np.array([r[1] for r in rows])
        slope, icpt = np.polyfit(sv, rv, 1)
        straight = -icpt / slope if slope else float("nan")
        lines.append(f"drives straight at steering {straight:+.2f} (straight-line fit; slope {slope:.0f} px/s per unit)")
        lines.append(f"-> to make 0 straight: steering_offset {rc.steering_offset + straight * rc.steering_gain:+.3f} "
                     f"(now {rc.steering_offset:+.3f}, steering_gain {rc.steering_gain:+.2f})")
    report(d, lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="test", required=True)
    p = sub.add_parser("pipeline")
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--workspace", default="~/jetracer/notebooks")
    p = sub.add_parser("screen")
    p.add_argument("--seconds", type=float, default=45)
    p.add_argument("--listen", default="192.168.55.1", help="this car's address the flasher sends to (USB: 192.168.55.1)")
    p.add_argument("--port", type=int, default=5005)
    p = sub.add_parser("steer")
    p.add_argument("--wait", type=float, default=20, help="seconds before it drives")
    p.add_argument("--speed", type=float, default=0.14)
    p.add_argument("--amp", type=float, default=0.5, help="steering swing (0..1)")
    p.add_argument("--half", type=float, default=0.7, help="seconds per swing")
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--straight", type=float, default=1.0, help="seconds straight before the swings")
    p = sub.add_parser("trim")
    p.add_argument("--wait", type=float, default=5, help="seconds before it drives")
    p.add_argument("--speed", type=float, default=0.15)
    p.add_argument("--values", default="0,0.2,0.4", help="steering values to drive at")
    p.add_argument("--runup", type=float, default=0.8, help="seconds to get rolling first")
    p.add_argument("--hold", type=float, default=1.0, help="seconds at each value")
    p.add_argument("--measure", type=float, default=0.5, help="measured over the last seconds of each")
    args = ap.parse_args()
    {"pipeline": pipeline, "screen": screen, "steer": steer, "trim": trim}[args.test](args)


if __name__ == "__main__":
    main()
