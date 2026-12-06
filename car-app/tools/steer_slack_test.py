"""Steering slack test (staff). Only the steering moves; the motor stays at neutral. Stop the app first.

Some cars' steering doesn't come all the way back to centre after a right (or left) turn: the linkage has slack.
Then every turn the other way starts weak, and the car can't take those corners. Watch the front wheels:

    python3 tools/steer_slack_test.py measure
        A-D: full right, then back to centre with 0, 0.1, 0.2, 0.3 extra left.
        E:   full left, then back to centre (for comparison).
        F:   half right, then back to centre.
      Note for each: straight / still right / left. The smallest extra left that brings the wheels straight is the
      slack. Put it in ~/jetracer/jetracer/nvidia_racecar.py, next to steering_offset:
          steering_backlash = traitlets.Float(default_value=0.2)
      and restart the app (jetracer-car). The app then adds it while the steering moves leftwards.
      (Slack after LEFT turns instead: E stays left. That case isn't handled yet.)

    python3 tools/steer_slack_test.py check
        The same moves through the app's compensation: A full right -> 0, F half right -> 0, E full left -> 0, then
        G full right -> -0.3 (a small left turn right after a right turn). A, F, E should end straight, G slightly left.

Never sends more than full lock (servo +-0.65, about 1000-2000 us): rc6's servo ignores pulses beyond that and the
wheels jump back to centre.
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path.home() / "jetracer"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["measure", "check"])
    ap.add_argument("--wait", type=float, default=3, help="seconds before the first move")
    args = ap.parse_args()
    from jetracer_car.hardware import Car
    car = Car()
    rc = car.racecar
    if rc is None:
        sys.exit(car.error or "no servo driver")
    print(f"steering_gain {rc.steering_gain:+.2f}, steering_offset {rc.steering_offset:+.3f}, "
          f"steering_backlash {float(getattr(rc, 'steering_backlash', 0.0)):.2f}", flush=True)

    def raw(s, secs, label):  # straight to the servo: no compensation
        v = max(-0.65, min(0.65, s * rc.steering_gain + rc.steering_offset))
        rc.steering_motor.throttle = v
        say(s, secs, label, f"servo {1500 + 750 * v:.0f} us")

    def app(s, secs, label):  # through the app's Car (with the compensation)
        car.set(0.0, s)
        say(s, secs, label, f"servo {1500 + 750 * rc.steering_motor.throttle:.0f} us")

    def say(s, secs, label, extra):
        print(f"{time.strftime('%H:%M:%S')}  {label:36s} steering {s:+.2f} ({extra}) {secs:.0f} s", flush=True)
        time.sleep(secs)

    try:
        rc.throttle_motor.throttle = 0.0
        time.sleep(args.wait)
        if args.mode == "measure":
            raw(0.0, 2, "start: centre")
            for name, frm, to in (("A", 1.0, 0.0), ("B", 1.0, -0.1), ("C", 1.0, -0.2), ("D", 1.0, -0.3),
                                  ("E", -1.0, 0.0), ("F", 0.5, 0.0)):
                raw(frm, 3, f"{name}: from {frm:+.1f}")
                raw(to, 4, f"{name}: back to {to:+.1f}  <- look now")
        else:
            app(0.0, 2, "start: centre")
            for name, frm, to in (("A", 1.0, 0.0), ("F", 0.5, 0.0), ("E", -1.0, 0.0), ("G", 1.0, -0.3)):
                app(frm, 3, f"{name}: from {frm:+.1f}")
                app(to, 4, f"{name}: to {to:+.1f}  <- look now")
        app(0.0, 1, "done")
    finally:
        car.close()


if __name__ == "__main__":
    main()
