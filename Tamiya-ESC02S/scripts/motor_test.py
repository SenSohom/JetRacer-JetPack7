"""Constant-throttle motor test. Wheels OFF the ground.

    ~/jr/bin/python motor_test.py          # 3 s stop (ESC arming), then 0.5 for 27 s, then stop
    ~/jr/bin/python motor_test.py 0.3      # same with throttle 0.3
    ~/jr/bin/python motor_test.py 0.5 --seconds 10

Always ends at stop and centre, also when interrupted (Ctrl+C, closed terminal).
Throttle is capped at 0.6 for a bench test.
"""
import argparse
import signal
import time

from jetracer.nvidia_racecar import NvidiaRacecar


def stop_signal(*_):
    raise KeyboardInterrupt  # so the finally block runs even if the terminal closes


for s in (signal.SIGTERM, signal.SIGHUP):
    signal.signal(s, stop_signal)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("throttle", nargs="?", type=float, default=0.5)
parser.add_argument("--seconds", type=float, default=27.0, help="how long to hold the throttle")
args = parser.parse_args()
if not 0.0 < args.throttle <= 0.6:
    parser.error("throttle must be above 0 and at most 0.6 for a bench test")

car = NvidiaRacecar()  # patched: sends centre steering + neutral throttle at startup
pca = car.kit._pca


def us(channel):
    return round(pca.channels[channel].duty_cycle / 65535 * 1e6 / pca.frequency)


t0 = time.time()
try:
    car.throttle = 0.0
    print(f"{time.time() - t0:5.1f}s stop 3 s (ESC arming), throttle {us(1)} us", flush=True)
    time.sleep(3)
    car.throttle = args.throttle
    print(f"{time.time() - t0:5.1f}s throttle {args.throttle:.2f} -> {us(1)} us for {args.seconds:.0f} s", flush=True)
    time.sleep(args.seconds)
finally:
    car.throttle = 0.0
    car.steering = 0.0
    print(f"{time.time() - t0:5.1f}s stopped: steering {us(0)} us, throttle {us(1)} us", flush=True)
