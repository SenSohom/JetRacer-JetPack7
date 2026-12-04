"""Start the JetRacer app on the car (the simulator's app, driving the real car).

    jetracer-car                         # on the car: then open http://localhost:8765
    python start_car.py --sim ../jetracer-sim   # on a PC, for testing: the simulator stands in for the car
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description="JetRacer app for the real car")
    ap.add_argument("--workspace", default="~/jetracer/notebooks", help="folder for your images and models")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on; the default (this car only) works with an SSH tunnel")
    ap.add_argument("--sim", metavar="SIM_FOLDER", help="testing without a car: use the simulator in this folder")
    ap.add_argument("--track", default="iros2026", help="with --sim: the simulator's track")
    ap.add_argument("--record", nargs="?", const="~/jetracer/recordings", metavar="FOLDER",
                    help="staff: save every self-drive run (frames and decisions) to FOLDER (default ~/jetracer/recordings)")
    args = ap.parse_args()
    from jetracer_car.app.server import serve
    camera = car = name = stuck_motion = None
    if args.sim:
        import cv2
        sys.path.insert(0, str(pathlib.Path(args.sim).expanduser().resolve()))
        from jetracer_sim.jetracer_api import SimRacecar
        from jetracer_sim.world import SimWorld
        from jetracer_car.hardware import CAPTURE_H, CAPTURE_W, Camera, Car
        world = SimWorld(track=args.track)

        def grab():  # the simulator's 224 x 224 view is the squeezed 16:9 picture: stretch it back
            time.sleep(1 / 30)
            return cv2.resize(world.render(0), (CAPTURE_W, CAPTURE_H))
        camera = Camera(source=grab, label="simulated camera")
        car = Car(racecar=SimRacecar(world=world))
        name = "sim-car"
        stuck_motion = 0.8  # the simulator's smooth picture changes far less than a real camera's (still ~0.2, moving >= 1.4)
    try:
        serve(pathlib.Path(args.workspace).expanduser(), port=args.port, host=args.host, camera=camera, car=car, name=name,
              record_dir=pathlib.Path(args.record).expanduser() if args.record else None, stuck_motion=stuck_motion)
    except OSError as ex:
        print(f"\nThe JetRacer app could not start: {ex}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
