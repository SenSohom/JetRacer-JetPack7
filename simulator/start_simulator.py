"""Start the JetRacer Simulator and open it in your browser.

    python start_simulator.py                      # IROS 2026 track, data in ./notebooks
    python start_simulator.py --track oval
    python start_simulator.py --port 8800 --no-browser
    python start_simulator.py --host 0.0.0.0       # whole network, no password (over SSH prefer a tunnel)
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    from jetracer_sim.app import serve  # noqa: E402
except (ImportError, OSError) as ex:  # e.g. a missing Windows C++ runtime for PyTorch
    print(f"\nThe simulator could not start: {ex}\n")
    if sys.platform == "win32":
        print("Install the Microsoft Visual C++ Redistributable (x64) from https://aka.ms/vs/17/release/vc_redist.x64.exe\n"
              "then start the simulator again.")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="JetRacer Simulator")
    ap.add_argument("--track", default="iros2026", help="iros2026, rectangle, oval or l_shape")
    ap.add_argument("--workspace", default=str(ROOT / "notebooks"),
                    help="folder for your images and model (shared with the notebooks)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--exact-port", action="store_true",
                    help="use exactly --port; don't move to the next free one (shared machines: one port per user)")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab (automatic over SSH)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on. The default (this machine only) works with an SSH tunnel; "
                         "0.0.0.0 opens it to the whole network, with no password")
    args = ap.parse_args()
    try:
        serve(track=args.track, workspace=args.workspace, port=args.port, open_browser=not args.no_browser,
              host=args.host, scan_ports=not args.exact_port)
    except OSError as ex:
        print(f"\nThe simulator could not start: {ex}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
