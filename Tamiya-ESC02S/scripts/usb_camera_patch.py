"""Switch the patched JetRacer notebooks from the IMX219 (CSICamera) to a USB webcam (USBCamera).

Run after scripts/jetracer_jp7_patch.py:
    python3 usb_camera_patch.py ~/jetracer
    python3 usb_camera_patch.py ~/jetracer --device 1      # webcam on /dev/video1

Safe to run more than once. The CSI camera lines stay in the notebooks as comments.
The default mode, 640x360 @ 30 fps, suits USB 2.0 webcams such as the Logitech Brio 105:
uncompressed 1280x720 only runs at 5 fps over USB 2.0, and 640x360 has the same 16:9 shape
as the IMX219's 1280x720.
"""
import argparse
import json
from pathlib import Path

CSI_IMPORT = "from jetcam.csi_camera import CSICamera"
USB_IMPORT = "from jetcam.usb_camera import USBCamera"
CSI_CAMERA = "camera = CSICamera(width=224, height=224, capture_width=1280, capture_height=720, capture_fps=60)"
OLD_USB_EXAMPLE = "# camera = USBCamera(width=224, height=224)"   # commented-out example in the original notebook

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("repo", help="path of the jetracer clone, e.g. ~/jetracer")
parser.add_argument("--device", type=int, default=0, help="N in /dev/videoN (default 0)")
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=360)
parser.add_argument("--fps", type=int, default=30)
args = parser.parse_args()

usb_camera = (f"camera = USBCamera(width=224, height=224, capture_width={args.width}, capture_height={args.height}, "
              f"capture_fps={args.fps}, capture_device={args.device})  # USB webcam")
nb_dir = Path(args.repo).expanduser() / "notebooks"

for name in ["interactive_regression.ipynb", "road_following.ipynb", "road_following_live.ipynb"]:
    path = nb_dir / name
    nb = json.loads(path.read_text())
    changed = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if CSI_CAMERA not in src.split("\n"):
            continue                               # no active CSI camera line (already switched, or not patched)
        lines = []
        for line in src.split("\n"):
            if line == CSI_IMPORT:
                lines += ["# " + CSI_IMPORT, USB_IMPORT]
            elif line == CSI_CAMERA:
                lines += ["# " + CSI_CAMERA, usb_camera]
            elif line in ("# " + USB_IMPORT, OLD_USB_EXAMPLE):
                continue                           # replaced by the active lines above
            else:
                lines.append(line)
        cell["source"] = "\n".join(lines).splitlines(keepends=True)
        changed += 1
    if changed:
        path.write_text(json.dumps(nb, indent=1) + "\n")
        print(f"{name}: {changed} camera cell switched to USBCamera")
    elif any(USB_IMPORT in "".join(c["source"]).split("\n") for c in nb["cells"]):
        print(f"{name}: already uses USBCamera")
    else:
        print(f"{name}: no CSICamera cell found. Run scripts/jetracer_jp7_patch.py first.")
