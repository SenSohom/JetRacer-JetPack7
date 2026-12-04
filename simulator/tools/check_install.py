"""Check a student's installation and prepare everything the first run needs (run by the setup scripts).

    python tools/check_install.py
"""
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "  ✓", "  !", "  ✗"


def main() -> int:
    problems = 0
    print("Checking the JetRacer Simulator installation\n")
    print(f"{OK} Python {sys.version.split()[0]}")
    try:
        import torch
        import torchvision
    except ImportError as ex:
        print(f"{FAIL} PyTorch is missing ({ex})")
        return 1
    if torch.cuda.is_available():
        print(f"{OK} PyTorch {torch.__version__} with GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"{WARN} PyTorch {torch.__version__} without a GPU: the simulator works, but training is slower")
        print("    (on an NVIDIA laptop: update the graphics driver, then run setup again)")

    try:
        from jetracer_sim import SimWorld, tracks
    except Exception as ex:  # missing package
        print(f"{FAIL} Simulator packages: {ex}")
        return 1

    print("    Preparing the tracks (first run only)...")
    for name in tracks.TRACK_NAMES:
        try:
            tracks.resolve(name)
            print(f"{OK} Track: {tracks.TRACK_LABELS.get(name, name)}")
        except Exception as ex:
            print(f"{FAIL} Track {name}: {ex}")
            problems += 1

    try:
        world = SimWorld(track="iros2026", realtime=False)
        world.render()
        t0 = time.time()
        for _ in range(10):
            world.render()
        fps = 10 / (time.time() - t0)
        world.close()
        print(f"{OK if fps >= 15 else WARN} Camera simulation: {fps:.0f} frames per second")
    except Exception as ex:
        print(f"{FAIL} Camera simulation: {ex}")
        problems += 1

    import torch.hub  # ImageNet starting weights for each network in the Train tab (included in the packages)
    from jetracer_sim.dataset import NETWORKS
    for name, info in NETWORKS.items():
        url = torchvision.models.get_model_weights(name).DEFAULT.url
        if not (pathlib.Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]).exists():
            print(f"    Downloading the {info['label']} starting weights (first run only)...")
        try:
            getattr(torchvision.models, name)(weights="DEFAULT")
            print(f"{OK} {info['label']} starting weights")
        except Exception as ex:
            print(f"{WARN} {info['label']} starting weights not downloaded ({ex}); they download on first use")

    from torchvision.models import detection  # COCO starting weights for the Obstacles tab's detectors
    for label, build in (("Faster R-CNN detector", detection.fasterrcnn_mobilenet_v3_large_320_fpn),
                         ("SSDlite detector", detection.ssdlite320_mobilenet_v3_large)):
        try:
            build(weights="DEFAULT")
            print(f"{OK} {label} starting weights")
        except Exception as ex:
            print(f"{WARN} {label} starting weights not downloaded ({ex}); they download on first use")

    print()
    if problems:
        print(f"{FAIL} {problems} problem(s) found. Send a screenshot of this window to your instructor.")
        return 1
    print(f"{OK} Everything is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
