"""How fast each ResNet runs on this machine (e.g. on the JetRacer's Jetson), the way the drive loop uses it:
one 224 x 224 camera image at a time, FP16 on the GPU, like road_following.ipynb.

    python3 benchmark_networks.py            # on the Jetson: inside the car's Python environment
    python3 benchmark_networks.py --fp32     # full precision, like the simulator app

No downloads: the networks get random weights, which run exactly as fast as trained ones.
"""
import argparse
import time

import torch
import torchvision

NETWORKS = ["resnet18", "resnet34", "resnet50", "resnet101", "resnet152"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", action="store_true", help="full precision instead of FP16")
    ap.add_argument("--frames", type=int, default=200)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half = not args.fp32 and dev.type == "cuda"
    print(f"{torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}, "
          f"{'FP16' if half else 'FP32'}, batch 1, 224 x 224\n")
    print(f"{'network':<11}{'ms/frame':>10}{'frames/s':>10}{'GPU memory':>12}")
    for name in NETWORKS:
        model = getattr(torchvision.models, name)(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        model = model.to(dev).eval()
        x = torch.randn(1, 3, 224, 224, device=dev)
        if half:
            model, x = model.half(), x.half()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(20):  # warm up
                model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.frames):
                model(x).cpu()  # .cpu() waits for the result, as the drive loop does
            ms = 1000 * (time.perf_counter() - t0) / args.frames
        mem = f"{torch.cuda.max_memory_allocated() / 1e6:.0f} MB" if dev.type == "cuda" else "-"
        print(f"{name:<11}{ms:>10.1f}{1000 / ms:>10.0f}{mem:>12}")
        del model
    print("\nThe drive loop also spends a few ms per frame on the camera and preprocessing; "
          "below about 30 frames/s steering reacts noticeably later at speed.")


if __name__ == "__main__":
    main()
