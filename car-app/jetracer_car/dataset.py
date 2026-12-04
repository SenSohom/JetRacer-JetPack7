"""Road-following data and model, in exactly the format the JetRacer notebooks use.

Images:  road_following_<A|B>/apex/<x>_<y>_<uuid>.jpg   (x, y = clicked pixel in the 224 x 224 image)
Model:   road_following_model.pth  (torchvision ResNet-18/34/50/101/152 with fc = Linear(in_features, 2))
         road_following_model.json (how it was trained; the app's training history is in road_following_runs.jsonl)
Copied from the simulator (jetracer_sim/dataset.py), so data and models move freely between the two.
On the car only ResNet-18 is offered (one network, fastest on the Jetson).
"""
from __future__ import annotations

import glob
import json
import os
import pathlib
import threading
import time
import uuid
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np
import PIL.Image
import torch
import torchvision
import torchvision.transforms as transforms

TASK = "road_following"
CATEGORY = "apex"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Dataset:
    def __init__(self, root: str | os.PathLike = ".", name: str = "A"):
        self.root = pathlib.Path(root) / f"{TASK}_{name}"
        self.dir = self.root / CATEGORY
        self.meta_file = self.root / "positions.jsonl"  # where each image was taken (for the coverage map)

    def files(self) -> list[pathlib.Path]:
        return sorted((pathlib.Path(p) for p in glob.glob(str(self.dir / "*.jpg"))), key=os.path.getmtime)

    def __len__(self) -> int:
        return len(glob.glob(str(self.dir / "*.jpg")))

    def save(self, image: np.ndarray, x: int, y: int, meta: dict | None = None) -> pathlib.Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{int(x)}_{int(y)}_{uuid.uuid1()}.jpg"
        cv2.imwrite(str(path), image)
        with open(self.meta_file, "a") as f:
            f.write(json.dumps({"file": path.name, **(meta or {})}) + "\n")
        return path

    def _meta(self) -> list[dict]:
        if not self.meta_file.exists():
            return []
        return [json.loads(line) for line in self.meta_file.read_text().splitlines() if line.strip()]

    def positions(self) -> list[dict]:
        existing = {p.name for p in self.files()}
        return [m for m in self._meta() if m["file"] in existing]

    def undo(self) -> bool:
        files = self.files()
        if not files:
            return False
        files[-1].unlink()
        return True

    def clear(self) -> int:
        files = self.files()
        for p in files:
            p.unlink()
        if self.meta_file.exists():
            self.meta_file.unlink()
        return len(files)

    def counts(self) -> tuple[int, int]:
        pos = self.positions()
        return len(self), sum(1 for m in pos if m.get("recovery"))


class _TorchXY(torch.utils.data.Dataset):
    """Same loading as the car's xy_dataset.XYDataset (BGR file -> PIL, random horizontal flip)."""

    def __init__(self, files, transform, random_hflip=True):
        self.files, self.transform, self.random_hflip = files, transform, random_hflip

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        image = PIL.Image.fromarray(cv2.imread(str(path), cv2.IMREAD_COLOR))
        x_px, y_px = (int(v) for v in path.name.split("_")[:2])
        x = 2.0 * (x_px / image.width - 0.5)
        y = 2.0 * (y_px / image.height - 0.5)
        image = self.transform(image)
        if self.random_hflip and np.random.random() > 0.5:
            image = torch.from_numpy(image.numpy()[..., ::-1].copy())
            x = -x
        return image, torch.tensor([x, y], dtype=torch.float32)


NETWORKS = {  # name -> label, parameters (millions, with the 2-number output), compute per image (GFLOPs)
    "resnet18": dict(label="ResNet-18", params=11.2, gflops=1.8),
    "resnet34": dict(label="ResNet-34", params=21.3, gflops=3.7),
    "resnet50": dict(label="ResNet-50", params=23.5, gflops=4.1),
    "resnet101": dict(label="ResNet-101", params=42.5, gflops=7.8),
    "resnet152": dict(label="ResNet-152", params=58.1, gflops=11.6),
}


def new_model(pretrained: bool = True, network: str = "resnet18", dropout: float = 0.0) -> torch.nn.Module:
    """torchvision ResNet with a 2-number output (x, y). The saved weights have exactly the keys of
    torchvision.models.<network> with fc = Linear(in_features, 2), so the car's notebooks can load them."""
    if network not in NETWORKS:
        raise ValueError(f"unknown network {network!r}")
    model = getattr(torchvision.models, network)(weights="DEFAULT" if pretrained else None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    if dropout > 0:  # dropout on the pooled features; adds no weights, so the saved file stays car-compatible
        model.avgpool = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d((1, 1)), torch.nn.Dropout(dropout))
    return model


def detect_network(state: dict) -> str:
    """Which ResNet a saved state_dict belongs to (from the output layer width and the depth of layer3)."""
    try:
        fc_in = state["fc.weight"].shape[1]
        blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("layer3."))
        return {(512, 2): "resnet18", (512, 6): "resnet34", (2048, 6): "resnet50",
                (2048, 23): "resnet101", (2048, 36): "resnet152"}[(fc_in, blocks)]
    except (KeyError, ValueError):
        raise ValueError("the saved model is not a ResNet-18/34/50/101/152 with 2 outputs") from None


def load_model(path: str | os.PathLike) -> torch.nn.Module:
    state = torch.load(path, map_location="cpu")
    model = new_model(pretrained=False, network=detect_network(state))
    model.load_state_dict(state)
    model.network = detect_network(state)
    return model.to(device()).eval()


def preprocess(image: np.ndarray) -> torch.Tensor:
    """Same as the car's utils.preprocess: BGR camera frame -> normalized tensor on the GPU."""
    t = transforms.functional.to_tensor(PIL.Image.fromarray(image)).to(device())
    mean = torch.tensor(MEAN, device=t.device)[:, None, None]
    std = torch.tensor(STD, device=t.device)[:, None, None]
    return ((t - mean) / std)[None]


@torch.no_grad()
def predict(model: torch.nn.Module, image: np.ndarray) -> tuple[float, float]:
    """Model output (x, y), each in -1..1 (x: -1 left edge, +1 right edge)."""
    x, y = model(preprocess(image)).flatten().tolist()
    return x, y


CHOICES = {
    "network": ["resnet18"],
    "train_layers": ["all", "layer2", "layer3", "layer4", "fc"],
    "optimizer": ["adam", "adamw", "sgd", "rmsprop"],
    "schedule": ["constant", "step", "cosine", "onecycle"],
    "loss": ["mse", "l1", "huber"],
    "batch_size": [4, 8, 16, 32, 64],
}
RANGES = {  # name -> (min, max)
    "epochs": (1, 200), "lr": (1e-6, 0.1), "momentum": (0.0, 0.99), "weight_decay": (0.0, 0.1), "dropout": (0.0, 0.8),
    "val_split": (0.0, 0.5), "brightness": (0.0, 1.0), "contrast": (0.0, 1.0), "saturation": (0.0, 1.0), "hue": (0.0, 0.5),
}


@dataclass
class TrainSettings:
    """Everything a student can change about training. The defaults are the car notebook's recipe."""
    network: str = "resnet18"
    pretrained: bool = True          # start from ImageNet weights
    train_layers: str = "all"        # train layers from this stage on; earlier ones stay frozen ("all" = none frozen)
    dropout: float = 0.0
    epochs: int = 25
    batch_size: int = 8
    optimizer: str = "adam"
    lr: float = 1e-3
    momentum: float = 0.9            # SGD and RMSprop
    weight_decay: float = 0.0
    schedule: str = "constant"
    loss: str = "mse"
    val_split: float = 0.0           # share of images held back to measure the model on images it hasn't trained on
    keep_best: bool = True           # with validation: save the epoch with the lowest validation error
    hflip: bool = True               # mirror images (and the target) at random
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.2
    mixed_precision: bool = False    # float16 on the GPU: faster, less memory

    def update(self, values: dict) -> "TrainSettings":
        """Set fields from a dict (e.g. from the app), checking types, choices and ranges."""
        for f in fields(self):
            if f.name not in values:
                continue
            v, default = values[f.name], getattr(TrainSettings, f.name)
            if isinstance(default, bool):
                v = bool(v)
            elif isinstance(default, int):
                v = int(v)
            elif isinstance(default, float):
                v = float(v)
            if f.name in CHOICES and v not in CHOICES[f.name]:
                raise ValueError(f"{f.name} must be one of {CHOICES[f.name]}")
            if f.name in RANGES:
                lo, hi = RANGES[f.name]
                v = type(default)(min(hi, max(lo, v)))
            setattr(self, f.name, v)
        return self

    def as_dict(self) -> dict:
        return asdict(self)


def _freeze(model, train_layers):
    """Freeze the stages before `train_layers` (weights fixed, batch-norm statistics fixed)."""
    stages = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
    if train_layers == "all":
        return []
    frozen = [getattr(model, name) for name in stages[:stages.index(train_layers)]]
    for module in frozen:
        for prm in module.parameters():
            prm.requires_grad = False
    return frozen


def _optimizer(cfg: TrainSettings, params):
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    return torch.optim.RMSprop(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)


def _scheduler(cfg: TrainSettings, opt, steps_per_epoch):
    """Returns (scheduler, steps per batch?)."""
    if cfg.schedule == "step":  # learning rate / 10 at half and three quarters of training
        return torch.optim.lr_scheduler.MultiStepLR(opt, [max(1, cfg.epochs // 2), max(2, 3 * cfg.epochs // 4)], 0.1), False
    if cfg.schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs * steps_per_epoch), True
    if cfg.schedule == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch), True
    return None, False


LOSSES = {"mse": torch.nn.functional.mse_loss, "l1": torch.nn.functional.l1_loss,
          "huber": lambda a, b: torch.nn.functional.smooth_l1_loss(a, b, beta=0.1)}


def split_files(files, val_split):
    """The same images go to validation every time (for a given set), so runs can be compared."""
    files = sorted(files, key=lambda f: f.name)
    n_val = int(round(len(files) * val_split))
    if val_split > 0 and len(files) >= 10:
        n_val = max(1, n_val)
    else:
        n_val = 0
    order = np.random.default_rng(0).permutation(len(files))
    val = [files[i] for i in order[:n_val]]
    train = [files[i] for i in order[n_val:]]
    return train, val


class Trainer:
    """Trains in a background thread. With the default settings it is the car notebook's recipe
    (ResNet-18 from ImageNet weights, Adam, batch 8, colour jitter and mirroring, mean squared error)."""

    def __init__(self, datasets: list[Dataset], model_path: str | os.PathLike, epochs: int | None = None,
                 on_progress=None, on_done=None, settings: TrainSettings | None = None, on_epoch=None):
        self.settings = settings or TrainSettings()
        if epochs is not None:
            self.settings.epochs = int(epochs)
        self.datasets, self.model_path = datasets, pathlib.Path(model_path)
        self.epochs = self.settings.epochs
        self.on_progress, self.on_done, self.on_epoch = on_progress, on_done, on_epoch
        self.stop_requested = False
        self.loss = None
        self.val_loss = None
        self.result: dict = {}
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    @torch.no_grad()
    def _validate(self, model, loader, dev, amp):
        model.eval()
        total, n = 0.0, 0
        for images, xy in loader:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                out = model(images.to(dev))
            total += torch.nn.functional.mse_loss(out.float(), xy.to(dev), reduction="sum").item() / 2
            n += len(images)
        return total / max(1, n)

    def _run(self):
        cfg = self.settings
        try:
            files = [f for d in self.datasets for f in d.files()]
            if len(files) < 8:
                raise ValueError(f"only {len(files)} images: collect at least 8 (better 150+) first")
            train_files, val_files = split_files(files, cfg.val_split)
            jitter = transforms.ColorJitter(cfg.brightness, cfg.contrast, cfg.saturation, cfg.hue)
            norm = [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
            workers = min(4, max(0, (os.cpu_count() or 1) - 2))  # decode and jitter images on the CPU cores
            loader = torch.utils.data.DataLoader(_TorchXY(train_files, transforms.Compose([jitter, *norm]), cfg.hflip),
                                                 batch_size=cfg.batch_size, shuffle=True, num_workers=workers)
            val_loader = torch.utils.data.DataLoader(_TorchXY(val_files, transforms.Compose(norm), False),
                                                     batch_size=32, num_workers=workers) if val_files else None
            dev = device()
            amp = cfg.mixed_precision and dev.type == "cuda"
            model = new_model(cfg.pretrained, cfg.network, cfg.dropout).to(dev)
            frozen = _freeze(model, cfg.train_layers)
            params = [prm for prm in model.parameters() if prm.requires_grad]
            opt = _optimizer(cfg, params)
            sched, per_batch = _scheduler(cfg, opt, len(loader))
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            loss_fn = LOSSES[cfg.loss]
            best = (float("inf"), None, 0)  # validation error, weights, epoch
            t0 = time.time()
            epoch = 0
            for epoch in range(cfg.epochs):
                model.train()
                for module in frozen:
                    module.eval()
                total, n = 0.0, 0
                for b, (images, xy) in enumerate(loader):
                    if self.stop_requested:
                        break
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                        out = model(images.to(dev))
                    loss = loss_fn(out.float(), xy.to(dev))
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    if sched is not None and per_batch:
                        sched.step()
                    total, n = total + loss.item() * len(images), n + len(images)
                    if self.on_progress:
                        self.on_progress(epoch + (b + 1) / len(loader), cfg.epochs, total / n)
                if self.stop_requested:
                    if n:
                        self.loss = total / n
                    break
                if sched is not None and not per_batch:
                    sched.step()
                self.loss = total / max(1, n)
                if val_loader is not None:
                    self.val_loss = self._validate(model, val_loader, dev, amp)
                    if self.val_loss < best[0]:
                        best = (self.val_loss, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch + 1)
                if self.on_epoch:
                    self.on_epoch(epoch + 1, self.loss, self.val_loss, opt.param_groups[0]["lr"])
            if self.loss is None:
                raise InterruptedError("stopped before any training: nothing saved")
            state, saved_epoch, val = model.state_dict(), epoch + (0 if self.stop_requested else 1), self.val_loss
            if cfg.keep_best and best[1] is not None:
                state, saved_epoch, val = best[1], best[2], best[0]
            torch.save(state, self.model_path)
            self.result = dict(network=cfg.network, images=len(train_files), val_images=len(val_files),
                               train_loss=self.loss, val_loss=val,
                               epoch_saved=saved_epoch, seconds=round(time.time() - t0, 1),
                               stopped_early=self.stop_requested, settings=cfg.as_dict())
            self.model_path.with_suffix(".json").write_text(json.dumps(self.result, indent=1))
            if self.on_done:
                msg = (f"saved {NETWORKS[cfg.network]['label']} (epoch {saved_epoch}): {len(files)} images, "
                       f"loss {self.loss:.4f}" + (f", validation {val:.4f}" if val is not None else "")
                       + f", {time.time() - t0:.0f} s" + (" (stopped early)" if self.stop_requested else ""))
                self.on_done(True, msg)
        except InterruptedError as ex:
            if self.on_done:
                self.on_done(False, str(ex))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if self.on_done:
                self.on_done(False, "out of GPU memory: use a smaller batch size, a smaller network or mixed precision")
        except Exception as ex:  # report in the app instead of a hidden thread traceback
            if self.on_done:
                self.on_done(False, f"training failed: {ex}")
