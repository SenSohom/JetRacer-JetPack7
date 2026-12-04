"""Obstacle detection: images labelled by the simulator, torchvision detectors, training and evaluation.

Files in the workspace, next to the road-following ones:
    obstacle_detection/images/<id>.jpg   448 x 252 camera frames (16:9, like the camera's 1280 x 720 capture)
    obstacle_detection/labels.jsonl      one line per image: boxes [x1, y1, x2, y2] in pixels + class names
    obstacle_detector.pth                {"arch", "classes", "state_dict"}
    obstacle_detector.json               how it was trained and how well it finds obstacles (mAP)
"""
from __future__ import annotations

import json
import os
import pathlib
import threading
import time
import uuid
from dataclasses import asdict, dataclass, fields
from functools import partial

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models import detection as D

from .obstacles import CLASSES

DET_W, DET_H = 448, 252
ARCHS = {
    "frcnn_mobilenet": dict(label="Faster R-CNN · MobileNetV3", epochs=20,
                            hint="two-stage: accurate, about 5 ms per image, ~20 epochs"),
    "ssdlite": dict(label="SSDlite · MobileNetV3", epochs=30,
                    hint="one-stage: fastest, about 3 ms per image; needs ~30 epochs and gives lower scores (try confidence 0.3)"),
}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------------------------- data
def boxes_from_ids(ids: np.ndarray, obstacles, min_pixels: int = 50, min_height: int = 8):
    """Exact boxes from the renderer's per-pixel obstacle ids (hidden parts are not counted).
    Obstacles smaller than 8 pixels tall or 50 pixels in all are left out: more than about 3 m away (too far to
    matter for steering, too small to find reliably) or almost hidden."""
    out = []
    for i in np.unique(ids):
        if i <= 0 or i > len(obstacles):
            continue
        ys, xs = np.nonzero(ids == i)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        if len(xs) < min_pixels or y2 - y1 < min_height or x2 - x1 < 3:
            continue
        out.append(([x1, y1, x2, y2], obstacles[i - 1].kind))
    return out


class DetDataset:
    def __init__(self, root: str | os.PathLike):
        self.dir = pathlib.Path(root) / "obstacle_detection"
        self.images = self.dir / "images"
        self.labels_file = self.dir / "labels.jsonl"
        self._lock = threading.Lock()

    def entries(self) -> list[dict]:
        if not self.labels_file.exists():
            return []
        out = []
        for line in self.labels_file.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if (self.images / e["file"]).exists():
                out.append(e)
        return out

    def __len__(self) -> int:
        return len(list(self.images.glob("*.jpg"))) if self.images.exists() else 0

    def save(self, image: np.ndarray, boxes, meta: dict | None = None) -> str:
        self.images.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid1().hex}.jpg"
        cv2.imwrite(str(self.images / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        entry = {"file": name, "width": int(image.shape[1]), "height": int(image.shape[0]),
                 "boxes": [b for b, _ in boxes], "labels": [k for _, k in boxes], **(meta or {})}
        with self._lock, open(self.labels_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
        return name

    def clear(self) -> int:
        n = 0
        if self.images.exists():
            for p in self.images.glob("*.jpg"):
                p.unlink()
                n += 1
        if self.labels_file.exists():
            self.labels_file.unlink()
        return n

    def stats(self) -> dict:
        es = self.entries()
        per = {k: 0 for k in CLASSES}
        for e in es:
            for k in e["labels"]:
                per[k] = per.get(k, 0) + 1
        return {"images": len(es), "boxes": sum(per.values()), "per_class": per,
                "empty": sum(1 for e in es if not e["labels"])}


# ---------------------------------------------------------------------------------------------- models
def build_model(arch: str, num_classes: int = len(CLASSES), pretrained: bool = True) -> torch.nn.Module:
    """torchvision detector with num_classes + background outputs (COCO weights if pretrained)."""
    if arch == "frcnn_mobilenet":
        if not pretrained:
            return D.fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None,
                                                           num_classes=num_classes + 1)
        m = D.fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT")
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes + 1)
        return m
    if arch == "ssdlite":
        if not pretrained:
            return D.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=num_classes + 1)
        m = D.ssdlite320_mobilenet_v3_large(weights="DEFAULT")
        from torchvision.models.detection import _utils as det_utils
        from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
        channels = det_utils.retrieve_out_channels(m.backbone, (320, 320))
        anchors = m.anchor_generator.num_anchors_per_location()
        norm = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
        m.head.classification_head = SSDLiteClassificationHead(channels, anchors, num_classes + 1, norm)
        return m
    raise ValueError(f"unknown detector {arch!r}")


def _to_tensor(bgr: np.ndarray, dev) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).to(dev).permute(2, 0, 1).float() / 255


class Detector:
    """A trained obstacle detector: detector(bgr_image) -> [{"box": (x1, y1, x2, y2), "kind", "score"}]."""

    def __init__(self, path: str | os.PathLike):
        ck = torch.load(path, map_location="cpu")
        self.arch, self.classes = ck["arch"], list(ck["classes"])
        self.model = build_model(self.arch, len(self.classes), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.dev = device()
        self.model.to(self.dev).eval()

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray, threshold: float = 0.5) -> list[dict]:
        out = self.model([_to_tensor(bgr, self.dev)])[0]
        keep = out["scores"] >= threshold
        boxes = out["boxes"][keep].cpu().numpy()
        labels = out["labels"][keep].cpu().numpy()
        scores = out["scores"][keep].cpu().numpy()
        return [{"box": tuple(float(v) for v in b), "kind": self.classes[int(l) - 1], "score": float(s)}
                for b, l, s in zip(boxes, labels, scores) if 1 <= int(l) <= len(self.classes)]


# ---------------------------------------------------------------------------------------------- training
@dataclass
class DetTrainSettings:
    arch: str = "frcnn_mobilenet"
    epochs: int = 20
    batch_size: int = 8
    lr: float = 0.01                 # SGD with momentum; a short warm-up, then cosine decay
    val_split: float = 0.15
    hflip: bool = True
    color_jitter: float = 0.2

    def update(self, values: dict) -> "DetTrainSettings":
        for f in fields(self):
            if f.name in values:
                v = values[f.name]
                default = getattr(DetTrainSettings, f.name)
                v = type(default)(v) if not isinstance(default, bool) else bool(v)
                if f.name == "arch" and v not in ARCHS:
                    raise ValueError(f"detector must be one of {list(ARCHS)}")
                if f.name == "epochs":
                    v = max(1, min(100, v))
                if f.name == "batch_size":
                    v = max(1, min(32, v))
                setattr(self, f.name, v)
        return self

    def as_dict(self) -> dict:
        return asdict(self)


class _TorchDet(torch.utils.data.Dataset):
    """Images as uint8 tensors (colour changes happen on the GPU, in the training loop)."""

    def __init__(self, root, entries, train, cfg):
        self.root, self.entries, self.train, self.cfg = pathlib.Path(root), entries, train, cfg

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        bgr = cv2.imread(str(self.root / e["file"]), cv2.IMREAD_COLOR)
        img = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1)
        boxes = torch.tensor(e["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([CLASSES.index(k) + 1 for k in e["labels"]], dtype=torch.int64)
        if self.train and self.cfg.hflip and np.random.random() < 0.5:
            img = img.flip(-1)
            W = img.shape[-1]
            boxes = torch.stack([W - boxes[:, 2], boxes[:, 1], W - boxes[:, 0], boxes[:, 3]], 1) if len(boxes) else boxes
        return img, {"boxes": boxes, "labels": labels}


def _split(entries, val_split):
    entries = sorted(entries, key=lambda e: e["file"])
    n_val = int(round(len(entries) * val_split)) if val_split > 0 and len(entries) >= 20 else 0
    order = np.random.default_rng(0).permutation(len(entries))
    return [entries[i] for i in order[n_val:]], [entries[i] for i in order[:n_val]]


@torch.no_grad()
def evaluate(model, root, entries, dev, iou: float = 0.5, threshold: float = 0.5) -> dict:
    """mAP at IoU 0.5 (VOC style, all points) and precision / recall at the given score threshold."""
    model.eval()
    root = pathlib.Path(root)
    dets = {k: [] for k in CLASSES}     # class -> [(score, is_true_positive)]
    n_gt = {k: 0 for k in CLASSES}
    tp = fp = fn = 0
    for e in entries:
        bgr = cv2.imread(str(root / e["file"]), cv2.IMREAD_COLOR)
        out = model([_to_tensor(bgr, dev)])[0]
        gt = torch.tensor(e["boxes"], dtype=torch.float32).reshape(-1, 4).to(dev)
        gt_k = [k for k in e["labels"]]
        for k in gt_k:
            n_gt[k] += 1
        for ci, k in enumerate(CLASSES):
            sel = out["labels"] == ci + 1
            pb, ps = out["boxes"][sel], out["scores"][sel]
            g = gt[[j for j, kk in enumerate(gt_k) if kk == k]] if gt_k else gt[:0]
            used = torch.zeros(len(g), dtype=torch.bool, device=dev)
            order = torch.argsort(ps, descending=True)
            ious = torchvision.ops.box_iou(pb, g) if len(g) and len(pb) else None
            for j in order.tolist():
                hit = False
                if ious is not None:
                    row = ious[j].clone()
                    row[used] = -1
                    best = int(torch.argmax(row))
                    if row[best] >= iou:
                        used[best] = True
                        hit = True
                dets[k].append((float(ps[j]), hit))
                if ps[j] >= threshold:
                    tp += hit
                    fp += not hit
            fn += int((~used).sum()) if len(g) else 0
    aps = {}
    for k in CLASSES:
        if n_gt[k] == 0:
            continue
        d = sorted(dets[k], key=lambda t: -t[0])
        tps = np.cumsum([1 if h else 0 for _, h in d])
        fps = np.cumsum([0 if h else 1 for _, h in d])
        rec = tps / n_gt[k] if len(d) else np.zeros(0)
        prec = tps / np.maximum(1, tps + fps) if len(d) else np.zeros(0)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
        aps[k] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    # fn above counts every unmatched true box, including ones only found below the threshold
    found = sum(1 for k in dets for s, h in dets[k] if h and s >= threshold)
    total = sum(n_gt.values())
    return {"map50": float(np.mean(list(aps.values()))) if aps else None, "ap": aps,
            "precision": tp / max(1, tp + fp), "recall": found / max(1, total), "boxes": total}


class DetTrainer:
    """Fine-tunes a COCO-pretrained torchvision detector in a background thread."""

    def __init__(self, dataset: DetDataset, model_path, settings: DetTrainSettings, on_progress=None, on_done=None,
                 on_epoch=None):
        self.dataset, self.model_path, self.settings = dataset, pathlib.Path(model_path), settings
        self.on_progress, self.on_done, self.on_epoch = on_progress, on_done, on_epoch
        self.stop_requested = False
        self.result: dict = {}
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        cfg = self.settings
        try:
            entries = self.dataset.entries()
            if len(entries) < 20:
                raise ValueError(f"only {len(entries)} images: collect at least 20 (better 300+) first")
            train_e, val_e = _split(entries, cfg.val_split)
            ds = _TorchDet(self.dataset.images, train_e, True, cfg)
            loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=len(ds) > cfg.batch_size,
                                                 collate_fn=lambda b: tuple(zip(*b)))
            dev = device()
            j = cfg.color_jitter
            jitter = torchvision.transforms.ColorJitter(j, j, j, min(0.5, j / 4)) if j > 0 else None
            model = build_model(cfg.arch, len(CLASSES), pretrained=True).to(dev)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.SGD(params, lr=cfg.lr, momentum=0.9, weight_decay=1e-4)
            total = cfg.epochs * len(loader)
            warm = min(100, max(1, total // 10))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + np.cos(np.pi * (i - warm) / max(1, total - warm))))
            t0 = time.time()
            loss_avg = None
            step = 0
            for epoch in range(cfg.epochs):
                model.train()
                for images, targets in loader:
                    if self.stop_requested:
                        break
                    images = [im.to(dev, non_blocking=True).float() / 255 for im in images]
                    if jitter is not None:
                        images = [jitter(im) for im in images]
                    targets = [{k: v.to(dev) for k, v in t.items()} for t in targets]
                    losses = model(images, targets)
                    loss = sum(losses.values())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("the loss became infinite: lower the learning rate")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 10.0)
                    opt.step()
                    sched.step()
                    step += 1
                    lv = loss.item()
                    loss_avg = lv if loss_avg is None else 0.9 * loss_avg + 0.1 * lv
                    if self.on_progress:
                        self.on_progress(step / total * cfg.epochs, cfg.epochs, loss_avg)
                if self.stop_requested:
                    break
                if self.on_epoch:
                    self.on_epoch(epoch + 1, loss_avg)
            if loss_avg is None:
                raise InterruptedError("stopped before any training: nothing saved")
            metrics = evaluate(model, self.dataset.images, val_e, dev) if val_e else {}
            tmp = self.model_path.with_suffix(".tmp")  # the app may load the detector at any moment: replace it whole
            torch.save({"arch": cfg.arch, "classes": CLASSES, "state_dict": model.state_dict()}, tmp)
            os.replace(tmp, self.model_path)
            self.result = dict(arch=cfg.arch, images=len(train_e), val_images=len(val_e), loss=loss_avg,
                               map50=metrics.get("map50"), ap=metrics.get("ap"), precision=metrics.get("precision"),
                               recall=metrics.get("recall"), seconds=round(time.time() - t0, 1),
                               stopped_early=self.stop_requested, settings=cfg.as_dict(),
                               saved=time.strftime("%H:%M"))
            self.model_path.with_suffix(".json").write_text(json.dumps(self.result, indent=1))
            if self.on_done:
                m = self.result["map50"]
                self.on_done(True, f"saved {ARCHS[cfg.arch]['label']}: {len(train_e)} images, "
                                   + (f"mAP@0.5 {m:.2f} on {len(val_e)} held-back images, " if m is not None else "")
                                   + f"{time.time() - t0:.0f} s" + (" (stopped early)" if self.stop_requested else ""))
        except InterruptedError as ex:
            if self.on_done:
                self.on_done(False, str(ex))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if self.on_done:
                self.on_done(False, "out of GPU memory: use a smaller batch size")
        except Exception as ex:
            import traceback
            traceback.print_exc()
            if self.on_done:
                self.on_done(False, f"training failed: {ex}")
