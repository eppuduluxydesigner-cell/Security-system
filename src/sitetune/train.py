"""train: fine-tune the detector on labelled train-split frames; keep the best epoch by validation mAP@0.5."""

from __future__ import annotations

import json
import platform
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torchvision

from . import __version__
from .augment import augment
from .config import class_list, dump, load_config
from .detector import ProjectDetector, build_finetune_model, load_frame, pick_device
from .ingest import load_manifest
from .labels import load_labels
from .metrics import FrameEval, apply_matching, per_class_metrics
from .project import Project, SitetuneError, write_json


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


class FrameDataset(torch.utils.data.Dataset):
    def __init__(self, project: Project, frames: list[dict], labels: dict, class_to_label: dict,
                 aug_cfg: dict | None, gen: torch.Generator | None):
        self.project, self.frames, self.labels = project, frames, labels
        self.class_to_label, self.aug_cfg, self.gen = class_to_label, aug_cfg, gen

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        fr = self.frames[i]
        lab = self.labels[fr["frame_id"]]
        img = load_frame(self.project.root / fr["path"])
        boxes = torch.tensor(lab["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([self.class_to_label[c] for c in lab["classes"]], dtype=torch.int64)
        if self.aug_cfg is not None:
            img, boxes = augment(img, boxes, self.aug_cfg, self.gen)
        return img, {"boxes": boxes, "labels": labels}


def _collate(batch):
    return tuple(zip(*batch))


def frames_for_split(project: Project, split: str) -> tuple[list[dict], dict]:
    labels = load_labels(project)
    frames = [f for f in load_manifest(project) if f["split"] == split and f["frame_id"] in labels]
    return frames, labels


def make_frame_evals(frames: list[dict], labels: dict, preds: list[dict]) -> list[FrameEval]:
    out = []
    for fr, p in zip(frames, preds):
        lab = labels[fr["frame_id"]]
        out.append(FrameEval(fr["frame_id"], fr["clip_id"], fr["timestamp_s"], lab["boxes"], lab["classes"],
                             p["boxes"], p["scores"], p["classes"]))
    return out


def val_map(det: ProjectDetector, project: Project, frames: list[dict], labels: dict, classes: list[str],
            iou: float) -> tuple[float | None, dict]:
    if not frames:
        return None, {}
    evals = make_frame_evals(frames, labels, det.predict_paths([project.root / f["path"] for f in frames]))
    apply_matching(evals, iou)
    pc = per_class_metrics(evals, classes, None)
    aps = [v["ap50"] for v in pc.values() if v["ap50"] is not None]
    return (float(np.mean(aps)) if aps else None), {c: v["ap50"] for c, v in pc.items()}


def train(project: Project, log=print) -> Path:
    cfg = load_config(project.config_path)
    tcfg = cfg["train"]
    classes = class_list(cfg)
    class_to_label = {c: i + 1 for i, c in enumerate(classes)}
    gen = seed_everything(int(tcfg["seed"]))
    device = pick_device(tcfg["device"])

    train_frames, labels = frames_for_split(project, "train")
    val_frames, _ = frames_for_split(project, "val")
    if not train_frames:
        raise SitetuneError("no labelled frames in the train split; label some and run `sitetune import`")
    if not val_frames:
        raise SitetuneError("no labelled frames in the validation split; the best epoch cannot be chosen")
    bad = {c for f in train_frames + val_frames for c in labels[f["frame_id"]]["classes"] if c not in class_to_label}
    if bad:
        raise SitetuneError(f"labels use classes not in project.yaml: {sorted(bad)}; re-run `sitetune import`")

    run_dir = project.runs_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config_used.yaml").write_text(dump(cfg), encoding="utf-8")
    shutil.copyfile(project.config_path, run_dir / "project.yaml.original")

    ds = FrameDataset(project, train_frames, labels, class_to_label, tcfg["augment"], gen)
    loader = torch.utils.data.DataLoader(ds, batch_size=int(tcfg["batch_size"]), shuffle=True,
                                         num_workers=int(tcfg["num_workers"]), collate_fn=_collate,
                                         generator=gen, drop_last=False)
    model = build_finetune_model(cfg["model"]["arch"], len(classes), cfg["evaluate"]["score_floor"]).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if tcfg["optimizer"] == "adamw":
        opt = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    elif tcfg["optimizer"] == "sgd":
        opt = torch.optim.SGD(params, lr=tcfg["lr"], momentum=tcfg["momentum"], weight_decay=tcfg["weight_decay"])
    else:
        raise SitetuneError("train.optimizer must be sgd or adamw")
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=list(tcfg["lr_drop_epochs"]), gamma=0.1)
    warmup = max(0, int(tcfg["warmup_iters"]))

    n_boxes = sum(len(labels[f["frame_id"]]["boxes"]) for f in train_frames)
    log(f"  device {device}, {len(train_frames)} train frames ({n_boxes} boxes), {len(val_frames)} val frames, "
        f"{tcfg['epochs']} epochs, run {run_dir.name}")
    det = ProjectDetector(model, {i + 1: c for i, c in enumerate(classes)}, device, "training")
    best, best_epoch, best_vmap, it = -float("inf"), None, None, 0
    log_path = run_dir / "train_log.jsonl"
    t0 = time.time()
    for epoch in range(1, int(tcfg["epochs"]) + 1):
        model.train()
        sums, n = {}, 0
        for imgs, targets in loader:
            if it < warmup:
                for g in opt.param_groups:
                    g["lr"] = tcfg["lr"] * (0.001 + 0.999 * it / warmup)
            elif it == warmup:
                for g in opt.param_groups:
                    g["lr"] = tcfg["lr"] * (0.1 ** sum(1 for m in tcfg["lr_drop_epochs"] if m < epoch))
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            losses = model(imgs, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise SitetuneError(f"training diverged at epoch {epoch} (loss {loss.item()}); lower train.lr")
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            sums["loss"] = sums.get("loss", 0.0) + float(loss)
            n += 1
            it += 1
        sched.step()
        vmap, vper = val_map(det, project, val_frames, labels, classes, cfg["evaluate"]["iou_threshold"])
        model.train()
        row = {"epoch": epoch, **{k: v / max(n, 1) for k, v in sums.items()},
               "lr": opt.param_groups[0]["lr"], "val_map50": vmap, "val_ap50": vper,
               "elapsed_s": round(time.time() - t0, 1)}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        score = vmap if vmap is not None else -float(row["loss"])  # no val boxes at all: fall back to train loss
        improved = score > best
        if improved:
            best, best_epoch, best_vmap = score, epoch, vmap
        ckpt = {"model_state": model.state_dict(), "arch": cfg["model"]["arch"], "classes": classes,
                "epoch": epoch, "val_map50": vmap}
        torch.save(ckpt, run_dir / "last.pt")
        if improved:
            torch.save(ckpt, run_dir / "best.pt")
        vtxt = f"{vmap:.3f}" if vmap is not None else "n/a"
        log(f"  epoch {epoch:3d}  loss {row['loss']:.3f}  val mAP@0.5 {vtxt}{'  *best' if improved else ''}"
            f"  ({row['elapsed_s']:.0f}s)")

    write_json(run_dir / "run.json", {
        "run": run_dir.name, "best_epoch": best_epoch,
        "best_val_map50": best_vmap,
        "selection": "highest validation mAP@0.5 (mean over classes with validation boxes)",
        "train_frames": len(train_frames), "train_boxes": n_boxes, "val_frames": len(val_frames),
        "classes": classes, "arch": cfg["model"]["arch"], "seed": tcfg["seed"], "device": str(device),
        "duration_s": round(time.time() - t0, 1),
        "versions": {"sitetune": __version__, "torch": torch.__version__, "torchvision": torchvision.__version__,
                     "python": platform.python_version()},
    })
    (project.runs_dir / "LATEST").write_text(run_dir.name, encoding="utf-8")
    log(f"  best epoch {best_epoch}; saved {project.rel(run_dir / 'best.pt')}")
    return run_dir
