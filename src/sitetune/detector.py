"""Model construction, checkpoint loading and batched prediction (torchvision Faster R-CNN, BSD-3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models import detection as tvd
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import batched_nms

from .project import SitetuneError

_BUILDERS = {
    "fasterrcnn_mobilenet_v3_large_320_fpn": (tvd.fasterrcnn_mobilenet_v3_large_320_fpn,
                                              tvd.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT),
    "fasterrcnn_mobilenet_v3_large_fpn": (tvd.fasterrcnn_mobilenet_v3_large_fpn,
                                          tvd.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
    "fasterrcnn_resnet50_fpn_v2": (tvd.fasterrcnn_resnet50_fpn_v2, tvd.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
}


def pick_device(name: str = "auto") -> torch.device:
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise SitetuneError("train.device is 'cuda' but no CUDA GPU is available")
        return torch.device("cuda")
    return torch.device("cpu")


def build_coco_model(arch: str, score_floor: float) -> tuple[torch.nn.Module, list[str]]:
    """The generic COCO-pretrained detector, as shipped. Returns (model, COCO category names by label index)."""
    builder, weights = _BUILDERS[arch]
    model = builder(weights=weights, box_score_thresh=score_floor, box_detections_per_img=100)
    return model, list(weights.meta["categories"])


def build_finetune_model(arch: str, num_classes: int, score_floor: float, pretrained: bool = True) -> torch.nn.Module:
    """COCO-pretrained detector with a new box head for `num_classes` project classes (+ background)."""
    builder, weights = _BUILDERS[arch]
    model = builder(weights=weights if pretrained else None, weights_backbone=None,
                    box_score_thresh=score_floor, box_detections_per_img=100)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model


def load_run_model(run_dir: Path, score_floor: float, device: torch.device) -> tuple[torch.nn.Module, list[str], dict]:
    ckpt_path = run_dir / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_finetune_model(ckpt["arch"], len(ckpt["classes"]), score_floor, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, list(ckpt["classes"]), ckpt


def image_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL ('RGB' or single-channel 'L' thermal) -> float tensor [3, H, W] in [0, 1]."""
    t = TF.to_tensor(img)
    if t.shape[0] == 1:
        t = t.expand(3, -1, -1).clone()
    return t


def load_frame(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        return image_to_tensor(im.convert("L") if im.mode in ("L", "I;16", "I") else im.convert("RGB"))


@torch.no_grad()
def predict(model: torch.nn.Module, tensors: list[torch.Tensor], device: torch.device,
            batch_size: int = 4) -> list[dict]:
    """Run the model; returns numpy dicts with boxes [N,4] xyxy px, scores [N], labels [N] (model label ids)."""
    model.eval()
    out = []
    for i in range(0, len(tensors), batch_size):
        batch = [t.to(device) for t in tensors[i:i + batch_size]]
        for p in model(batch):
            out.append({"boxes": p["boxes"].cpu().numpy().astype(np.float64),
                        "scores": p["scores"].cpu().numpy().astype(np.float64),
                        "labels": p["labels"].cpu().numpy().astype(np.int64)})
    return out


class ProjectDetector:
    """Uniform interface over our fine-tuned model and the COCO baseline: predictions in project class names."""

    def __init__(self, model: torch.nn.Module, label_names: dict[int, str], device: torch.device, name: str):
        self.model = model
        self.label_names = label_names  # model label id -> project class name (unmapped ids are dropped)
        self.device = device
        self.name = name

    @classmethod
    def from_run(cls, run_dir: Path, score_floor: float, device: torch.device) -> "ProjectDetector":
        model, classes, _ = load_run_model(run_dir, score_floor, device)
        return cls(model, {i + 1: c for i, c in enumerate(classes)}, device, f"fine-tuned ({run_dir.name})")

    @classmethod
    def coco_baseline(cls, arch: str, coco_class_map: dict[str, list[str]], score_floor: float,
                      device: torch.device) -> "ProjectDetector":
        model, cats = build_coco_model(arch, score_floor)
        model.to(device).eval()
        lookup = {}
        for project_cls, coco_names in (coco_class_map or {}).items():
            for n in coco_names:
                if n not in cats:
                    raise SitetuneError(f"baseline.coco_class_map: '{n}' is not a COCO class name")
                lookup[cats.index(n)] = project_cls
        return cls(model, lookup, device, "generic pretrained (COCO)")

    def predict_paths(self, paths: list[Path]) -> list[dict]:
        """Returns per image: {'boxes': [[x1,y1,x2,y2]], 'scores': [..], 'classes': [name, ..]}."""
        out = []
        for i in range(0, len(paths), 16):
            preds = predict(self.model, [load_frame(p) for p in paths[i:i + 16]], self.device)
            out.extend(self._convert(p) for p in preds)
        return out

    def predict_tensors(self, tensors: list[torch.Tensor]) -> list[dict]:
        return [self._convert(p) for p in predict(self.model, tensors, self.device)]

    def _convert(self, p: dict) -> dict:
        keep = [i for i, lab in enumerate(p["labels"]) if int(lab) in self.label_names]
        if keep:
            # Several COCO classes can map to one project class (car, truck -> vehicle). The model's own NMS
            # is per COCO class, so suppress overlaps again per *project* class; a no-op for our own model.
            names = sorted({self.label_names[int(p["labels"][i])] for i in keep})
            idx = torch.tensor([names.index(self.label_names[int(p["labels"][i])]) for i in keep])
            kept = batched_nms(torch.as_tensor(p["boxes"][keep]), torch.as_tensor(p["scores"][keep]), idx, 0.5)
            keep = [keep[int(k)] for k in kept]
        return {"boxes": [[float(v) for v in p["boxes"][i]] for i in keep],
                "scores": [float(p["scores"][i]) for i in keep],
                "classes": [self.label_names[int(p["labels"][i])] for i in keep]}
