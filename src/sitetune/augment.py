"""Augmentations for outdoor industrial footage, written in torch (no extra dependency).

All randomness comes from the passed torch.Generator so training is reproducible.
Images are float tensors [3, H, W] in [0, 1]; boxes are [N, 4] xyxy pixels.
"""

from __future__ import annotations

import torch
import torchvision.transforms.functional as TF


def _u(gen: torch.Generator, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo + (hi - lo) * float(torch.rand(1, generator=gen))


def augment(img: torch.Tensor, boxes: torch.Tensor, cfg: dict, gen: torch.Generator):
    _, h, w = img.shape
    if _u(gen) < cfg.get("hflip_p", 0.0):
        img = img.flip(-1)
        if len(boxes):
            boxes = boxes.clone()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

    if _u(gen) < cfg.get("color_p", 0.0):
        b, c = cfg.get("brightness", 0.0), cfg.get("contrast", 0.0)
        img = img * _u(gen, 1 - b, 1 + b)                       # brightness: day/night, auto-exposure
        mean = img.mean()
        img = (img - mean) * _u(gen, 1 - c, 1 + c) + mean        # contrast: glare, overcast

    if _u(gen) < cfg.get("haze_p", 0.0):
        # Atmospheric scattering: I = J * t + A * (1 - t). Covers dust, smoke and distance haze.
        t = _u(gen, 0.55, 0.9)
        airlight = _u(gen, 0.7, 1.0)
        img = img * t + airlight * (1 - t)

    if _u(gen) < cfg.get("blur_p", 0.0):
        k = 3 if _u(gen) < 0.5 else 5                            # motion, focus, heat shimmer
        img = TF.gaussian_blur(img, [k, k], [_u(gen, 0.3, 1.6)] * 2)

    if _u(gen) < cfg.get("noise_p", 0.0):
        std = _u(gen, 0.01, 0.05)                                # sensor noise, low light, thermal NETD
        img = img + torch.randn(img.shape, generator=gen) * std

    return img.clamp(0.0, 1.0), boxes
