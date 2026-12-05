"""64-bit DCT perceptual hash (the classic pHash construction), numpy only."""

from __future__ import annotations

import numpy as np
from PIL import Image

_N = 32  # resize side
_K = 8   # low-frequency block kept


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] = np.sqrt(1.0 / n)
    return m


_D = _dct_matrix(_N)


def phash(image: Image.Image | np.ndarray) -> int:
    """Return a 64-bit perceptual hash as a Python int."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    g = np.asarray(image.convert("L").resize((_N, _N), Image.Resampling.LANCZOS), dtype=np.float64)
    coeffs = _D @ g @ _D.T
    block = coeffs[:_K, :_K].flatten()
    median = np.median(block[1:])  # exclude the DC term from the median
    bits = block > median
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
