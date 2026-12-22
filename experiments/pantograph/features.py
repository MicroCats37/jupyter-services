"""Shared RGB preparation and signed directional gradients for V2/V3."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
from typing import Any

import numpy as np

from .config import MultiProfileConfig


@dataclass(frozen=True)
class SharedFeatures:
    original: Any
    gray: Any
    gradient_x: Any
    gradient_y: Any
    horizontal: Any
    vertical: Any
    roi_xyxy: tuple[int, int, int, int]
    backend: str


def _is_torch(value: Any) -> bool:
    return hasattr(value, "dim") and hasattr(value, "detach")


def to_numpy(value: Any) -> np.ndarray:
    if _is_torch(value):
        return value.detach().to("cpu").float().numpy()
    return np.asarray(value)


def _normalized_pixels(frame: Any) -> tuple[Any, str]:
    if _is_torch(frame):
        pixels = frame
        if pixels.dim() == 3:
            pixels = pixels.unsqueeze(0)
        if pixels.dim() != 4 or pixels.shape[0] != 1 or pixels.shape[1] not in (1, 3):
            raise ValueError("frame must have CHW or 1CHW shape with one or three channels")
        if str(pixels.dtype).endswith("uint8"):
            pixels = pixels.float() / 255.0
        elif pixels.is_floating_point():
            pixels = pixels.float()
            low, high = float(pixels.min().item()), float(pixels.max().item())
            if low < 0.0 or high > 1.0:
                raise ValueError("floating point RGB input must be inside [0, 1]")
        else:
            raise TypeError("frame dtype must be uint8 or floating point")
        return pixels, f"torch:{pixels.device}"

    pixels = np.asarray(frame)
    if pixels.ndim == 3:
        pixels = pixels[None]
    if pixels.ndim != 4 or pixels.shape[0] != 1 or pixels.shape[1] not in (1, 3):
        raise ValueError("frame must have CHW or 1CHW shape with one or three channels")
    if pixels.dtype == np.uint8:
        pixels = pixels.astype(np.float32) / 255.0
    elif np.issubdtype(pixels.dtype, np.floating):
        pixels = pixels.astype(np.float32, copy=False)
        if not np.isfinite(pixels).all() or pixels.min() < 0.0 or pixels.max() > 1.0:
            raise ValueError("floating point RGB input must be finite and inside [0, 1]")
    else:
        raise TypeError("frame dtype must be uint8 or floating point")
    return pixels, "numpy"


def extract_shared_features(frame: Any, config: MultiProfileConfig) -> SharedFeatures:
    """Return one shared feature set; coordinates remain in the source frame."""

    pixels, backend = _normalized_pixels(frame)
    height, width = int(pixels.shape[-2]), int(pixels.shape[-1])
    x, y, roi_width, roi_height = config.roi
    x0, y0 = int(x * width), int(y * height)
    x1 = min(width, max(x0 + 1, int(math.ceil((x + roi_width) * width))))
    y1 = min(height, max(y0 + 1, int(math.ceil((y + roi_height) * height))))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError("configured ROI is too small")
    crop = pixels[..., y0:y1, x0:x1]

    if _is_torch(crop):
        gray = crop[:, 0] if crop.shape[1] == 1 else (
            0.299 * crop[:, 0] + 0.587 * crop[:, 1] + 0.114 * crop[:, 2]
        )
        try:
            kornia = importlib.import_module("kornia")
        except ImportError:
            gradient_y, gradient_x = gray.gradient(dim=(-2, -1))
        else:
            gradients = kornia.filters.spatial_gradient(
                gray[:, None], mode="sobel", order=1, normalized=True
            )
            gradient_x = gradients[:, 0, 0]
            gradient_y = gradients[:, 0, 1]
            backend = f"{backend}:kornia_sobel"
        gray = gray[0]
        gradient_x = gradient_x[0]
        gradient_y = gradient_y[0]
    else:
        gray = crop[:, 0] if crop.shape[1] == 1 else (
            0.299 * crop[:, 0] + 0.587 * crop[:, 1] + 0.114 * crop[:, 2]
        )
        gradient_y, gradient_x = np.gradient(gray[0])
        gray = gray[0]

    return SharedFeatures(
        original=pixels[0],
        gray=gray,
        gradient_x=gradient_x,
        gradient_y=gradient_y,
        horizontal=abs(gradient_y),
        vertical=abs(gradient_x),
        roi_xyxy=(x0, y0, x1, y1),
        backend=backend,
    )


__all__ = ["SharedFeatures", "extract_shared_features", "to_numpy"]
