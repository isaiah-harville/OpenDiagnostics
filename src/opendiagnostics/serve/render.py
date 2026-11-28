"""Pictures for a prediction: the input as the model saw it, and transparent overlays laid
on top of it in the browser (an attribution heat map, predicted classes, tile attention).

Every image is re-encoded as a PNG without metadata, so nothing from an upload's headers
leaves the server.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

HEAT_ALPHA = 0.65
MASK_ALPHA = 0.45
DISPLAY_SIDE = 256
MAX_SLICES = 160
# One colour per class after the background, repeated when there are more classes.
PALETTE = (
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
)


def png(pixels: np.ndarray | torch.Tensor) -> str:
    """``uint8`` pixels shaped ``(H, W)``, ``(H, W, 3)`` or ``(H, W, 4)`` as a data URL."""
    array = pixels.numpy() if isinstance(pixels, torch.Tensor) else pixels
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(buffer, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def gray(image: torch.Tensor) -> torch.Tensor:
    """A ``[0, 1]`` image ``(C, H, W)`` as ``uint8 (H, W)`` or ``(H, W, 3)`` for three channels."""
    image = image[:3] if image.shape[0] >= 3 else image[:1]
    pixels = (image.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0)
    return pixels[..., 0] if pixels.shape[-1] == 1 else pixels


def heat_layer(heat: torch.Tensor) -> np.ndarray:
    """A ``[0, 1]`` heat map ``(H, W)`` as RGBA, from transparent to yellow-red, so laid over
    the input it matches the blended figures in the lab notebook."""
    heat = heat.clamp(0, 1).numpy()
    layer = np.zeros((*heat.shape, 4), np.uint8)
    layer[..., 0] = 255
    layer[..., 1] = np.round(heat * 255)
    layer[..., 3] = np.round(heat * HEAT_ALPHA * 255)
    return layer


def class_layer(labels: torch.Tensor) -> np.ndarray:
    """Class indices ``(H, W)`` as RGBA, background transparent."""
    labels = labels.numpy()
    layer = np.zeros((*labels.shape, 4), np.uint8)
    for k in range(1, int(labels.max(initial=0)) + 1):
        where = labels == k
        layer[where, :3] = PALETTE[(k - 1) % len(PALETTE)]
        layer[where, 3] = round(MASK_ALPHA * 255)
    return layer


def color(k: int) -> str:
    red, green, blue = PALETTE[(k - 1) % len(PALETTE)]
    return f"#{red:02x}{green:02x}{blue:02x}"


def resize(image: torch.Tensor, size: tuple[int, int], labels: bool = False) -> torch.Tensor:
    """A ``(..., H, W)`` image or label map resized to ``size``."""
    if tuple(image.shape[-2:]) == size:
        return image
    flat = image.reshape(-1, 1, *image.shape[-2:]).float()
    mode = "nearest" if labels else "bilinear"
    out = F.interpolate(flat, size=size, mode=mode, **({} if labels else {"antialias": True}))
    out = out.reshape(*image.shape[:-2], *size)
    return out.round().to(image.dtype) if labels else out


def display_size(height: int, width: int, side: int = DISPLAY_SIDE) -> tuple[int, int]:
    """The shown size: the longer side at ``side`` pixels."""
    factor = side / max(height, width)
    return max(1, round(height * factor)), max(1, round(width * factor))


@dataclass(frozen=True)
class Axial:
    """How a RAS volume ``(C, X, Y, Z)`` is shown: every ``stride``-th axial slice, rotated
    anterior up, at ``size`` pixels."""

    shape: tuple[int, int, int]
    stride: int
    size: tuple[int, int]

    @classmethod
    def of(cls, shape: tuple[int, ...]) -> Axial:
        x, y, z = (int(v) for v in shape[-3:])
        stride = max(1, -(-z // MAX_SLICES))
        return cls((x, y, z), stride, display_size(y, x))

    @property
    def indices(self) -> range:
        return range(0, self.shape[2], self.stride)

    def slice(self, volume: torch.Tensor, index: int, labels: bool = False) -> torch.Tensor:
        """Axial slice ``index`` of an ``(X, Y, Z)`` volume, anterior up, at ``size``."""
        return resize(volume[..., index].T.flip(0), self.size, labels)

    def box(self, box: list[float]) -> dict[str, float | int]:
        """A voxel box ``(x1, y1, z1, x2, y2, z2)`` in shown pixels and shown slices."""
        x, y, _ = self.shape
        sx, sy = self.size[1] / x, self.size[0] / y
        x1, y1, z1, x2, y2, z2 = box
        first = max(0, int(np.ceil((z1 - 0.5) / self.stride)))
        last = min(len(self.indices) - 1, int(np.floor((z2 - 0.5) / self.stride)))
        return {
            "x1": x1 * sx,
            "y1": (y - y2) * sy,
            "x2": x2 * sx,
            "y2": (y - y1) * sy,
            "first_slice": min(first, len(self.indices) - 1),
            "last_slice": max(last, min(first, len(self.indices) - 1)),
        }


def window(image: torch.Tensor) -> torch.Tensor:
    """Scale to ``[0, 1]`` between the 1st and 99th percentiles, for showing a volume whose
    intensities are not already in that range."""
    sample = image.flatten()
    if sample.numel() > 1_000_000:
        sample = sample[:: sample.numel() // 1_000_000]
    low, high = torch.quantile(sample.float(), torch.tensor([0.01, 0.99]))
    return ((image - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
