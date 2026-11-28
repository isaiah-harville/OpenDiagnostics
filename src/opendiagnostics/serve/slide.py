"""A slide region through the run's own tiling, frozen encoder and attention MIL head.

The steps are the ones ``extract_slide`` runs on a whole slide: an Otsu tissue mask made at
the run's ``mask_downsample``, ``tile_grid`` with its ``patch_size`` and ``min_tissue``,
the encoder and ``encoder_transform``, ``pool``, and features stored as float16. The
region is taken to be at the run's ``patch_level``, and pyramid levels to halve, as in the
CAMELYON scans, so the mask is made at ``mask_downsample / 2 ** patch_level`` of the
region. The result is a region-level score and says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from monai.transforms import ForegroundMask
from PIL import Image

from opendiagnostics.data import SlideFeatureDataModule
from opendiagnostics.data.slides import pool, tile_grid
from opendiagnostics.modules import SlideClassifier
from opendiagnostics.serve import render
from opendiagnostics.serve.models import REGION_NOTE, ServedModel
from opendiagnostics.serve.predict import decisions, shown
from opendiagnostics.serve.uploads import Raster, Upload, UploadError

MAX_TILES = 1024
SHOWN_SIDE = 1024


def tissue_tiles(image: Image.Image, data: SlideFeatureDataModule) -> np.ndarray:
    """Top-left ``(y, x)`` of every tile with enough tissue, in region pixels."""
    settings = data.extraction
    width, height = image.size
    down = max(1.0, settings.mask_downsample / 2**settings.patch_level)
    thumbnail = image.resize((max(1, round(width / down)), max(1, round(height / down))))
    channels_first = np.asarray(thumbnail).transpose(2, 0, 1)
    mask = np.squeeze(np.asarray(ForegroundMask(hsv_threshold={"S": "otsu"})(channels_first))) > 0
    return tile_grid(mask, (height, width), settings.patch_size, settings.min_tissue)


@torch.no_grad()
def region(model: ServedModel, upload: Upload) -> dict[str, Any]:
    module, data, encoder = model.module, model.data, model.encoder
    assert isinstance(module, SlideClassifier)
    assert isinstance(data, SlideFeatureDataModule)
    assert encoder is not None
    if not isinstance(upload, Raster):
        raise UploadError(422, f"{model.id} reads a slide region as PNG, JPEG or TIFF")
    image = upload.image.convert("RGB")
    coords = tissue_tiles(image, data)
    size = data.extraction.patch_size
    if not len(coords):
        raise UploadError(422, f"found no {size}-pixel tiles of tissue in the region")
    if len(coords) > MAX_TILES:
        raise UploadError(
            413, f"the region holds {len(coords)} tissue tiles; send at most {MAX_TILES}"
        )
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    features = []
    for start in range(0, len(coords), data.extraction.batch_size):
        batch = torch.stack(
            [
                pixels[:, y : y + size, x : x + size]
                for y, x in coords[start : start + data.extraction.batch_size]
            ]
        )
        tiles = batch.float() / 255
        if data.encoder_transform is not None:
            tiles = data.encoder_transform(tiles)
        features.append(pool(encoder(tiles)).half())
    bag = torch.cat(features).float()[None]
    attention: list[torch.Tensor] = []
    hook = None
    scorer = getattr(module.network, "attention", None)
    if isinstance(scorer, torch.nn.Module):
        hook = scorer.register_forward_hook(lambda _m, _i, out: attention.append(out.detach()))
    try:
        probs = module.probabilities(bag)[0].tolist()
    finally:
        if hook is not None:
            hook.remove()
    decided = decisions(model, probs)
    decided.pop("label")
    height, width = image.height, image.width
    shown_size = render.display_size(height, width, min(SHOWN_SIDE, max(height, width)))
    picture = np.asarray(image.resize((shown_size[1], shown_size[0])))
    overlay = None
    if attention:
        weights = torch.softmax(attention[0][0, :, 0], dim=0)
        weights = weights / weights.max()
        heat = torch.zeros(shown_size)
        scale = shown_size[0] / height
        for (y, x), weight in zip(coords, weights.tolist(), strict=True):
            top, left = round(y * scale), round(x * scale)
            heat[
                top : top + max(1, round(size * scale)), left : left + max(1, round(size * scale))
            ] = weight
        overlay = render.png(render.heat_layer(heat))
    return {
        "image": shown(render.png(picture), overlay, shown_size),
        "classification": decided,
        "notes": [REGION_NOTE, f"{len(coords)} tissue tiles of {size} pixels."],
    }
