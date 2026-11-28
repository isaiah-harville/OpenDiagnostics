"""Detection: 2D boxes from a torchvision detector, 3D boxes from MONAI's RetinaNet."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from monai.utils import convert_to_tensor

from opendiagnostics.data.base import prepare
from opendiagnostics.data.volumes import voxel_boxes_to_world
from opendiagnostics.modules import ObjectDetector, VolumeDetector
from opendiagnostics.serve import render
from opendiagnostics.serve.models import ServedModel
from opendiagnostics.serve.predict import image_input, preprocessed, shown
from opendiagnostics.serve.uploads import Upload

MAX_BOXES = 100
SHOWN_SIDE = 1024
NO_BOXES = {"boxes": np.zeros((0, 4), np.float32), "labels": np.zeros(0, np.int64)}


def detect(model: ServedModel, upload: Upload) -> dict[str, Any]:
    if model.info.spatial_dims == 3:
        return _volume(model, upload)
    return _image(model, upload)


def _ranked(scores: torch.Tensor) -> list[int]:
    return torch.argsort(scores, descending=True)[:MAX_BOXES].tolist()


@torch.no_grad()
def _image(model: ServedModel, upload: Upload) -> dict[str, Any]:
    module = model.module
    assert isinstance(module, ObjectDetector)
    raw = image_input(model, upload)
    model_input, _ = prepare(raw, NO_BOXES, model.transform, "detection")
    output = module.network([model_input])[0]
    height, width = (int(v) for v in raw.shape[-2:])
    size = (height, width)
    if max(size) > SHOWN_SIDE or min(size) < 224:
        size = render.display_size(height, width, SHOWN_SIDE if max(size) > SHOWN_SIDE else 512)
    sx, sy = size[1] / model_input.shape[-1], size[0] / model_input.shape[-2]
    names = model.info.class_names
    boxes = []
    for k in _ranked(output["scores"]):
        x1, y1, x2, y2 = output["boxes"][k].float().tolist()
        boxes.append(
            {
                "label": names[int(output["labels"][k]) - 1],
                "score": float(output["scores"][k]),
                "x1": x1 * sx,
                "y1": y1 * sy,
                "x2": x2 * sx,
                "y2": y2 * sy,
            }
        )
    picture = render.png(render.gray(render.resize(raw, size)))
    return {"image": shown(picture, None, size), "boxes": boxes}


@torch.no_grad()
def _volume(model: ServedModel, upload: Upload) -> dict[str, Any]:
    module = model.module
    assert isinstance(module, VolumeDetector)
    image = preprocessed(model, upload)
    volume = convert_to_tensor(image, track_meta=False).float()
    output = module.network([volume], use_inferer=module.use_inferer)[0]
    voxel = output[module.network.target_box_key].detach().double().cpu()
    scores = output[module.network.pred_score_key].detach().float().cpu()
    world = voxel_boxes_to_world(voxel, torch.as_tensor(image.affine, dtype=torch.float64))
    axial = render.Axial.of(tuple(volume.shape))
    name = model.info.class_names[0]
    boxes = [
        {"label": name, "score": float(scores[k])}
        | axial.box(voxel[k].tolist())
        | {"world_mm": [round(v, 1) for v in world[k].tolist()]}
        for k in _ranked(scores)
    ]
    inputs = [render.png(render.gray(axial.slice(volume[0], z)[None])) for z in axial.indices]
    middle = len(inputs) // 2
    return {
        "image": shown(inputs[middle], None, axial.size),
        "slices": {"input": inputs, "overlay": None},
        "boxes": boxes,
    }
