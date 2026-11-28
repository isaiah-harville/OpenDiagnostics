"""Segmentation: the predicted class of every voxel, shown as axial slices with an overlay."""

from __future__ import annotations

from typing import Any

import torch

from opendiagnostics.data.segmentation import collate_cases
from opendiagnostics.modules import SegmentationModule
from opendiagnostics.serve import render
from opendiagnostics.serve.models import ServedModel
from opendiagnostics.serve.predict import preprocessed, shown
from opendiagnostics.serve.uploads import Upload


@torch.no_grad()
def segment(model: ServedModel, upload: Upload) -> dict[str, Any]:
    module = model.module
    assert isinstance(module, SegmentationModule)
    image = preprocessed(model, upload)
    case = {"image": image, "label": image[:1], "id": "upload", "patient_id": "upload"}
    batch = collate_cases([case])
    volume, affine = batch["image"][0], batch["image_affine"][0]
    labels = module.segment(volume, affine, affine, tuple(volume.shape[1:]))
    voxel_ml = float(torch.linalg.det(affine[:3, :3]).abs()) / 1000
    names = model.info.class_names
    segments = [
        {
            "class": names[k],
            "color": render.color(k),
            "voxels": int(count),
            "volume_ml": round(float(count) * voxel_ml, 2),
        }
        for k in range(1, len(names))
        if (count := (labels == k).sum()) > 0
    ]
    axial = render.Axial.of(tuple(volume.shape))
    windowed = render.window(volume[0])
    inputs, overlays = [], []
    for z in axial.indices:
        inputs.append(render.png(render.gray(axial.slice(windowed, z)[None])))
        overlays.append(render.png(render.class_layer(axial.slice(labels, z, labels=True))))
    middle = max(range(len(inputs)), key=lambda n: int((labels[..., n * axial.stride] > 0).sum()))
    return {
        "image": shown(inputs[middle], overlays[middle], axial.size),
        "slices": {"input": inputs, "overlay": overlays, "start": middle},
        "segments": segments,
    }
