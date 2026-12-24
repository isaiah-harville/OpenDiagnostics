"""Run a served model on one upload or demo sample, for every task.

An upload becomes the sample the run's data module would have served (see
``deploy/serving.md``), then goes through the run's transforms and the module's own
inference. The task modules render what comes back.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from monai.data import PILReader
from PIL import Image

from opendiagnostics.data import (
    BoxManifestDataModule,
    CSVImageDataModule,
    SlideFeatureDataModule,
)
from opendiagnostics.data.base import prepare
from opendiagnostics.data.manifest import unit_image
from opendiagnostics.examples import attribution_steps, saliency
from opendiagnostics.modules import (
    ImageClassifier,
    ObjectDetector,
    SegmentationModule,
    SlideClassifier,
    VolumeDetector,
)
from opendiagnostics.serve import render
from opendiagnostics.serve.models import DISCLAIMER, Figure, ServedModel
from opendiagnostics.serve.uploads import (
    MAX_VOXELS,
    Dicom,
    Raster,
    Upload,
    UploadError,
    Volume,
    dicom_image,
    read_with,
)

EIGHT_BIT = {"L", "RGB", "RGBA", "P", "LA", "1"}
MIN_SHOWN = 224


def _channels(image: torch.Tensor, channels: int) -> torch.Tensor:
    if image.shape[0] == channels:
        return image
    if channels == 3:
        return image[:1].expand(3, -1, -1).contiguous()
    return image[:3].mean(0, keepdim=True)


def image_input(model: ServedModel, upload: Upload | np.ndarray) -> torch.Tensor:
    """A 2D upload as the ``[0, 1]`` ``(C, H, W)`` sample the run's data module serves before
    its transforms. Datasets read from files go through ``read_image``'s steps; datasets
    stored as fixed-size arrays are converted and resized to that size."""
    if isinstance(upload, Volume | np.ndarray):
        raise UploadError(
            422,
            f"{model.id} reads 2D images; upload {', '.join(model.description['accepts']['formats'])}",
        )
    channels = model.info.in_channels
    mode = "L" if channels == 1 else "RGB"
    data = model.data
    if isinstance(data, CSVImageDataModule | BoxManifestDataModule):
        mode = getattr(data, "image_mode", None) or mode
        if isinstance(upload, Raster):
            loaded = read_with(PILReader(), upload.image.convert(mode), ["upload"])
        else:
            loaded = dicom_image(upload.dataset)
        return _channels(torch.from_numpy(unit_image(loaded)), channels)
    size = (model.size, model.size)
    if isinstance(upload, Raster) and upload.image.mode in EIGHT_BIT:
        pixels = np.array(upload.image.convert(mode).resize(size, Image.Resampling.BILINEAR))
        raw, _ = prepare(pixels, 0, None, "binary")
        return raw
    loaded = (
        dicom_image(upload.dataset)
        if isinstance(upload, Dicom)
        else read_with(PILReader(), upload.image, ["upload"])
    )
    raw = torch.from_numpy(unit_image(loaded))
    return _channels(render.resize(raw, size), channels)


def volume_input(volume: np.ndarray, size: int) -> torch.Tensor:
    """A ``(D, H, W)`` volume as the ``(1, size, size, size)`` tensor in ``[0, 1]`` the 3D
    classifiers train on. ``uint8`` volumes, like the demo's, are divided by 255; any other
    range is stretched from its minimum to its maximum."""
    voxels = torch.from_numpy(np.ascontiguousarray(volume)).float()
    if volume.dtype == np.uint8:
        voxels = voxels / 255
    else:
        low, high = voxels.min(), voxels.max()
        voxels = (voxels - low) / (high - low).clamp_min(1e-12)
    if tuple(voxels.shape) != (size, size, size):
        voxels = torch.nn.functional.interpolate(
            voxels[None, None], size=(size, size, size), mode="trilinear"
        )[0, 0]
    return voxels[None].clamp(0, 1)


def _classifier_volume(model: ServedModel, upload: Upload) -> np.ndarray:
    if not isinstance(upload, Volume):
        raise UploadError(
            422,
            f"{model.id} reads 3D volumes; upload {', '.join(model.description['accepts']['formats'])}",
        )
    volume = upload.depth_first()
    return volume.astype(np.uint8) if upload.stored == np.uint8 else volume


def decisions(model: ServedModel, probs: list[float]) -> dict[str, Any]:
    """Probabilities for every class, highest first, and the predicted classes."""
    mode = model.info.label_mode
    names = list(model.info.class_names)
    if mode == "binary":
        scores = [1 - probs[0], probs[0]]
        predicted = [names[1] if probs[0] >= model.threshold else names[0]]
        threshold, label = model.threshold, 0
    elif mode == "multiclass":
        scores = probs
        predicted = [names[int(np.argmax(probs))]]
        threshold, label = None, int(np.argmax(probs))
    else:
        scores = probs
        predicted = [n for n, p in zip(names, probs, strict=True) if p >= 0.5]
        threshold, label = 0.5, int(np.argmax(probs))
    ranked = sorted(zip(names, scores, strict=True), key=lambda pair: -pair[1])
    return {
        "label_mode": mode,
        "probabilities": [{"class": n, "probability": float(p)} for n, p in ranked],
        "predicted": predicted,
        "threshold": threshold,
        "label": label,
    }


def _shown_size(height: int, width: int) -> tuple[int, int]:
    factor = max(1, -(-MIN_SHOWN // min(height, width)))
    return height * factor, width * factor


def classify(
    model: ServedModel, module: ImageClassifier, upload: Upload | np.ndarray, steps: int
) -> dict[str, Any]:
    if model.info.spatial_dims == 3:
        volume = upload if isinstance(upload, np.ndarray) else _classifier_volume(model, upload)
        raw = volume_input(volume, model.size)
    else:
        raw = image_input(model, upload)
    model_input = raw if model.transform is None else model.transform(raw)
    with torch.no_grad():
        probs = module.probabilities(model_input[None])[0].tolist()
    decided = decisions(model, probs)
    label = decided.pop("label")
    result: dict[str, Any] = {"classification": decided}
    if raw.ndim == 4:
        heat = saliency(
            module,
            model_input,
            label,
            tuple(raw.shape[1:]),
            attribution_steps(steps, model_input[0].numel()),
        )
        inputs = [render.png(render.gray(raw[:, d])) for d in range(raw.shape[1])]
        overlays = [render.png(render.heat_layer(heat[d])) for d in range(raw.shape[1])]
        middle = len(inputs) // 2
        result["image"] = shown(inputs[middle], overlays[middle], raw.shape[-2:])
        result["slices"] = {"input": inputs, "overlay": overlays}
        return result
    size = _shown_size(*raw.shape[-2:])
    heat = saliency(
        module, model_input, label, size, attribution_steps(steps, model_input[0].numel())
    )
    picture = render.png(render.gray(render.resize(raw, size)))
    result["image"] = shown(picture, render.png(render.heat_layer(heat)), size)
    return result


def shown(input_png: str, overlay_png: str | None, size: Any) -> dict[str, Any]:
    height, width = (int(v) for v in size)
    return {"input_png": input_png, "overlay_png": overlay_png, "width": width, "height": height}


def precomputed(figure: Figure) -> dict[str, Any]:
    """A published figure, for models whose demos are not rerun."""
    with Image.open(figure.path) as image:
        pixels = np.asarray(image.convert("RGB"))
    result: dict[str, Any] = {"image": shown(render.png(pixels), None, pixels.shape[:2])}
    return result | {
        "precomputed": True,
        "notes": [f"Published result, not rerun. {figure.caption}"],
    }


def predict(
    model: ServedModel, upload: Upload | np.ndarray | Figure, truth: str | None, steps: int
) -> dict[str, Any]:
    """Run ``model`` on one upload or demo sample and describe the result."""
    from opendiagnostics.serve import detect, segment, slide

    started = time.perf_counter()
    module, data = model.module, model.data
    if isinstance(upload, Figure):
        result = precomputed(upload)
    elif isinstance(module, ImageClassifier) and not isinstance(module, SlideClassifier):
        result = classify(model, module, upload, steps)
    elif isinstance(upload, np.ndarray):
        raise UploadError(422, f"{model.id} needs an image or volume")
    elif isinstance(module, VolumeDetector):
        result = detect.detect_in_volume(model, module, upload)
    elif isinstance(module, ObjectDetector):
        result = detect.detect_in_image(model, module, upload)
    elif isinstance(module, SegmentationModule):
        result = segment.segment(model, module, upload)
    elif isinstance(module, SlideClassifier) and isinstance(data, SlideFeatureDataModule):
        result = slide.region(model, module, data, upload)
    else:
        raise TypeError(f"the demo can't run a {type(module).__name__} on {type(data).__name__}")
    empty = {
        "classification": None,
        "boxes": None,
        "segments": None,
        "slices": None,
        "precomputed": False,
        "notes": [],
    }
    return (
        {"model": model.id, "task": model.task}
        | empty
        | result
        | {
            "truth": truth,
            "disclaimer": DISCLAIMER,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
    )


def preprocessed(model: ServedModel, upload: Upload) -> Any:
    """A volume with geometry through the run's evaluation transforms: the image the
    module's inference reads, a MetaTensor on the resampled grid."""
    formats = ", ".join(model.description["accepts"]["formats"])
    if not isinstance(upload, Volume):
        raise UploadError(422, f"{model.id} reads 3D volumes; upload {formats}")
    if not upload.geometry:
        raise UploadError(
            422,
            f"{model.id} resamples to millimetres, and a .npy has no voxel size; upload {formats}",
        )
    channels = model.info.in_channels
    if upload.image.shape[0] != channels:
        raise UploadError(
            422, f"{model.id} reads {channels} channel(s); the volume has {upload.image.shape[0]}"
        )
    image = upload.image
    if model.transform is not None:
        image = model.transform({"image": image})["image"]
    if image[0].numel() > MAX_VOXELS:
        raise UploadError(
            413, f"resampled to this model's voxel size the volume exceeds {MAX_VOXELS:,} voxels"
        )
    return image
