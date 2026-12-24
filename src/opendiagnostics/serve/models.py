"""Load published runs from the cache and describe them.

Each model is a folder ``<project>/<run-id>/`` that ``weights.sync`` downloaded: the run's
``config.yaml``, ``run.json``, ``metrics.json``, ``artifacts.yaml`` (the checkpoint's, and a
slide run's encoder's, URL and SHA-256), and optionally ``examples/`` with its
license-cleared example images. Checkpoints are in the cache, named by SHA-256.

A run is rebuilt from its own config without its data: the data module (which reads no
files until its data is used), the dataset's ``DatasetInfo`` from ``run.json``, and the
Lightning module given that info. See ``deploy/serving.md``.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import torch
import yaml
from torch import nn

from opendiagnostics.cli import load_data_module, load_module, without_downloads
from opendiagnostics.data import DatasetInfo, MedicalDataModule, SlideFeatureDataModule
from opendiagnostics.data.base import Transform
from opendiagnostics.data.segmentation import SegmentationDataModule
from opendiagnostics.data.volumes import VolumeDetectionDataModule
from opendiagnostics.modules import DiagnosticModule
from opendiagnostics.publish import ENCODER, EXAMPLES, EXAMPLES_MANIFEST, Artifact
from opendiagnostics.serve.catalog import describe, rank
from opendiagnostics.serve.uploads import MAX_UPLOAD_BYTES
from opendiagnostics.serve.weights import artifact_named, cached, checkpoint_of

log = logging.getLogger("opendiagnostics.serve")

DISCLAIMER = (
    "Research model, not a medical device. It has not been cleared or approved for clinical "
    "use and must not be used to diagnose, treat, or make any decision about a patient. "
    "Results can be wrong. Its accuracy was measured on a public benchmark, not on images "
    "like yours."
)
REGION_NOTE = (
    "Region-level score from a model trained on whole slides. It has not been validated on "
    "regions, and a negative region says nothing about the rest of the slide."
)

T = TypeVar("T")
Task = Literal["classification", "detection", "segmentation", "slide"]
SERVABLE: dict[str, Task] = {
    "opendiagnostics.modules.ImageClassifier": "classification",
    "opendiagnostics.modules.ObjectDetector": "detection",
    "opendiagnostics.modules.VolumeDetector": "detection",
    "opendiagnostics.modules.SegmentationModule": "segmentation",
    "opendiagnostics.modules.SlideClassifier": "slide",
}
IMAGES = ["PNG", "JPEG", "TIFF", "DICOM"]
VOLUMES = ["NIfTI", "DICOM series (.zip)", "MetaImage (.zip)"]


class NotServableError(ValueError):
    """A published run the demo cannot run; the message says why."""


@dataclass(frozen=True)
class Figure:
    """The published result of a model whose demos are not rerun (3D detection and
    segmentation)."""

    path: Path
    caption: str


@dataclass
class DemoImage:
    """A test sample the demo can run. ``path`` is its picture (a volume's middle slice), and
    ``volume`` the ``.npy`` file a 3D classifier reads."""

    sample_id: str
    truth: str
    path: Path
    volume: Path | None = None
    figure: Figure | None = None


@dataclass(frozen=True)
class Listing:
    """What a model is, from its run files alone: no network, no weights."""

    description: dict[str, Any]
    demos: dict[str, DemoImage]


@dataclass
class ServedModel:
    id: str
    task: Task
    module: DiagnosticModule
    data: MedicalDataModule
    info: DatasetInfo
    transform: Transform | None
    size: int
    threshold: float
    description: dict[str, Any]
    demos: dict[str, DemoImage] = field(default_factory=dict)


def input_size(config: dict[str, Any]) -> int:
    data = config["data"].get("init_args") or {}
    return int(data.get("size") or data.get("image_size") or 224)


def _servable(model_id: str, config: dict[str, Any]) -> Task:
    model = config["model"]["class_path"]
    task = SERVABLE.get(model)
    if task is None:
        name = model.rsplit(".", 1)[-1]
        raise NotServableError(f"{model_id} is a {name}, which the demo cannot run")
    return task


def task_of(model_id: str, config: dict[str, Any], info: DatasetInfo) -> Task:
    task = _servable(model_id, config)
    if task == "segmentation" and info.spatial_dims != 3:
        raise NotServableError(f"{model_id} segments 2D images; the demo serves 3D segmentation")
    return task


def accepts(task: Task, info: DatasetInfo) -> dict[str, Any]:
    """The upload formats and size a model takes, for the page's upload control."""
    notes = None
    if task == "slide":
        formats, notes = (
            ["PNG", "JPEG", "TIFF"],
            (
                "A region of a slide at the magnification of the model's tiles (about 0.5 "
                "micrometres a pixel, 20x), up to 8192 x 8192 pixels."
            ),
        )
    elif info.spatial_dims == 2:
        formats = IMAGES
    elif task == "classification":
        formats = [*VOLUMES, ".npy"]
    else:
        formats = VOLUMES
        if info.in_channels > 1:
            notes = f"A 4D NIfTI with {info.in_channels} channels, one per sequence."
    return {"formats": formats, "max_bytes": MAX_UPLOAD_BYTES, "note": notes}


def recorded_info(folder: Path) -> DatasetInfo | None:
    """The ``DatasetInfo`` that ``fit`` recorded in ``run.json``, when it did."""
    path = folder / "run.json"
    if not path.is_file():
        return None
    recorded = json.loads(path.read_text()).get("dataset", {}).get("info")
    if recorded is None:
        return None
    return DatasetInfo(**recorded | {"class_names": tuple(recorded["class_names"])})


def _demos(folder: Path, task: Task, info: DatasetInfo) -> dict[str, DemoImage]:
    manifest = folder / EXAMPLES / EXAMPLES_MANIFEST
    if not manifest.exists():
        return {}
    demos = {}
    for example in json.loads(manifest.read_text()):
        key = example["input"].removesuffix("-input.png")
        volume = example.get("volume")
        if task == "classification" and info.spatial_dims == 3 and volume is None:
            continue
        precomputed = task == "segmentation" or (task == "detection" and info.spatial_dims == 3)
        demos[key] = DemoImage(
            key,
            example["truth"],
            folder / EXAMPLES / example["input"],
            folder / EXAMPLES / volume if volume else None,
            Figure(folder / EXAMPLES / example["overlay"], f"Predicted: {example['prediction']}")
            if precomputed
            else None,
        )
    return demos


def _listing(
    folder: Path,
    config: dict[str, Any],
    data: MedicalDataModule,
    info: DatasetInfo,
    artifact: Artifact,
) -> Listing:
    model_id = folder.parent.name
    task = task_of(model_id, config, info)
    metrics = json.loads((folder / "metrics.json").read_text())
    flag = (config["data"].get("init_args") or {}).get("flag")
    scan = describe(model_id)
    test = metrics.get("test", {})
    headline = {
        name: test[name]
        for name in ("auroc", "map_50", "cpm", "dice")
        if isinstance(test.get(name), dict)
    }
    demos = _demos(folder, task, info)
    description = {
        "id": model_id,
        "task": task,
        "scan_type": scan.scan_type,
        "modality": scan.modality,
        "category": scan.category,
        "question": scan.question,
        "label_mode": info.label_mode,
        "classes": list(info.class_names),
        "input": {
            "channels": info.in_channels,
            "size": input_size(config),
            "dims": info.spatial_dims,
        },
        "accepts": accepts(task, info),
        "dataset": f"{flag} (MedMNIST v2)" if flag else type(data).__name__,
        "license": info.license,
        "citation": info.citation,
        "run_id": folder.name,
        "test_auroc": (
            {k: headline["auroc"][k] for k in ("value", "lower", "upper")}
            if "auroc" in headline
            else None
        ),
        "test_metric": next(
            (
                {"name": name} | {k: value[k] for k in ("value", "lower", "upper")}
                for name, value in headline.items()
            ),
            None,
        ),
        "test_metrics": {
            name: {k: value[k] for k in ("value", "lower", "upper")}
            for name, value in test.items()
            if isinstance(value, dict)
            and "/" not in name
            and all(math.isfinite(value[k]) for k in ("value", "lower", "upper"))
        },
        "demo_count": len(demos),
        "weights": {"url": artifact.url, "bytes": artifact.bytes, "sha256": artifact.sha256},
    }
    return Listing(description, demos)


def _artifact(folder: Path) -> Artifact:
    artifact = checkpoint_of(folder)
    if artifact is None:
        raise ValueError(f"{folder.parent.name}: artifacts.yaml has no checkpoint URL")
    return artifact


def _parts(folder: Path) -> tuple[dict[str, Any], MedicalDataModule, DatasetInfo]:
    config = without_downloads(yaml.safe_load((folder / "config.yaml").read_text()))
    _servable(folder.parent.name, config)
    data = load_data_module(config)
    return config, data, recorded_info(folder) or data.info


def load_listing(folder: Path) -> Listing:
    """The model's listing, built from its data module alone, so it costs no model memory."""
    config, data, info = _parts(folder)
    return _listing(folder, config, data, info, _artifact(folder))


def build(
    model_id: str, config: dict[str, Any], data: MedicalDataModule, info: DatasetInfo
) -> ServedModel:
    """A run's model with untrained weights: everything the server needs but the checkpoint.
    This is the load check every servable project must pass."""
    task = task_of(model_id, config, info)
    module = load_module(without_downloads(config), info)
    transform = data.eval_transforms
    if isinstance(data, VolumeDetectionDataModule):
        transform = data.transform(train=False)
    elif isinstance(data, SegmentationDataModule):
        transform = labels_optional(transform)
    if isinstance(data, SlideFeatureDataModule):
        data.encoder.eval()
    return ServedModel(
        id=model_id,
        task=task,
        module=module.eval(),
        data=data,
        info=info,
        transform=transform,
        size=input_size(config),
        threshold=0.5,
        description={},
    )


def labels_optional(transform: Transform | None) -> Transform | None:
    """The run's segmentation transforms, run on an image with no label: every dictionary
    transform skips the missing ``label`` key."""
    if transform is None:
        return None
    from monai.transforms import Compose, MapTransform

    steps = transform.transforms if isinstance(transform, Compose) else [transform]
    for step in steps:
        if isinstance(step, MapTransform):
            step.allow_missing_keys = True
    return transform


def _load_weights(module: nn.Module, path: Path, key: str | None = None) -> None:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        module.load_state_dict(state if key is None else state[key])
    except (RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError(f"{path} doesn't hold weights for {type(module).__name__}") from error


def _load_encoder(folder: Path, cache: Path, data: SlideFeatureDataModule) -> None:
    model_id = folder.parent.name
    artifact = artifact_named(folder, ENCODER)
    if artifact is None:
        raise NotServableError(f"{model_id} has no published {ENCODER}")
    _load_weights(data.encoder, cached(cache, artifact))
    run = json.loads((folder / "run.json").read_text())
    recorded = run["dataset"]["fingerprint"]["features"]["encoder_sha256"]
    actual = data.extraction.record(data.encoder, data.encoder_transform)["encoder_sha256"]
    if actual != recorded:
        raise ValueError(f"{model_id}: {ENCODER} is not the encoder its features were made with")


def load_model(folder: Path, cache: Path) -> ServedModel:
    model_id = folder.parent.name
    artifact = _artifact(folder)
    checkpoint = cached(cache, artifact)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{model_id}: {checkpoint} is missing; sync the cache first")
    config, data, info = _parts(folder)
    model = build(model_id, config, data, info)
    _load_weights(model.module, checkpoint, "state_dict")
    model.module.eval()
    if isinstance(data, SlideFeatureDataModule):
        _load_encoder(folder, cache, data)
    listing = _listing(folder, config, data, info, artifact)
    metrics = json.loads((folder / "metrics.json").read_text())
    model.threshold = float(metrics.get("calibration", {}).get("threshold", 0.5))
    model.description, model.demos = listing.description, listing.demos
    return model


def servable(folders: list[Path], load: Callable[[Path], T]) -> list[T]:
    """What ``load`` returns for each run. A run whose files are missing, broken or don't fit
    this version of the code is logged and left out, so the others are still served."""
    loaded = []
    for folder in folders:
        try:
            loaded.append(load(folder))
        except NotServableError as reason:
            log.info("not serving %s: %s", folder.parent.name, reason)
        except (OSError, ValueError, KeyError, yaml.YAMLError):
            log.exception("could not load %s/%s", folder.parent.name, folder.name)
    return loaded


def load_models(folders: list[Path], cache: Path) -> dict[str, ServedModel]:
    """Load each model folder. A model that fails to load is logged and left out."""
    models = servable(folders, lambda folder: load_model(folder, cache))
    return {m.id: m for m in sorted(models, key=lambda m: rank(m.id))}
