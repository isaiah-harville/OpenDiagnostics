"""Published runs of tiny untrained models, for the inference service's tests.

``fake_run`` writes the files ``opendiagnostics fit`` leaves in a run directory for a smoke
config, with the module's initial weights as its checkpoint, so the service can be tested
end to end (publish, sync, load, predict) without training anything.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from conftest import ROOT, MemoryBucket
from PIL import Image

from opendiagnostics.cli import load_data_module, load_module, without_downloads
from opendiagnostics.data import SlideFeatureDataModule
from opendiagnostics.publish import ENCODER, publish_run
from opendiagnostics.serve.weights import sync


def _png(path: Path, pixels: np.ndarray) -> None:
    Image.fromarray(pixels).save(path)


def _examples(run: Path, kind: str, count: int, volume: int | None) -> None:
    out = run / "examples"
    out.mkdir()
    rng = np.random.default_rng(0)
    entries = []
    for n in range(1, count + 1):
        names = (f"{n:02d}-input.png", f"{n:02d}-{kind}.png")
        _png(out / names[0], rng.integers(0, 256, (48, 48), dtype=np.uint8))
        _png(out / names[1], rng.integers(0, 256, (48, 48, 3), dtype=np.uint8))
        entry = {"id": f"case/{n}", "input": names[0], "overlay": names[1], "kind": kind}
        if volume is not None:
            entry["volume"] = f"{n:02d}-volume.npy"
            np.save(
                out / entry["volume"],
                rng.integers(0, 256, (1, volume, volume, volume), dtype=np.uint8),
            )
        entries.append(
            entry | {"truth": "a", "prediction": "b", "confidence": 0.5, "correct": None}
        )
    (out / "examples.json").write_text(json.dumps(entries))


def fake_run(tmp: Path, config_name: str, examples: str | None = None, **data: Any) -> Path:
    """A finished run of ``configs/smoke/<config_name>.yaml`` with untrained weights."""
    config = yaml.safe_load((ROOT / f"configs/smoke/{config_name}.yaml").read_text())
    config["data"]["init_args"] |= data
    run = tmp / "runs" / config_name / "20260101-000000-00000000"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    datamodule = load_data_module(without_downloads(config))
    info = datamodule.info
    torch.manual_seed(0)
    module = load_module(config, info)
    torch.save({"state_dict": module.state_dict()}, run / "checkpoint.ckpt")
    fingerprint: dict[str, Any] = {}
    if isinstance(datamodule, SlideFeatureDataModule):
        torch.save(datamodule.encoder.state_dict(), run / ENCODER)
        record = datamodule.extraction.record(datamodule.encoder, datamodule.encoder_transform)
        fingerprint["features"] = record
    record = {
        "git": {"commit": "0" * 40, "branch": "main", "dirty": False},
        "dataset": {
            "name": type(datamodule).__name__,
            "license": "generated",
            "info": dataclasses.asdict(info),
            "fingerprint": fingerprint,
        },
        "finished": "2026-01-01T00:00:00Z",
    }
    (run / "run.json").write_text(json.dumps(record))
    (run / "metrics.json").write_text(json.dumps({"test": {}, "calibration": {"threshold": 0.5}}))
    (run / "metrics.csv").write_text("epoch\n")
    (run / "splits.json").write_text("{}")
    if examples is not None:
        volume = int(config["data"]["init_args"].get("image_size", 16))
        is_3d_classifier = config_name == "classification_3d"
        _examples(run, examples, 3, volume if is_3d_classifier else None)
    return run


def published(tmp: Path, runs: dict[str, Path]) -> tuple[list[Path], Path]:
    """Publish each run as the project its key names, sync them, and return the model
    folders and the cache."""
    bucket = MemoryBucket()
    for name, run in runs.items():
        project = tmp / "models" / name
        project.mkdir(parents=True)
        (project / "config.yaml").write_text((run / "config.yaml").read_text())
        publish_run(run, project, bucket=bucket)
    cache = tmp / "cache"
    from opendiagnostics.publish import WEIGHTS_URL

    return sync(cache, WEIGHTS_URL, bucket.open_url), cache
