"""Every model project the demo could serve builds the way the server builds it: from its
config alone, with no dataset, no network and no checkpoint. A new project that would fail
to load on the demo fails here instead."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from opendiagnostics.cli import load_data_module, without_downloads
from opendiagnostics.data import DatasetInfo, VolumeManifestDataModule
from opendiagnostics.serve.models import SERVABLE, build, load_listing
from opendiagnostics.serve.weights import checkpoint_of

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = sorted(
    p.parent
    for p in ROOT.glob("models/*/config.yaml")
    if not p.parent.name.startswith("_")
    and yaml.safe_load(p.read_text())["model"]["class_path"] in SERVABLE
)
PUBLISHED = sorted(
    run for project in PROJECTS for run in project.glob("runs/*") if checkpoint_of(run)
)


def _info(data, config) -> DatasetInfo:
    """The dataset's info; for a 3D detector, whose classes are in its manifest, the info
    its run records."""
    if isinstance(data, VolumeManifestDataModule) and not data.manifest.is_file():
        channels = config["model"]["init_args"]["network"]["init_args"]["n_input_channels"]
        return DatasetInfo("detection", ("lesion",), channels, spatial_dims=3)
    return data.info


@pytest.mark.parametrize("project", PROJECTS, ids=lambda p: p.name)
def test_every_servable_project_passes_the_servers_load_check(project):
    config = without_downloads(yaml.safe_load((project / "config.yaml").read_text()))
    data = load_data_module(config)
    with torch.device("meta"):
        served = build(project.name, config, data, _info(data, config))
    assert served.task == SERVABLE[config["model"]["class_path"]]


@pytest.mark.parametrize("run", PUBLISHED, ids=lambda r: f"{r.parent.parent.name}/{r.name}")
def test_every_published_run_is_listed_by_the_server(run):
    description = load_listing(run).description
    assert description["run_id"] == run.name
    json.dumps(description, allow_nan=False)
    headline = description["test_metric"]
    if headline is not None:
        assert description["test_metrics"][headline["name"]] == {
            k: headline[k] for k in ("value", "lower", "upper")
        }


def test_the_server_downloads_no_pretrained_weights():
    rsna = yaml.safe_load((ROOT / "models/rsna-pneumonia-fasterrcnn/config.yaml").read_text())
    slides = yaml.safe_load((ROOT / "models/camelyon16-abmil/config.yaml").read_text())
    assert without_downloads(rsna)["model"]["init_args"]["network"]["init_args"] == {
        "num_classes": 2,
        "weights_backbone": None,
    }
    encoder = without_downloads(slides)["data"]["init_args"]["encoder"]["init_args"]
    assert encoder["pretrained"] is False
    assert slides["data"]["init_args"]["encoder"]["init_args"]["pretrained"] is True
