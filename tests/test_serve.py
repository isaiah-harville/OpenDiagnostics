"""The inference service over HTTP: multipart uploads, demos, limits and data handling."""

import tempfile
import threading
import time

import numpy as np
import pytest
import uploads
from fastapi.testclient import TestClient
from litserve.utils import wrap_litserve_start
from serving import fake_run, published

from opendiagnostics.publish import WEIGHTS_URL
from opendiagnostics.serve.app import MAX_BODY_BYTES, InferenceAPI, create_server, describe
from opendiagnostics.serve.models import DISCLAIMER, load_models
from opendiagnostics.serve.settings import settings_from


def _ready(client):
    deadline = time.monotonic() + 120
    while client.get("/health").status_code != 200:
        assert time.monotonic() < deadline, "the LitServe worker never became ready"
        time.sleep(0.2)
    return client


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("serve")
    runs = {
        "smoke-project": fake_run(tmp / "a", "classification", "attribution"),
        "smoke-masks": fake_run(tmp / "b", "segmentation", "segmentation"),
    }
    folders, cache = published(tmp, runs)
    server = create_server(describe(folders), InferenceAPI(folders, cache, 2))
    with wrap_litserve_start(server) as started, TestClient(started.app) as client:
        yield _ready(client)


def _upload(client, data, model="smoke-project"):
    return client.post("/predict", data={"model": model}, files={"file": ("scan", data)})


def test_health_and_model_listing(client):
    assert client.get("/health").status_code == 200
    models = {m["id"]: m for m in client.get("/models").json()}
    model = models["smoke-project"]
    assert model["task"] == "classification"
    assert model["label_mode"] == "binary"
    assert model["classes"] == ["class_0", "class_1"]
    assert model["demo_count"] == 3
    assert model["accepts"]["formats"] == ["PNG", "JPEG", "TIFF", "DICOM"]
    assert model["weights"]["url"].endswith(f"/smoke-project/{model['run_id']}/checkpoint.ckpt")
    assert models["smoke-masks"]["task"] == "segmentation"


def test_demo_images_are_listed_served_and_predicted(client):
    demos = client.get("/models/smoke-project/demo").json()
    assert [d["sample_id"] for d in demos] == ["01", "02", "03"]
    image = client.get(demos[0]["image_url"])
    assert image.headers["content-type"] == "image/png"
    result = client.post(
        "/predict", json={"model": "smoke-project", "sample_id": demos[0]["sample_id"]}
    ).json()
    assert result["truth"] == demos[0]["truth"]
    assert result["disclaimer"] == DISCLAIMER
    assert result["image"]["overlay_png"].startswith("data:image/png;base64,")


def test_a_segmentation_demo_returns_its_published_figure(client):
    [first, *_] = client.get("/models/smoke-masks/demo").json()
    assert first["precomputed"] is True
    result = client.post("/predict", json={"model": "smoke-masks", "sample_id": "01"}).json()
    assert result["precomputed"] is True
    assert result["notes"][0].startswith("Published result, not rerun.")


@pytest.mark.parametrize(
    "data",
    [uploads.raster("JPEG"), uploads.raster("TIFF"), uploads.dicom(np.ones((32, 32)) * 500)],
    ids=["jpeg", "tiff", "dicom"],
)
def test_an_upload_is_predicted_and_not_given_a_truth(client, data):
    response = _upload(client, data)
    assert response.status_code == 200, response.text
    assert response.json()["truth"] is None
    assert response.json()["classification"]["predicted"][0] in ("class_0", "class_1")


def test_a_volume_is_segmented_over_http(client):
    volume = np.random.default_rng(0).random((24, 24, 24)).astype(np.float32)
    response = _upload(client, uploads.nifti(volume, True, np.eye(4)), model="smoke-masks")
    assert response.status_code == 200, response.text
    assert len(response.json()["slices"]["overlay"]) == 12


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (uploads.raster("GIF"), 415),
        (b"not an image", 415),
        (uploads.raster("PNG", size=(8193, 8)), 413),
    ],
    ids=["gif", "text", "too-wide"],
)
def test_bad_uploads_are_refused(client, payload, status):
    assert _upload(client, payload).status_code == status


def test_a_body_over_the_cap_is_refused_before_it_is_read(client):
    response = client.post(
        "/predict",
        content=b"-" * (MAX_BODY_BYTES + 1),
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == 413


@pytest.mark.parametrize(
    ("body", "files"),
    [
        ({"model": "smoke-project"}, None),
        ({"model": "smoke-project", "sample_id": "01"}, {"file": ("scan", b"x")}),
        ({"model": "smoke-project", "extra": "1"}, {"file": ("scan", b"x")}),
        ({"model": "smoke-project", "file": "not a file"}, None),
    ],
    ids=["no-input", "both-inputs", "unknown-field", "file-as-text"],
)
def test_malformed_requests_are_422(client, body, files):
    assert client.post("/predict", data=body, files=files).status_code == 422


def test_unknown_model_and_sample_are_404(client):
    assert client.get("/models/nope/demo").status_code == 404
    assert client.get("/models/smoke-project/demo/nope.png").status_code == 404
    assert _upload(client, uploads.raster(), model="nope").status_code == 404
    response = client.post("/predict", json={"model": "smoke-project", "sample_id": "nope"})
    assert response.status_code == 404


def test_every_response_is_marked_no_store(client):
    assert client.get("/models").headers["cache-control"] == "no-store"
    assert _upload(client, uploads.raster()).headers["cache-control"] == "no-store"


def test_large_uploads_never_touch_disk(client, monkeypatch):
    def refuse(self, *args, **kwargs):
        raise AssertionError("an upload was spooled to a temporary file on disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", refuse)
    volume = np.random.default_rng(0).random((96, 96, 96)).astype(np.float32)
    data = uploads.nifti(volume)
    assert len(data) > 2 * 1024 * 1024
    assert _upload(client, data, model="smoke-masks").status_code == 200


def test_settings_require_a_cache_and_default_to_the_public_bucket(tmp_path):
    settings = settings_from({"WEIGHTS_CACHE": str(tmp_path)})
    assert settings.host_port == ("0.0.0.0", 8080)
    assert str(settings.weights_base_url) == WEIGHTS_URL
    assert settings.refresh_seconds == 600
    assert settings.workers == 1
    with pytest.raises(SystemExit, match="WEIGHTS_CACHE is required"):
        settings_from({})


def test_the_service_answers_with_no_models_before_anything_is_published(tmp_path):
    server = create_server({}, InferenceAPI([], tmp_path, 2))
    with wrap_litserve_start(server) as started, TestClient(started.app) as client:
        _ready(client)
        assert client.get("/models").json() == []
        assert _upload(client, uploads.raster()).status_code == 404


def test_the_watcher_restarts_only_when_the_catalog_changes(tmp_path, monkeypatch):
    from opendiagnostics import serve
    from opendiagnostics.serve.weights import Catalog

    served = Catalog(models={"a": "r1"}, bundles={"a": "x"})
    answers = iter([
        served,
        RuntimeError("bucket unreachable"),
        Catalog(models={"a": "r1"}, bundles={"a": "y"}),
    ])

    def read(base_url, open_url):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    kills = []
    monkeypatch.setattr(serve, "read_catalog", read)
    monkeypatch.setattr(serve, "_synced", lambda cache, base_url: [])
    monkeypatch.setattr(serve.os, "kill", lambda pid, sig: kills.append(sig))
    settings = settings_from({"WEIGHTS_CACHE": str(tmp_path), "REFRESH_SECONDS": "1"})
    stop = threading.Event()
    monkeypatch.setattr(stop, "wait", lambda timeout: False)
    serve.watch(settings, served, stop)
    assert kills == [serve.signal.SIGTERM]


def test_a_listing_matches_the_model_and_needs_no_weights(tmp_path):
    import shutil

    from opendiagnostics.serve.models import load_listing, load_model

    folders, cache = published(
        tmp_path, {"smoke-project": fake_run(tmp_path, "classification", "attribution")}
    )
    [folder] = folders
    model = load_model(folder, cache)
    shutil.rmtree(cache / "checkpoints")
    listing = load_listing(folder)
    assert listing.description == model.description
    assert listing.demos.keys() == model.demos.keys()


def test_runs_the_demo_cannot_run_are_left_out_of_the_listing(tmp_path):
    import yaml

    folders, _ = published(tmp_path, {"smoke-project": fake_run(tmp_path, "classification")})
    [folder] = folders
    config = yaml.safe_load((folder / "config.yaml").read_text())
    config["model"]["class_path"] = "opendiagnostics.modules.DiagnosticModule"
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    assert describe([folder]) == {}


@pytest.mark.parametrize("part", ["model", "data"])
def test_a_run_whose_config_does_not_fit_the_code_is_left_out(tmp_path, part):
    import yaml

    folders, cache = published(tmp_path, {"smoke-project": fake_run(tmp_path, "classification")})
    [folder] = folders
    config = yaml.safe_load((folder / "config.yaml").read_text())
    config[part]["init_args"]["from_a_newer_version"] = 1
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    assert load_models(folders, cache) == {}


def test_a_run_whose_checkpoint_does_not_fit_its_network_is_left_out(tmp_path):
    import torch

    folders, cache = published(tmp_path, {"smoke-project": fake_run(tmp_path, "classification")})
    [checkpoint] = (cache / "checkpoints").iterdir()
    torch.save({"state_dict": {}}, checkpoint)
    assert load_models(folders, cache) == {}
