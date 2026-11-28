"""Every task the demo serves, run on tiny untrained models built from the smoke configs."""

import numpy as np
import pytest
import uploads
from serving import fake_run, published

from opendiagnostics.serve.app import describe
from opendiagnostics.serve.models import REGION_NOTE, load_models
from opendiagnostics.serve.predict import predict
from opendiagnostics.serve.uploads import UploadError, read_upload

PROJECTS = {
    "smoke-2d": ("classification", "attribution"),
    "smoke-3d": ("classification_3d", "attribution"),
    "smoke-boxes": ("detection", "boxes"),
    "smoke-boxes-3d": ("detection_3d", "boxes"),
    "smoke-masks": ("segmentation", "segmentation"),
    "smoke-slides": ("slide_classification", None),
}


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tasks")
    runs = {}
    for name, (config, examples) in PROJECTS.items():
        extra = {}
        if config == "slide_classification":
            extra = {"root": str(tmp / "slides"), "features_dir": str(tmp / "slides/features")}
        runs[name] = fake_run(tmp / name, config, examples, **extra)
    folders, cache = published(tmp, runs)
    return describe(folders), load_models(folders, cache)


def _run(models, name, data):
    return predict(models[name], read_upload(data), None, 2)


def test_every_task_is_listed_with_what_it_accepts(served):
    listings, models = served
    assert set(listings) == set(PROJECTS) == set(models)
    tasks = {k: v.description["task"] for k, v in listings.items()}
    assert tasks == {
        "smoke-2d": "classification",
        "smoke-3d": "classification",
        "smoke-boxes": "detection",
        "smoke-boxes-3d": "detection",
        "smoke-masks": "segmentation",
        "smoke-slides": "slide",
    }
    assert "DICOM" in listings["smoke-boxes"].description["accepts"]["formats"]
    assert ".npy" not in listings["smoke-masks"].description["accepts"]["formats"]


@pytest.mark.parametrize(
    "data",
    [
        uploads.raster("PNG"),
        uploads.raster("JPEG", mode="RGB"),
        uploads.raster("TIFF"),
        uploads.dicom(np.random.default_rng(0).integers(0, 3000, (40, 40))),
    ],
    ids=["png", "jpeg", "tiff", "dicom"],
)
def test_a_2d_classifier_reads_every_image_format(served, data):
    result = _run(served[1], "smoke-2d", data)
    assert result["task"] == "classification"
    assert sum(
        p["probability"] for p in result["classification"]["probabilities"]
    ) == pytest.approx(1)
    assert result["image"]["overlay_png"].startswith("data:image/png;base64,")
    assert result["image"]["width"] >= 224


@pytest.mark.parametrize(
    "data",
    [
        uploads.nifti(np.random.default_rng(0).random((20, 12, 12)).astype(np.float32), True),
        uploads.npy(np.random.default_rng(0).integers(0, 256, (16, 16, 16), dtype=np.uint8)),
        uploads.series(depth=8, side=16),
        uploads.metaimage(np.zeros((10, 12, 14))),
    ],
    ids=["nii.gz", "npy", "dicom-series", "metaimage"],
)
def test_a_3d_classifier_reads_every_volume_format(served, data):
    result = _run(served[1], "smoke-3d", data)
    assert len(result["slices"]["input"]) == 16
    assert len(result["slices"]["overlay"]) == 16


def test_a_2d_detector_returns_boxes_in_the_shown_image(served):
    result = _run(
        served[1],
        "smoke-boxes",
        uploads.dicom(np.random.default_rng(0).integers(0, 3000, (64, 64))),
    )
    assert result["task"] == "detection"
    assert isinstance(result["boxes"], list)
    width, height = result["image"]["width"], result["image"]["height"]
    for box in result["boxes"]:
        assert 0 <= box["x1"] <= box["x2"] <= width + 1e-3
        assert 0 <= box["y1"] <= box["y2"] <= height + 1e-3
        assert box["label"] in served[1]["smoke-boxes"].info.class_names


@pytest.mark.parametrize(
    "data",
    [
        uploads.nifti(np.random.default_rng(0).random((32, 32, 32)).astype(np.float32)),
        uploads.series(depth=32, side=32),
    ],
    ids=["nifti", "dicom-series"],
)
def test_a_3d_detector_returns_boxes_on_the_slices_it_shows(served, data):
    result = _run(served[1], "smoke-boxes-3d", data)
    slices = len(result["slices"]["input"])
    for box in result["boxes"]:
        assert 0 <= box["first_slice"] <= box["last_slice"] < slices
        assert len(box["world_mm"]) == 6


def test_segmentation_returns_an_overlay_per_slice_and_class_volumes(served):
    volume = np.random.default_rng(0).random((32, 32, 32)).astype(np.float32)
    result = _run(served[1], "smoke-masks", uploads.nifti(volume, affine=np.eye(4)))
    assert len(result["slices"]["input"]) == len(result["slices"]["overlay"]) == 16
    for segment in result["segments"]:
        assert segment["volume_ml"] == pytest.approx(segment["voxels"] * 8 / 1000, rel=1e-3)


def test_models_that_resample_refuse_a_volume_without_voxel_size(served):
    with pytest.raises(UploadError, match="no voxel size"):
        _run(served[1], "smoke-masks", uploads.npy(np.zeros((16, 16, 16), np.float32)))


def test_a_volume_model_refuses_an_image_and_an_image_model_a_volume(served):
    with pytest.raises(UploadError, match="reads 3D volumes"):
        _run(served[1], "smoke-masks", uploads.raster("PNG"))
    with pytest.raises(UploadError, match="reads 2D images"):
        _run(served[1], "smoke-2d", uploads.nifti(np.zeros((4, 4, 4), np.float32)))


def _region(side=256):
    from io import BytesIO

    from PIL import Image

    image = np.full((side, side, 3), 240, np.uint8)
    image[32:-32, 32:-32] = (220, 150, 190)
    image[96:128, 96:128] = (90, 40, 120)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, "TIFF")
    return buffer.getvalue()


def test_a_slide_region_is_tiled_encoded_and_labelled_region_level(served):
    result = _run(served[1], "smoke-slides", _region())
    assert result["task"] == "slide"
    assert REGION_NOTE in result["notes"]
    assert result["image"]["overlay_png"] is not None
    assert len(result["classification"]["probabilities"]) == 2


def test_a_blank_region_has_no_tissue(served):
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (128, 128), (255, 255, 255)).save(buffer, "PNG")
    with pytest.raises(UploadError, match="no 32-pixel tiles"):
        _run(served[1], "smoke-slides", buffer.getvalue())


def test_published_examples_run_or_return_their_figure(served):
    listings, models = served
    from opendiagnostics.serve.app import _demo

    for name in PROJECTS:
        model = models[name]
        for sample in listings[name].demos:
            upload, truth = _demo(model, sample)
            result = predict(model, upload, truth, 2)
            assert result["truth"] == "a"
            assert result["image"]["input_png"].startswith("data:image/png")
            precomputed = name in ("smoke-boxes-3d", "smoke-masks")
            assert result["precomputed"] is precomputed
