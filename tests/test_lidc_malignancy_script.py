"""The pure parts of scripts/datasets/lidc_malignancy.py: labels, world centers, and crops."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "datasets"))

import lidc_malignancy as lm  # noqa: E402

AXIAL = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
SCAN = lm.Geometry(origin=(-180.0, -170.0, -300.0), spacing=(0.7, 0.7, 1.25), direction=AXIAL)


@pytest.mark.parametrize(
    ("ratings", "label"),
    [
        ((1, 2, 2), "benign"),
        ((4, 4, 5, 2), "malignant"),
        ((2, 3, 4), None),
        ((2, 3, 4, 4), "malignant"),
        ((2, 2, 3, 4), "benign"),
        ((5, 5), None),
    ],
    ids=["benign", "malignant", "median-3", "median-3.5", "median-2.5", "two-readers"],
)
def test_the_median_rating_labels_nodules_marked_by_three_readers(ratings, label):
    assert lm.label_of(ratings) == label


def test_a_reader_center_maps_pixels_through_the_scan_and_keeps_slice_z():
    center = lm.read_center([(10, 20, -100.0), (30, 40, -102.5)], SCAN)
    assert center == pytest.approx([-180 + 20 * 0.7, -170 + 30 * 0.7, -101.25])


def test_a_tilted_scan_is_refused():
    tilted = lm.Geometry(SCAN.origin, SCAN.spacing, (1, 0, 0.1, 0, 1, 0, 0, 0, 1))
    with pytest.raises(ValueError, match="not axial"):
        lm.read_center([(0, 0, 0.0)], tilted)


def test_a_nodule_is_the_mean_of_its_readers_centers():
    reads = [
        lm.Read(4, ((0, 0, 10.0),), 6.0),
        lm.Read(5, ((10, 0, 20.0),), 8.0),
        lm.Read(2, ((20, 0, 30.0),), 9.0),
    ]
    found = lm.nodule("LIDC-IDRI-0001", "1.2.3", 4, reads, SCAN)
    assert found.center == pytest.approx((-173.0, -170.0, 20.0))
    assert (found.ratings, found.diameter_mm, found.name) == ((4, 5, 2), 8.0, "1.2.3_04")


def _ball(center, radius=5.0):
    """A scan of air with a 100 HU ball of ``radius`` mm around world ``center``."""
    shape = (80, 160, 160)
    k, j, i = np.indices(shape)
    world = SCAN.to_world(np.stack([i, j, k], axis=-1).reshape(-1, 3)).reshape(*shape, 3)
    inside = np.linalg.norm(world - np.asarray(center), axis=-1) <= radius
    return np.where(inside, 100, -1000).astype(np.int16)


def test_a_crop_centers_the_nodule_at_one_millimetre_and_windows_hu():
    center = (-120.0, -100.0, -260.0)
    cube = lm.crop(_ball(center), SCAN, center)
    assert (cube.shape, cube.dtype) == ((64, 64, 64), np.uint8)
    assert cube.min() == 0
    assert cube.max() == round(1100 / 1400 * 255)
    bright = np.argwhere(cube > 128)
    assert bright.mean(axis=0) == pytest.approx([31.5] * 3, abs=0.6)
    assert bright.max(axis=0) - bright.min(axis=0) == pytest.approx([9] * 3, abs=2)


def test_a_crop_past_the_scan_edge_is_air_and_one_wholly_outside_is_all_air():
    tissue = np.zeros((80, 160, 160), np.int16)
    edge = lm.crop(tissue, SCAN, (-180.0, -170.0, -300.0))
    assert edge[:31, :31, :31].max() == 0
    assert edge[33:, 33:, 33:].min() == round(1000 / 1400 * 255)
    assert lm.crop(tissue, SCAN, (500.0, 500.0, 500.0)).max() == 0


def _nodule(uid, number, ratings, center=(0.0, 0.0, 0.0)):
    return lm.Nodule("LIDC-IDRI-0001", uid, number, center, ratings, 7.25)


def test_the_manifest_lists_kept_nodules_with_patient_and_rating():
    rows = lm.manifest_rows([_nodule("s1", 0, (4, 5, 4)), _nodule("s1", 1, (3, 3, 3))])
    assert rows == [
        {
            "path": "crops/s1_00.npy",
            "patient_id": "LIDC-IDRI-0001",
            "label": "malignant",
            "series_uid": "s1",
            "readers": "3",
            "malignancy_median": "4",
            "diameter_mm": "7.2",
            "center_x": "0.00",
            "center_y": "0.00",
            "center_z": "0.00",
        }
    ]
    assert list(rows[0]) == list(lm.COLUMNS)


def test_centers_are_checked_against_luna16_within_5_mm_or_the_radius():
    annotations = [
        {"seriesuid": "s1", "coordX": "0", "coordY": "0", "coordZ": "4", "diameter_mm": "4"},
        {"seriesuid": "s2", "coordX": "0", "coordY": "0", "coordZ": "9", "diameter_mm": "20"},
    ]
    nodules = [
        _nodule("s1", 0, (4, 4, 4)),
        _nodule("s2", 0, (4, 4, 4)),
        _nodule("s1", 1, (4, 4, 4), (0.0, 0.0, 30.0)),
        _nodule("s3", 0, (4, 4, 4)),
    ]
    assert lm.matched(nodules, annotations) == 0.5
    assert lm.matched([], annotations) == 0.0


def test_scans_are_found_by_series_uid_in_either_format(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "1.2.3.nii.gz").touch()
    (tmp_path / "subset0").mkdir()
    (tmp_path / "subset0" / "4.5.6.mhd").touch()
    (tmp_path / "subset0" / "4.5.6.raw").touch()
    assert lm.scan_files(tmp_path) == {
        "1.2.3": tmp_path / "images" / "1.2.3.nii.gz",
        "4.5.6": tmp_path / "subset0" / "4.5.6.mhd",
    }


def test_build_without_scans_says_to_run_luna16(tmp_path):
    with pytest.raises(SystemExit, match=r"run luna16\.py"):
        lm.main(["build", "--luna16", str(tmp_path), "--out", str(tmp_path / "out")])


def test_crop_scan_writes_each_nodule_of_one_scan(tmp_path, monkeypatch):
    center = (-120.0, -100.0, -260.0)
    monkeypatch.setattr(lm, "read_scan", lambda path: (_ball(center), SCAN))
    wanted = [(tmp_path / "a.npy", center), (tmp_path / "b.npy", (0.0, 0.0, 0.0))]
    assert lm.crop_scan((tmp_path / "scan.nii.gz", wanted)) == 2
    assert np.load(tmp_path / "a.npy").max() > 128
    assert np.load(tmp_path / "b.npy").max() == 0


def test_build_crops_kept_nodules_and_writes_the_manifest(tmp_path, monkeypatch):
    luna = tmp_path / "luna16"
    (luna / "images").mkdir(parents=True)
    (luna / "images" / "s1.nii.gz").touch()
    (luna / "archives").mkdir()
    with (luna / "archives" / "annotations.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"])
        writer.writerow(["s1", "-120", "-100", "-260", "8"])
    center = (-120.0, -100.0, -260.0)
    found = [_nodule("s1", 0, (4, 5, 5), center), _nodule("s1", 1, (3, 3, 3), center)]
    monkeypatch.setattr(lm, "find_nodules", lambda scans: found)
    monkeypatch.setattr(lm, "read_scan", lambda path: (_ball(center), SCAN))
    out = tmp_path / "out"
    assert lm.main(["build", "--luna16", str(luna), "--out", str(out), "--workers", "1"]) == 0
    with (out / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["path"], r["label"]) for r in rows] == [("crops/s1_00.npy", "malignant")]
    assert sorted(p.name for p in (out / "crops").iterdir()) == ["s1_00.npy"]


def test_build_stops_when_centers_miss_luna16(tmp_path, monkeypatch):
    luna = tmp_path / "luna16"
    (luna / "archives").mkdir(parents=True)
    (luna / "s1.mhd").touch()
    (luna / "archives" / "annotations.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,diameter_mm\ns1,90,90,90,8\n"
    )
    monkeypatch.setattr(lm, "find_nodules", lambda scans: [_nodule("s1", 0, (5, 5, 5))])
    with pytest.raises(SystemExit, match=r"only 0\.0% of nodules"):
        lm.main(["build", "--luna16", str(luna), "--out", str(tmp_path / "out")])


def test_crop_writes_one_demo_upload_around_a_world_point(tmp_path, monkeypatch):
    center = (-120.0, -100.0, -260.0)
    monkeypatch.setattr(lm, "read_scan", lambda path: (_ball(center), SCAN))
    out = tmp_path / "nodule.npy"
    args = ["crop", "scan.nii.gz", "--center", *map(str, center), "--out", str(out)]
    assert lm.main(args) == 0
    assert np.array_equal(np.load(out), lm.crop(_ball(center), SCAN, center))
