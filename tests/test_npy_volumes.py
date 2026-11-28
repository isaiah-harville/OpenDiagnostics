import csv
import pickle

import numpy as np
import pytest
import yaml

from opendiagnostics.cli import load_data_module
from opendiagnostics.data import NpyVolumeDataModule

NAMES = ["benign", "malignant"]


def _crops(root, patients=10, size=8, shape=None, dtype=np.uint8):
    rows = []
    for p in range(patients):
        for n in range(2):
            path = f"crops/{p}_{n}.npy"
            (root / "crops").mkdir(exist_ok=True)
            np.save(root / path, np.full(shape or (size,) * 3, 51 * (p % 5), dtype))
            rows.append({"path": path, "patient_id": f"LIDC-{p}", "label": NAMES[p % 2]})
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root / "manifest.csv"


def test_crops_load_as_unit_range_volumes_split_by_patient(tmp_path):
    data = NpyVolumeDataModule(
        manifest=str(_crops(tmp_path)), class_names=NAMES, size=8, split="patient", batch_size=4
    )
    data.setup()
    batch = next(iter(data.train_dataloader()))
    assert tuple(batch["image"].shape) == (4, 1, 8, 8, 8)
    assert {round(v, 3) for v in batch["image"].unique().tolist()} <= {0, 0.2, 0.4, 0.6, 0.8}
    patients = [{data.source.patient_ids[i] for i in idx} for idx in data.splits.values()]
    assert sum(map(len, patients)) == len(set().union(*patients)) == 10
    assert data.info.spatial_dims == 3
    assert data.info.label_mode == "binary"
    assert pickle.loads(pickle.dumps(data.source.dataset))[0][1] in (0, 1)


@pytest.mark.parametrize(
    ("crops", "message"),
    [
        ({"shape": (8, 8, 7)}, r"shaped \(8, 8, 7\)"),
        ({"dtype": np.int16}, "int16 array"),
    ],
    ids=["shape", "dtype"],
)
def test_a_crop_of_the_wrong_shape_or_type_says_how_to_fix_it(tmp_path, crops, message):
    data = NpyVolumeDataModule(manifest=str(_crops(tmp_path, **crops)), class_names=NAMES, size=8)
    with pytest.raises(ValueError, match=message):
        data.load().dataset[0]


def test_a_label_outside_class_names_is_refused(tmp_path):
    data = NpyVolumeDataModule(
        manifest=str(_crops(tmp_path)), class_names=["benign", "cancer"], size=8
    )
    with pytest.raises(ValueError, match=r"not in class_names: \['malignant'\]"):
        data.load()


def test_the_project_config_builds_its_data_module_without_the_crops(root):
    config = yaml.safe_load((root / "models/lidc-malignancy-r3d18/config.yaml").read_text())
    data = load_data_module(config)
    assert isinstance(data, NpyVolumeDataModule)
    assert not data.manifest.exists()
    assert (data.size, data.info.class_names, data.info.license) == (
        64,
        ("benign", "malignant"),
        "CC BY 3.0",
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [("path,patient_id,label\n", "has no rows"), ("path,label\na.npy,benign\n", "patient_id")],
    ids=["empty", "no-patient-column"],
)
def test_a_manifest_without_rows_or_columns_is_refused(tmp_path, text, message):
    (tmp_path / "manifest.csv").write_text(text)
    data = NpyVolumeDataModule(manifest=str(tmp_path / "manifest.csv"), class_names=NAMES, size=8)
    with pytest.raises(ValueError, match=message):
        data.load()
