"""3D crops saved as ``uint8`` ``.npy`` arrays and listed in a CSV manifest.

Each row names a ``(D, H, W)`` array of ``size`` voxels a side, relative to the manifest, its
patient ID, and its label. Voxels are already windowed to 0-255, so an array becomes a
``(1, D, H, W)`` tensor in ``[0, 1]`` by dividing by 255, the way the demo reads an uploaded
``uint8`` volume. The manifest is read in :meth:`load`, so the module can be built from a
run's config where the data is absent, as the inference service does.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch

from opendiagnostics.data.base import DatasetInfo, MedicalDataModule, Source

COLUMNS = ("path", "patient_id", "label")


class NpyVolumes:
    def __init__(self, paths: list[str], labels: list[int], size: int) -> None:
        self.paths = paths
        self.labels = labels
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        volume = np.load(self.paths[index])
        if volume.shape != (self.size,) * 3 or volume.dtype != np.uint8:
            raise ValueError(
                f"{self.paths[index]} is a {volume.dtype} array shaped {volume.shape}; expected "
                f"uint8 {(self.size,) * 3}. Rebuild the crops or set size to match them."
            )
        return torch.from_numpy(volume[None]).float().div(255), self.labels[index]


class NpyVolumeDataModule(MedicalDataModule):
    """``uint8`` cubes of ``size`` voxels in ``.npy`` files, listed in ``manifest`` with the
    columns ``path``, ``patient_id`` and ``label``; each label is one of ``class_names``."""

    def __init__(
        self,
        manifest: str,
        class_names: list[str],
        size: int,
        license: str = "unknown",
        citation: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.manifest = Path(manifest)
        self.class_names = list(class_names)
        self.size = size
        self.info = DatasetInfo(
            label_mode="binary" if len(class_names) == 2 else "multiclass",
            class_names=tuple(class_names),
            in_channels=1,
            spatial_dims=3,
            license=license,
            citation=citation,
        )

    def load(self) -> Source:
        with self.manifest.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"{self.manifest} has no rows")
        if missing := [c for c in COLUMNS if c not in rows[0]]:
            raise ValueError(f"{self.manifest} lacks the columns {missing}")
        if unknown := sorted({r["label"] for r in rows} - set(self.class_names)):
            raise ValueError(f"{self.manifest} has labels that are not in class_names: {unknown}")
        labels = [self.class_names.index(r["label"]) for r in rows]
        return Source(
            dataset=NpyVolumes(
                [str(self.manifest.parent / r["path"]) for r in rows], labels, self.size
            ),
            sample_ids=[r["path"] for r in rows],
            patient_ids=[r["patient_id"] for r in rows],
            strata=list(labels),
            fingerprint={"manifest": str(self.manifest), "rows": len(rows)},
        )
