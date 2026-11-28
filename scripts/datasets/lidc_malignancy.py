# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["pylidc==0.2.3", "numpy<1.24", "setuptools<81", "scipy", "SimpleITK>=2.3"]
# ///
"""Build LIDC-IDRI nodule malignancy crops from the LUNA16 scans and pylidc's reader marks.

    uv run scripts/datasets/lidc_malignancy.py build [--luna16 data/luna16]
        [--out data/lidc-malignancy] [--workers 4]
    uv run scripts/datasets/lidc_malignancy.py crop CT.nii.gz --center X Y Z --out nodule.npy

``build`` reads the CT scans that ``luna16.py`` wrote (``images/<series uid>.nii.gz``) or
LUNA16's own ``.mhd`` files, anywhere under ``--luna16``. The radiologists' marks and
malignancy ratings come from the database bundled with pylidc, built from LIDC-IDRI's XML
(CC BY 3.0), so nothing else is downloaded. pylidc 0.2.3 is unmaintained and needs
NumPy < 1.24 and setuptools < 81, hence Python 3.11; uv installs both.

The protocol of Al-Shabi et al. (arXiv 2012.14117) and Shen et al. (2017):

1. pylidc clusters the readers' marks of nodules of 3 mm or more into nodules.
2. A nodule marked by fewer than three readers is dropped.
3. The label is the median of the readers' malignancy ratings (1 to 5): below 3 is benign,
   above 3 malignant, exactly 3 is dropped.

Each nodule's center is the mean of its readers' contour centroids, in world LPS mm. Its
crop is a 64 mm cube at 1 mm voxels, axes (z, y, x) in LPS order, resampled linearly from
the scan, with HU windowed from -1000 to 400 into ``uint8`` 0 to 255. ``crops/`` holds one
``.npy`` per nodule and ``manifest.csv`` lists them with the LIDC patient ID. Rerunning
skips crops already written.

When ``--luna16`` holds LUNA16's ``annotations.csv`` (``luna16.py`` keeps it in
``archives/``), every center is checked against LUNA16's own nodule list for the same
scans, which catches a coordinate mistake; build stops if fewer than 80% match.

``crop`` cuts the same cube from any CT that SimpleITK reads around a world LPS point, to
make an upload for the demo.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).parent))

from _download import write_manifest

SIZE = 64
SPACING = 1.0
WINDOW = (-1000.0, 400.0)
AIR = -1024.0
MIN_READERS = 3
CLASS_NAMES = ("benign", "malignant")
COLUMNS = (
    "path",
    "patient_id",
    "label",
    "series_uid",
    "readers",
    "malignancy_median",
    "diameter_mm",
    "center_x",
    "center_y",
    "center_z",
)
MATCH_MM = 5.0
MIN_MATCHED = 0.8

World = tuple[float, float, float]


@dataclass(frozen=True)
class Geometry:
    """A scan's voxel grid: index ``(x, y, z)`` maps to ``origin + direction @ (spacing *
    index)`` in world LPS mm, the convention of ITK and DICOM."""

    origin: tuple[float, ...]
    spacing: tuple[float, ...]
    direction: tuple[float, ...]

    @property
    def matrix(self) -> np.ndarray:
        return np.reshape(self.direction, (3, 3)) * np.asarray(self.spacing)

    def to_world(self, index: np.ndarray) -> np.ndarray:
        return np.asarray(self.origin) + np.asarray(index, float) @ self.matrix.T

    def to_index(self, world: np.ndarray) -> np.ndarray:
        return (np.asarray(world, float) - self.origin) @ np.linalg.inv(self.matrix).T


@dataclass(frozen=True)
class Read:
    """One reader's mark of a nodule: a 1-5 malignancy rating, the outline points as ``(column,
    row, slice z in mm)``, and pylidc's diameter estimate."""

    malignancy: int
    points: tuple[tuple[float, float, float], ...]
    diameter_mm: float


@dataclass(frozen=True)
class Nodule:
    patient_id: str
    series_uid: str
    number: int
    center: World
    ratings: tuple[int, ...]
    diameter_mm: float

    @property
    def name(self) -> str:
        return f"{self.series_uid}_{self.number:02d}"


def label_of(ratings: Sequence[int], min_readers: int = MIN_READERS) -> str | None:
    """Benign or malignant by the median rating, or None for a nodule the protocol drops."""
    if len(ratings) < min_readers:
        return None
    median = statistics.median(ratings)
    return None if median == 3 else CLASS_NAMES[median > 3]


def read_center(points: Iterable[tuple[float, float, float]], geometry: Geometry) -> np.ndarray:
    """The mean of an outline's points in world mm. Columns and rows go through the scan's
    in-plane geometry; each point's z is its slice position, so slice order does not matter."""
    if abs(geometry.direction[2]) > 1e-3 or abs(geometry.direction[5]) > 1e-3:
        raise ValueError(f"the scan is not axial (direction {geometry.direction})")
    marks = np.asarray(list(points), float)
    world = geometry.to_world(np.c_[marks[:, :2], np.zeros(len(marks))])
    world[:, 2] = marks[:, 2]
    return world.mean(axis=0)


def nodule(
    patient_id: str, series_uid: str, number: int, reads: Sequence[Read], geometry: Geometry
) -> Nodule:
    center = np.mean([read_center(r.points, geometry) for r in reads], axis=0)
    return Nodule(
        patient_id,
        series_uid,
        number,
        (float(center[0]), float(center[1]), float(center[2])),
        tuple(r.malignancy for r in reads),
        float(statistics.median(r.diameter_mm for r in reads)),
    )


def crop(
    volume: np.ndarray,
    geometry: Geometry,
    center: Sequence[float],
    size: int = SIZE,
    spacing: float = SPACING,
    window: tuple[float, float] = WINDOW,
) -> np.ndarray:
    """A ``uint8`` cube of ``size`` voxels ``spacing`` mm apart centered on ``center``, axes
    ``(z, y, x)``. ``volume`` is the scan's ``(z, y, x)`` HU array; outside it is air."""
    offsets = (np.arange(size) - (size - 1) / 2) * spacing
    z, y, x = np.meshgrid(*(offsets + center[k] for k in (2, 1, 0)), indexing="ij")
    index = geometry.to_index(np.stack([x, y, z], axis=-1).reshape(-1, 3))[:, ::-1]
    low = np.clip(np.floor(index.min(axis=0)).astype(int) - 1, 0, volume.shape)
    high = np.clip(np.ceil(index.max(axis=0)).astype(int) + 2, 0, volume.shape)
    block = volume[tuple(slice(a, b) for a, b in zip(low, high, strict=True))]
    if block.size == 0:
        hu = np.full(len(index), AIR, np.float32)
    else:
        hu = map_coordinates(
            block.astype(np.float32), (index - low).T, order=1, mode="constant", cval=AIR
        )
    scaled = (hu - window[0]) / (window[1] - window[0]) * 255
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8).reshape(size, size, size)


def matched(nodules: Sequence[Nodule], annotations: Sequence[dict[str, str]]) -> float:
    """The share of nodules within ``MATCH_MM`` mm, or the LUNA16 nodule's radius if larger,
    of a nodule in LUNA16's ``annotations.csv`` on the same scan."""
    by_series: dict[str, list[tuple[np.ndarray, float]]] = {}
    for row in annotations:
        point = np.array([float(row[k]) for k in ("coordX", "coordY", "coordZ")])
        by_series.setdefault(row["seriesuid"], []).append((point, float(row["diameter_mm"])))
    hits = sum(
        any(
            np.linalg.norm(np.asarray(n.center) - point) <= max(MATCH_MM, diameter / 2)
            for point, diameter in by_series.get(n.series_uid, [])
        )
        for n in nodules
    )
    return hits / len(nodules) if nodules else 0.0


def manifest_rows(nodules: Iterable[Nodule]) -> list[dict[str, str]]:
    rows = []
    for n in nodules:
        label = label_of(n.ratings)
        if label is None:
            continue
        rows.append(
            {
                "path": f"crops/{n.name}.npy",
                "patient_id": n.patient_id,
                "label": label,
                "series_uid": n.series_uid,
                "readers": str(len(n.ratings)),
                "malignancy_median": f"{statistics.median(n.ratings):g}",
                "diameter_mm": f"{n.diameter_mm:.1f}",
                **{f"center_{a}": f"{v:.2f}" for a, v in zip("xyz", n.center, strict=True)},
            }
        )
    return rows


def scan_files(root: Path) -> dict[str, Path]:
    """Each scan under ``root`` by series UID: ``<uid>.nii.gz`` or ``<uid>.mhd``."""
    found = {}
    for path in sorted(root.rglob("*")):
        for suffix in (".nii.gz", ".mhd"):
            if path.name.endswith(suffix):
                found[path.name.removesuffix(suffix)] = path
    return found


def read_scan(path: Path) -> tuple[np.ndarray, Geometry]:
    import SimpleITK as sitk  # ty: ignore[import-not-found]

    image = sitk.ReadImage(str(path))
    geometry = Geometry(image.GetOrigin(), image.GetSpacing(), image.GetDirection())
    return sitk.GetArrayFromImage(image), geometry


def read_geometry(path: Path) -> Geometry:
    import SimpleITK as sitk  # ty: ignore[import-not-found]

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return Geometry(reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection())


def find_nodules(scans: dict[str, Path]) -> list[Nodule]:
    """Every pylidc nodule cluster on the given scans, with its readers' ratings."""
    import pylidc as pl  # ty: ignore[import-not-found]

    nodules = []
    for scan in pl.query(pl.Scan).filter(pl.Scan.series_instance_uid.in_(list(scans))).all():
        geometry = read_geometry(scans[scan.series_instance_uid])
        for number, marks in enumerate(scan.cluster_annotations(verbose=False)):
            reads = [
                Read(
                    int(a.malignancy),
                    tuple(
                        (float(col), float(row), float(c.image_z_position))
                        for c in a.contours
                        if c.inclusion
                        for row, col in c.to_matrix(include_k=False)
                    ),
                    float(a.diameter),
                )
                for a in marks
            ]
            nodules.append(
                nodule(scan.patient_id, scan.series_instance_uid, number, reads, geometry)
            )
    return nodules


def crop_scan(job: tuple[Path, list[tuple[Path, World]]]) -> int:
    path, wanted = job
    volume, geometry = read_scan(path)
    for out, center in wanted:
        np.save(out, crop(volume, geometry, center))
    return len(wanted)


def build(luna16: Path, out: Path, workers: int) -> int:
    scans = scan_files(luna16)
    if not scans:
        raise SystemExit(f"no <series uid>.nii.gz or .mhd scans under {luna16}; run luna16.py")
    print(f"{len(scans)} scans under {luna16}", file=sys.stderr)
    nodules = find_nodules(scans)
    rows = manifest_rows(nodules)
    kept = [n for n in nodules if label_of(n.ratings) is not None]
    labels = [r["label"] for r in rows]
    print(
        f"{len(nodules)} nodules; kept {len(rows)} ({labels.count('benign')} benign, "
        f"{labels.count('malignant')} malignant) from {len({r['patient_id'] for r in rows})} "
        "patients",
        file=sys.stderr,
    )
    annotations = luna16 / "archives" / "annotations.csv"
    if annotations.exists():
        with annotations.open(newline="") as handle:
            share = matched(kept, list(csv.DictReader(handle)))
        print(f"{share:.1%} of kept nodules match a LUNA16 nodule", file=sys.stderr)
        if share < MIN_MATCHED:
            raise SystemExit(
                f"only {share:.1%} of nodules lie on a LUNA16 nodule; the scans' coordinates "
                "do not match the readers' marks. Check that the scans are LUNA16's."
            )
    (out / "crops").mkdir(parents=True, exist_ok=True)
    jobs: dict[str, list[tuple[Path, World]]] = {}
    for n in kept:
        target = out / "crops" / f"{n.name}.npy"
        if not target.exists():
            jobs.setdefault(n.series_uid, []).append((target, n.center))
    work = [(scans[uid], wanted) for uid, wanted in jobs.items()]
    if workers <= 1:
        done = sum(map(crop_scan, work))
    else:
        with ProcessPoolExecutor(workers) as pool:
            done = sum(pool.map(crop_scan, work))
    print(f"cropped {done} nodules from {len(work)} scans", file=sys.stderr)
    write_manifest(out, rows, COLUMNS)
    return 0


def crop_one(scan: Path, center: World, out: Path) -> int:
    volume, geometry = read_scan(scan)
    np.save(out, crop(volume, geometry, center))
    print(f"wrote {out}: {SIZE}³ uint8 at {SPACING:g} mm around {center}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("build", help="crops and manifest from LUNA16 and pylidc")
    making.add_argument("--luna16", type=Path, default=Path("data/luna16"))
    making.add_argument("--out", type=Path, default=Path("data/lidc-malignancy"))
    making.add_argument("--workers", type=int, default=4)
    one = commands.add_parser("crop", help="one demo crop around a world LPS point")
    one.add_argument("scan", type=Path)
    one.add_argument("--center", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    one.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "crop":
        x, y, z = args.center
        return crop_one(args.scan, (x, y, z), args.out)
    return build(args.luna16, args.out, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
