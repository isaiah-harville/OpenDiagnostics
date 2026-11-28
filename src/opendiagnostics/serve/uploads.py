"""Read an upload from bytes, in memory, into a :class:`Raster`, :class:`Dicom` or
:class:`Volume`. The format comes from the first bytes, never the file name; see
``deploy/serving.md`` for the formats and limits.

Nothing is written to disk. Gzip and zip members are inflated with a byte budget, so a
small upload cannot expand past the caps, and zip members are only read, never extracted.
Files go through the MONAI readers the training pipeline uses (``PILReader``,
``PydicomReader``, ``NibabelReader``), called on parsed objects instead of paths; MetaImage
headers are parsed here because ITK reads only from paths.
"""

from __future__ import annotations

import io
import posixpath
import zipfile
import zlib
from dataclasses import dataclass
from typing import Any, cast

import nibabel as nib
import numpy as np
import pydicom
import pydicom.errors
import torch
from monai.data import MetaTensor, NibabelReader, PydicomReader
from monai.transforms import EnsureChannelFirst
from nibabel.spatialimages import HeaderDataError
from nibabel.wrapstruct import WrapStructError
from PIL import Image, UnidentifiedImageError
from pydicom.dataset import Dataset

from opendiagnostics.serve.metaimage import MetaImageError, read_metaimage

MB = 1024 * 1024
# Cloudflare, in front of the site, refuses request bodies over 100 MB.
MAX_UPLOAD_BYTES = 95 * MB
MAX_INFLATED_BYTES = 512 * MB
MAX_SIDE = 8192
MAX_PIXELS = 8192 * 8192
MAX_VOLUME_SIDE = 1024
MAX_VOXELS = 512 * 512 * 768
MAX_MEMBERS = 2048
RASTER_FORMATS = {"PNG", "JPEG", "TIFF"}
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

PNG, JPEG = b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"
TIFF = (b"II*\x00", b"MM\x00*")
NPY, GZIP, ZIP = b"\x93NUMPY", b"\x1f\x8b", b"PK\x03\x04"
FORMATS = "PNG, JPEG, TIFF, DICOM, a zipped DICOM series, NIfTI, a zipped MetaImage or .npy"


class UploadError(ValueError):
    """The upload cannot be read; ``status`` is the HTTP status and the message says why."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Raster:
    """A PNG, JPEG or TIFF, decoded."""

    image: Image.Image


@dataclass(frozen=True)
class Dicom:
    """One single-frame DICOM file, parsed; its pixels are decoded on first use."""

    dataset: Dataset


@dataclass(frozen=True)
class Volume:
    """A volume as MONAI's ``LoadImage`` gives it: ``(C, X, Y, Z)`` with a voxel-to-RAS affine.
    ``geometry`` is false for a ``.npy`` array, whose affine is the identity; ``stored`` is
    the file's voxel type."""

    image: MetaTensor
    geometry: bool
    stored: np.dtype

    def depth_first(self) -> np.ndarray:
        """The first channel as ``(Z, Y, X)``: how ``.npy`` volumes and the MedMNIST 3D data
        are stored."""
        return np.ascontiguousarray(self.image[0].numpy().T)


Upload = Raster | Dicom | Volume


def loaded(reader: Any, parsed: Any) -> MetaTensor:
    """What ``LoadImage(image_only=True, ensure_channel_first=True)`` returns for a file the
    ``reader`` read as ``parsed``: the same steps, on an object instead of a path."""
    array, meta = reader.get_data(parsed)
    array = np.asarray(array, dtype=np.float32)
    meta["filename_or_obj"] = "upload"
    image = MetaTensor.ensure_torch_and_prune_meta(array, meta)
    return cast(MetaTensor, EnsureChannelFirst()(image, meta_dict=meta))


def read_with(reader: Any, parsed: Any, names: list[Any]) -> MetaTensor:
    """``parsed`` read by a MONAI ``reader`` as ``LoadImage`` would, with ``names`` standing
    in for its file names."""
    reader.filenames = names
    reader.has_series = isinstance(parsed, list)
    return loaded(reader, parsed)


def dicom_image(dataset: Dataset) -> MetaTensor:
    """A single DICOM file, read the way ``PydicomReader`` reads one from disk."""
    try:
        return read_with(PydicomReader(), dataset, ["upload"])
    except (NotImplementedError, RuntimeError) as error:
        raise UploadError(
            422,
            "the DICOM pixel data could not be decoded; compressed transfer syntaxes such as "
            "JPEG 2000 are not supported, so export the image uncompressed",
        ) from error


def _inflate(data: bytes, budget: int, wbits: int = zlib.MAX_WBITS | 16) -> bytes:
    inflater = zlib.decompressobj(wbits=wbits)
    try:
        out = inflater.decompress(data, budget + 1)
    except zlib.error as error:
        raise UploadError(422, "the compressed data is corrupt") from error
    if len(out) > budget or inflater.unconsumed_tail:
        raise UploadError(413, f"the upload unpacks to more than {budget // MB} MB")
    return out


def _check_volume(shape: tuple[int, ...]) -> None:
    if max(shape) > MAX_VOLUME_SIDE:
        raise UploadError(413, f"volumes may be at most {MAX_VOLUME_SIDE} voxels on a side")
    if int(np.prod(shape, dtype=np.int64)) > MAX_VOXELS:
        raise UploadError(413, f"volumes may hold at most {MAX_VOXELS:,} voxels")


def _finite(image: MetaTensor, geometry: bool, stored: Any) -> Volume:
    if image.ndim != 4:
        raise UploadError(422, f"expected a 3D volume, got an array shaped {tuple(image.shape)}")
    if not torch.isfinite(image).all():
        raise UploadError(422, "the volume contains NaN or infinite values")
    return Volume(image, geometry, np.dtype(stored))


def _npy(data: bytes) -> Volume:
    try:
        array = np.load(io.BytesIO(data), allow_pickle=False)
    except ValueError as error:
        raise UploadError(422, "the .npy file could not be read") from error
    array = np.squeeze(array)
    if array.ndim != 3:
        raise UploadError(422, f"expected a 3D volume, got an array shaped {array.shape}")
    _check_volume(array.shape)
    if not (np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)):
        raise UploadError(422, f"expected numbers, got an array of {array.dtype}")
    voxels = torch.from_numpy(np.ascontiguousarray(array.T, dtype=np.float32))
    return _finite(MetaTensor(voxels[None], affine=torch.eye(4)), False, array.dtype)


def _nifti(data: bytes) -> Volume:
    sizes = {int.from_bytes(data[:4], order) for order in ("little", "big")}
    image_class = nib.Nifti1Image if 348 in sizes else nib.Nifti2Image if 540 in sizes else None
    if image_class is None:
        raise UploadError(415, f"upload one of: {FORMATS}")
    try:
        image = image_class.from_bytes(data)
        _check_volume(image.shape)
        loaded = read_with(NibabelReader(), image, ["upload"])
        return _finite(loaded, True, image.get_data_dtype())
    except (HeaderDataError, WrapStructError, ValueError, EOFError) as error:
        raise UploadError(422, f"the NIfTI file could not be read: {error}") from error


def _raster(data: bytes) -> Raster:
    try:
        image = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise UploadError(413 if "exceeds limit" in str(error) else 415, str(error)) from error
    if image.format not in RASTER_FORMATS:
        raise UploadError(415, f"upload one of: {FORMATS}")
    if max(image.size) > MAX_SIDE or image.size[0] * image.size[1] > MAX_PIXELS:
        raise UploadError(413, f"images may be at most {MAX_SIDE} pixels on a side")
    try:
        image.load()
    except (OSError, Image.DecompressionBombError) as error:
        raise UploadError(422, "the file could not be decoded as an image") from error
    return Raster(image)


def _dicom_dataset(data: bytes) -> Dataset:
    try:
        return pydicom.dcmread(io.BytesIO(data))
    except (pydicom.errors.InvalidDicomError, ValueError, EOFError, OSError) as error:
        raise UploadError(422, "the DICOM file could not be read") from error


def _dicom(data: bytes) -> Dicom:
    dataset = _dicom_dataset(data)
    if "PixelData" not in dataset:
        raise UploadError(422, "the DICOM file holds no image")
    if int(getattr(dataset, "NumberOfFrames", 1) or 1) > 1:
        raise UploadError(422, "multi-frame DICOM is not supported; upload the series as a zip")
    rows, columns = int(dataset.Rows), int(dataset.Columns)
    if max(rows, columns) > MAX_SIDE or rows * columns > MAX_PIXELS:
        raise UploadError(413, f"images may be at most {MAX_SIDE} pixels on a side")
    return Dicom(dataset)


def _members(data: bytes) -> dict[str, bytes]:
    """Every file in a zip, read in memory, after checking names, count and sizes."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise UploadError(422, "the zip file could not be read") from error
    entries = [i for i in archive.infolist() if not i.is_dir()]
    if len(entries) > MAX_MEMBERS:
        raise UploadError(413, f"a zip may hold at most {MAX_MEMBERS} files")
    members, budget = {}, MAX_INFLATED_BYTES
    for entry in entries:
        name = entry.filename
        parts = name.replace("\\", "/").split("/")
        if name.startswith(("/", "\\")) or ".." in parts or ":" in parts[0]:
            raise UploadError(422, "the zip holds a file with an unsafe path")
        if entry.flag_bits & 0x1:
            raise UploadError(422, "encrypted zip files are not supported")
        if (entry.external_attr >> 16) & 0o170000 == 0o120000:
            raise UploadError(422, "the zip holds a symbolic link")
        if parts[0] == "__MACOSX" or parts[-1].startswith("."):
            continue
        try:
            with archive.open(entry) as handle:
                content = handle.read(budget + 1)
        except (zipfile.BadZipFile, NotImplementedError, zlib.error) as error:
            raise UploadError(422, "a file in the zip could not be read") from error
        budget -= len(content)
        if budget < 0:
            raise UploadError(413, f"the zip unpacks to more than {MAX_INFLATED_BYTES // MB} MB")
        members[name] = content
    return members


def _slice_position(dataset: Dataset) -> float:
    orientation = np.asarray(dataset.ImageOrientationPatient, dtype=float)
    normal = np.cross(orientation[:3], orientation[3:])
    return float(np.dot(normal, np.asarray(dataset.ImagePositionPatient, dtype=float)))


def _series(members: dict[str, bytes]) -> Volume:
    slices = []
    for content in members.values():
        if len(content) < 132 or content[128:132] != b"DICM":
            raise UploadError(415, "a zip must hold one DICOM series, or one .mhd and its .raw")
        dataset = _dicom_dataset(content)
        if "PixelData" in dataset:
            slices.append(dataset)
    if len(slices) < 2:
        raise UploadError(422, "a DICOM series needs at least two slices")
    series = {getattr(s, "SeriesInstanceUID", None) for s in slices}
    if len(series) > 1:
        raise UploadError(422, f"the zip holds {len(series)} series; zip one series at a time")
    if any("ImagePositionPatient" not in s or "ImageOrientationPatient" not in s for s in slices):
        raise UploadError(422, "every slice needs ImagePositionPatient and ImageOrientationPatient")
    _check_volume((int(slices[0].Rows), int(slices[0].Columns), len(slices)))
    slices.sort(key=_slice_position)
    for number, dataset in enumerate(slices):
        dataset.InstanceNumber = number
    try:
        image = read_with(PydicomReader(), slices, [[f"slice-{n}" for n in range(len(slices))]])
    except (NotImplementedError, RuntimeError, ValueError) as error:
        raise UploadError(
            422,
            "the DICOM series could not be read; slices must share one size and be "
            "uncompressed or use a transfer syntax pydicom decodes",
        ) from error
    return _finite(image, True, np.float32)


def _zip(data: bytes) -> Volume:
    members = _members(data)
    headers = [n for n in members if n.lower().endswith(".mhd")]
    if not headers:
        return _series(members)
    if len(headers) > 1:
        raise UploadError(422, "a zip may hold one MetaImage (.mhd) and its data file")
    header = headers[0]
    folder = posixpath.dirname(header)

    def sibling(name: str) -> bytes | None:
        return members.get(posixpath.join(folder, name) if folder else name)

    try:
        array, affine = read_metaimage(members[header], sibling, MAX_VOLUME_SIDE, MAX_VOXELS)
    except MetaImageError as error:
        raise UploadError(422, f"the MetaImage could not be read: {error}") from error
    voxels = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    return _finite(MetaTensor(voxels[None], affine=torch.from_numpy(affine)), True, array.dtype)


def read_upload(data: bytes) -> Upload:
    """The upload, read in memory, or :class:`UploadError` saying why it cannot be."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError(413, f"files may be at most {MAX_UPLOAD_BYTES // MB} MB")
    if data.startswith(GZIP):
        data = _inflate(data, MAX_INFLATED_BYTES)
        if data.startswith(NPY):
            return _npy(data)
        return _nifti(data)
    if data.startswith(NPY):
        return _npy(data)
    if data.startswith((PNG, JPEG, *TIFF)):
        return _raster(data)
    if data[128:132] == b"DICM":
        return _dicom(data)
    if data.startswith(ZIP):
        return _zip(data)
    if len(data) >= 4 and {int.from_bytes(data[:4], o) for o in ("little", "big")} & {348, 540}:
        return _nifti(data)
    raise UploadError(415, f"upload one of: {FORMATS}")
