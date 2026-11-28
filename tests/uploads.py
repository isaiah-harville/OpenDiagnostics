"""Uploads in every format the inference service reads, made in memory."""

from __future__ import annotations

import gzip
import io
import zipfile

import nibabel as nib
import numpy as np
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


def raster(fmt: str = "PNG", size: tuple[int, int] = (40, 48), mode: str = "L") -> bytes:
    rng = np.random.default_rng(0)
    shape = (size[1], size[0], 3) if mode == "RGB" else (size[1], size[0])
    buffer = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8)).save(buffer, fmt)
    return buffer.getvalue()


def dicom(pixels: np.ndarray, series: str | None = None, z: float = 0.0, **tags) -> bytes:
    """A CT slice; ``z`` is its position along the patient's axis."""
    sop = generate_uid()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = sop
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, sop
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = series or generate_uid()
    ds.PatientName = "Test^Hidden"
    ds.Modality = "CT"
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.PixelSpacing = [0.8, 0.7]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [-10.0, -20.0, z]
    ds.InstanceNumber = 1
    for name, value in tags.items():
        setattr(ds, name, value)
    ds.PixelData = pixels.astype(np.int16).tobytes()
    buffer = io.BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def zipped(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def series(depth: int = 6, side: int = 24, spacing: float = 2.5) -> bytes:
    """A DICOM series of ``depth`` slices, zipped in a shuffled order."""
    uid = generate_uid()
    rng = np.random.default_rng(0)
    slices = {
        f"scan/{n:03d}.dcm": dicom(
            rng.integers(0, 2000, (side, side)), uid, z=n * spacing, InstanceNumber=depth - n
        )
        for n in rng.permutation(depth)
    }
    return zipped(slices)


def nifti(volume: np.ndarray, compressed: bool = False, affine: np.ndarray | None = None) -> bytes:
    data = nib.Nifti1Image(
        volume, np.diag([1.5, 1.5, 2.0, 1.0]) if affine is None else affine
    ).to_bytes()
    return gzip.compress(data) if compressed else data


def npy(volume: np.ndarray, compressed: bool = False) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, volume)
    return gzip.compress(buffer.getvalue()) if compressed else buffer.getvalue()


def metaimage(volume: np.ndarray, local: bool = False, **fields: str) -> bytes:
    """A zipped ``.mhd``/``.raw`` pair; ``volume`` is ``(X, Y, Z)``."""
    header = {
        "ObjectType": "Image",
        "NDims": "3",
        "BinaryData": "True",
        "BinaryDataByteOrderMSB": "False",
        "CompressedData": "False",
        "TransformMatrix": "1 0 0 0 1 0 0 0 1",
        "Offset": "-100 -50 10",
        "ElementSpacing": "0.75 0.75 2.5",
        "DimSize": " ".join(str(s) for s in volume.shape),
        "ElementType": "MET_SHORT",
    } | fields
    raw = volume.astype("<i2").transpose(2, 1, 0).tobytes()
    header["ElementDataFile"] = "LOCAL" if local else "scan.raw"
    text = "".join(f"{k} = {v}\n" for k, v in header.items()).encode()
    if local:
        return zipped({"case/scan.mhd": text + raw})
    return zipped({"case/scan.mhd": text, "case/scan.raw": raw})
