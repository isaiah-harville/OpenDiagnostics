"""A reader for MetaImage (``.mhd`` with its ``.raw``) from bytes.

SimpleITK and ITK read only from paths, and the inference service never writes an upload
to disk, so the header is parsed here. A MetaImage header is ``key = value`` lines. Only the
keys a 3D scalar volume needs are read; anything that would change how the voxels are laid
out and is not handled (a ``LIST`` of data files, several channels, an automatic header
size) is refused rather than guessed.

The geometry follows ITK: ``TransformMatrix`` holds the direction of each axis as
consecutive triples, in LPS, and ``Offset`` is the first voxel's centre. The affine returned
maps voxel indices to RAS millimetres, the frame MONAI's readers use, which is what
SimpleITK writes into the NIfTI files the dataset scripts make.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable

import numpy as np

ELEMENT_TYPES = {
    "MET_UCHAR": "u1",
    "MET_CHAR": "i1",
    "MET_USHORT": "u2",
    "MET_SHORT": "i2",
    "MET_UINT": "u4",
    "MET_INT": "i4",
    "MET_FLOAT": "f4",
    "MET_DOUBLE": "f8",
}
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


class MetaImageError(ValueError):
    """The MetaImage cannot be read; the message says why."""


def parse_header(text: str) -> dict[str, str]:
    fields = {}
    for line in text.splitlines():
        key, equals, value = line.partition("=")
        if equals:
            fields[key.strip()] = value.strip()
        if key.strip() == "ElementDataFile":
            break
    return fields


def _numbers(fields: dict[str, str], key: str, count: int, default: list[float]) -> list[float]:
    raw = fields.get(key)
    if raw is None:
        return default
    try:
        values = [float(v) for v in raw.split()]
    except ValueError:
        raise MetaImageError(f"{key} must be numbers") from None
    if len(values) != count or not np.all(np.isfinite(values)):
        raise MetaImageError(f"{key} needs {count} finite numbers")
    return values


def _true(fields: dict[str, str], *keys: str) -> bool:
    return any(fields.get(k, "False").lower() == "true" for k in keys)


def affine_of(fields: dict[str, str]) -> np.ndarray:
    """The voxel-to-RAS affine of a 3D MetaImage header."""
    spacing = _numbers(fields, "ElementSpacing", 3, [1.0, 1.0, 1.0])
    offset = _numbers(fields, "Offset", 3, [0.0, 0.0, 0.0])
    if "Offset" not in fields:
        offset = _numbers(fields, "Position", 3, offset)
    matrix = _numbers(fields, "TransformMatrix", 9, [1, 0, 0, 0, 1, 0, 0, 0, 1])
    if "TransformMatrix" not in fields:
        matrix = _numbers(fields, "Rotation", 9, matrix)
    if any(s <= 0 for s in spacing):
        raise MetaImageError("ElementSpacing must be positive")
    lps = np.eye(4)
    lps[:3, :3] = np.asarray(matrix).reshape(3, 3).T * np.asarray(spacing)
    lps[:3, 3] = offset
    return LPS_TO_RAS @ lps


def read_metaimage(
    header: bytes,
    sibling: Callable[[str], bytes | None],
    max_side: int,
    max_voxels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The voxels as ``(X, Y, Z)`` and the voxel-to-RAS affine. ``sibling`` returns the
    bytes of a file next to the header, or ``None``."""
    try:
        text = header.decode("ascii")
    except UnicodeDecodeError:
        local = header.find(b"ElementDataFile")
        if local < 0:
            raise MetaImageError("the header is not text") from None
        text = header[: header.index(b"\n", local) + 1].decode("ascii", "replace")
    fields = parse_header(text)
    if fields.get("ObjectType", "Image") != "Image":
        raise MetaImageError("ObjectType must be Image")
    if fields.get("NDims") != "3":
        raise MetaImageError("only 3D images (NDims = 3) are supported")
    if int(fields.get("ElementNumberOfChannels", "1")) != 1:
        raise MetaImageError("only single-channel images are supported")
    dtype = ELEMENT_TYPES.get(fields.get("ElementType", ""))
    if dtype is None:
        raise MetaImageError(f"ElementType must be one of {', '.join(ELEMENT_TYPES)}")
    try:
        shape = [int(v) for v in fields.get("DimSize", "").split()]
    except ValueError:
        raise MetaImageError("DimSize must be three whole numbers") from None
    if len(shape) != 3 or min(shape) < 1:
        raise MetaImageError("DimSize must be three positive whole numbers")
    if max(shape) > max_side or int(np.prod(shape, dtype=np.int64)) > max_voxels:
        raise MetaImageError(
            f"the volume is over {max_side} voxels a side or {max_voxels:,} voxels"
        )
    order = ">" if _true(fields, "ElementByteOrderMSB", "BinaryDataByteOrderMSB") else "<"
    element = np.dtype(order + dtype)
    expected = int(np.prod(shape)) * element.itemsize
    name = fields.get("ElementDataFile")
    if name is None:
        raise MetaImageError("the header has no ElementDataFile")
    if name == "LOCAL":
        data = header[header.index(b"ElementDataFile") :].split(b"\n", 1)[1]
    elif name == "LIST" or "%" in name or "/" in name or "\\" in name or name.startswith("."):
        raise MetaImageError("ElementDataFile must name one file next to the header")
    else:
        found = sibling(name)
        if found is None:
            raise MetaImageError(f"the zip has no {name} next to the header")
        data = found
    skip = int(fields.get("HeaderSize", "0"))
    if skip < 0:
        raise MetaImageError("HeaderSize = -1 is not supported")
    data = data[skip:]
    if _true(fields, "CompressedData"):
        inflater = zlib.decompressobj()
        try:
            data = inflater.decompress(data, expected + 1)
        except zlib.error:
            raise MetaImageError("the compressed voxel data is corrupt") from None
    if len(data) < expected:
        raise MetaImageError(f"the data file holds {len(data)} bytes; DimSize needs {expected}")
    voxels = np.frombuffer(data[:expected], dtype=element).reshape(shape[::-1])
    return voxels.transpose(2, 1, 0).astype(element.newbyteorder("="), copy=True), affine_of(fields)
