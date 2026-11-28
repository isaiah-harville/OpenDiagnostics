import gzip
import io
import zipfile

import nibabel as nib
import numpy as np
import pytest
import uploads
from monai.transforms import LoadImage

from opendiagnostics.serve.metaimage import affine_of
from opendiagnostics.serve.uploads import (
    MAX_INFLATED_BYTES,
    MAX_UPLOAD_BYTES,
    Dicom,
    Raster,
    UploadError,
    Volume,
    dicom_image,
    read_upload,
)

VOLUME = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "TIFF"])
def test_rasters_are_read_from_memory(fmt):
    upload = read_upload(uploads.raster(fmt))
    assert isinstance(upload, Raster)
    assert upload.image.size == (40, 48)


def test_a_dicom_file_is_read_as_the_training_pipeline_reads_one_from_disk(tmp_path):
    pixels = np.random.default_rng(0).integers(0, 3000, (20, 30))
    data = uploads.dicom(pixels)
    upload = read_upload(data)
    assert isinstance(upload, Dicom)
    (tmp_path / "a.dcm").write_bytes(data)
    from_disk = LoadImage(image_only=True, ensure_channel_first=True)(str(tmp_path / "a.dcm"))
    in_memory = dicom_image(upload.dataset)
    assert np.array_equal(np.asarray(in_memory), np.asarray(from_disk))
    assert np.allclose(in_memory.affine, from_disk.affine)


def test_a_zipped_dicom_series_is_stacked_in_patient_order_with_its_geometry():
    upload = read_upload(uploads.series(depth=6, side=24, spacing=2.5))
    assert isinstance(upload, Volume)
    assert upload.geometry
    assert tuple(upload.image.shape) == (1, 24, 24, 6)
    assert np.allclose(np.abs(np.diag(np.asarray(upload.image.affine))[:3]), [0.7, 0.8, 2.5])
    z = np.asarray(upload.image.affine) @ np.array([0, 0, 5, 1])
    assert z[2] == pytest.approx(12.5)


@pytest.mark.parametrize("compressed", [False, True])
def test_nifti_is_read_through_monais_nibabel_reader(compressed):
    upload = read_upload(uploads.nifti(VOLUME, compressed))
    assert isinstance(upload, Volume)
    assert np.array_equal(upload.image[0].numpy(), VOLUME)
    assert np.allclose(np.asarray(upload.image.affine), np.diag([1.5, 1.5, 2.0, 1.0]))
    assert np.array_equal(upload.depth_first(), VOLUME.T)


def test_a_npy_volume_keeps_its_axes_and_type_but_has_no_geometry():
    upload = read_upload(uploads.npy(VOLUME.astype(np.uint8), compressed=True))
    assert isinstance(upload, Volume)
    assert not upload.geometry
    assert upload.stored == np.uint8
    assert np.array_equal(upload.depth_first(), VOLUME)


@pytest.mark.parametrize("local", [False, True])
def test_metaimage_reads_voxels_in_xyz_order_with_an_ras_affine(local):
    upload = read_upload(uploads.metaimage(VOLUME, local=local))
    assert isinstance(upload, Volume)
    assert np.array_equal(upload.image[0].numpy(), VOLUME)
    affine = np.asarray(upload.image.affine)
    assert np.allclose(affine[:3, :3], np.diag([-0.75, -0.75, 2.5]))
    assert np.allclose(affine[:3, 3], [100, 50, 10])


def test_metaimage_matches_the_same_volume_saved_as_nifti_by_itk_convention():
    fields = {"TransformMatrix": "0 1 0 -1 0 0 0 0 1", "ElementSpacing": "1 2 3", "Offset": "5 6 7"}
    affine = affine_of(fields)
    lps_of_first_axis = np.array([0, 1, 0]) * 1
    assert np.allclose(affine[:3, 0], lps_of_first_axis * [-1, -1, 1])
    assert np.allclose(affine[:3, 1], np.array([-1, 0, 0]) * 2 * [-1, -1, 1])
    assert np.allclose(affine[:3, 3], [-5, -6, 7])


@pytest.mark.parametrize(
    ("data", "status", "message"),
    [
        (b"GIF89a" + b"0" * 200, 415, "upload one of"),
        (b"not a scan at all, just text" * 10, 415, "upload one of"),
        (uploads.raster("PNG", size=(8193, 4)), 413, "8192 pixels"),
        (b"0" * (MAX_UPLOAD_BYTES + 1), 413, "200 MB"),
        (gzip.compress(b"\0" * (MAX_INFLATED_BYTES + 1)), 413, "unpacks to more than"),
        (uploads.npy(np.zeros((4, 4))), 422, "expected a 3D volume"),
        (uploads.npy(np.full((2, 2, 2), np.nan)), 422, "NaN"),
        (uploads.npy(np.zeros((1025, 2, 2))), 413, "1024 voxels"),
        (uploads.zipped({"../evil.dcm": b"x"}), 422, "unsafe path"),
        (uploads.zipped({"/etc/passwd": b"x"}), 422, "unsafe path"),
        (uploads.zipped({"notes.txt": b"hello"}), 415, "one DICOM series"),
        (uploads.zipped({"a.mhd": b"NDims = 2\n"}), 422, "NDims = 3"),
        (uploads.metaimage(VOLUME, ElementType="MET_FANCY"), 422, "ElementType"),
        (uploads.metaimage(VOLUME, DimSize="9 9 9"), 422, "DimSize needs"),
        (uploads.metaimage(VOLUME, DimSize="2000 2 2"), 422, "1024 voxels"),
    ],
    ids=[
        "gif",
        "text",
        "too-wide",
        "too-big",
        "gzip-bomb",
        "2d-npy",
        "nan",
        "too-deep",
        "zip-traversal",
        "zip-absolute",
        "zip-not-dicom",
        "mhd-2d",
        "mhd-type",
        "mhd-short",
        "mhd-huge",
    ],
)
def test_hostile_or_unreadable_uploads_are_refused_with_a_reason(data, status, message):
    with pytest.raises(UploadError, match=message) as refused:
        read_upload(data)
    assert refused.value.status == status


def test_a_zip_bomb_stops_once_the_byte_budget_is_spent():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for n in range(3):
            archive.writestr(f"{n}.dcm", b"\0" * (MAX_INFLATED_BYTES // 2))
    with pytest.raises(UploadError, match="unpacks to more than") as refused:
        read_upload(buffer.getvalue())
    assert refused.value.status == 413


def test_two_series_in_one_zip_are_refused():
    first, second = (uploads.dicom(np.zeros((4, 4)), z=z) for z in (0.0, 1.0))
    with pytest.raises(UploadError, match="2 series"):
        read_upload(uploads.zipped({"a.dcm": first, "b.dcm": second}))


def test_dicom_header_values_never_appear_in_an_error():
    broken = uploads.dicom(np.zeros((4, 4)), Rows=9000)
    with pytest.raises(UploadError) as refused:
        read_upload(broken)
    assert "Hidden" not in str(refused.value)


def test_a_nifti_with_a_channel_axis_keeps_its_channels():
    volume = np.zeros((4, 5, 6, 2), np.float32)
    image = nib.Nifti1Image(volume, np.eye(4))
    image.header.set_intent("vector")
    upload = read_upload(image.to_bytes())
    assert isinstance(upload, Volume)
    assert upload.image.shape[0] == 2
