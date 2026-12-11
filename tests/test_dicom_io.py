"""DICOM 파일 검사 4종, 밝기 정규화(8비트·16비트), 촬영 정보 추출(개인정보 제외) 및 저장 롤백 테스트."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, JPEGBaseline8Bit, SecondaryCaptureImageStorage

from pacs.config import MAX_UPLOAD_MB
from pacs.dicom_io import (
    DicomValidationError,
    MSG_FILE_TOO_LARGE,
    MSG_INVALID_EXT,
    MSG_NO_PIXEL_DATA,
    MSG_UNREADABLE_DICOM,
    compute_sha256,
    read_dicom,
)
from pacs.storage import (
    delete_case_files,
    delete_result_file,
    load_gray_image,
    save_case_files,
    save_result_bytes,
)


def _make_dicom_bytes(
    pixel_array: np.ndarray | None = None,
    photometric: str = "MONOCHROME2",
    view_position: str | None = "PA",
    patient_age: str | None = "058Y",
    patient_sex: str | None = "M",
    patient_name: str | None = "홍길동",
    patient_id: str | None = "RSNA-001",
    window_center: float | None = None,
    window_width: float | None = None,
) -> bytes:
    """테스트용 인메모리 DICOM 바이트를 생성한다."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("sample.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID

    if view_position is not None:
        ds.ViewPosition = view_position
    if patient_age is not None:
        ds.PatientAge = patient_age
    if patient_sex is not None:
        ds.PatientSex = patient_sex
    if patient_name is not None:
        ds.PatientName = patient_name
    if patient_id is not None:
        ds.PatientID = patient_id
    if window_center is not None:
        ds.WindowCenter = window_center
    if window_width is not None:
        ds.WindowWidth = window_width

    if pixel_array is not None:
        arr = np.asarray(pixel_array)
        ds.Rows, ds.Columns = arr.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = photometric
        if arr.dtype == np.uint8:
            ds.BitsAllocated = 8
            ds.BitsStored = 8
            ds.HighBit = 7
        else:
            arr = arr.astype(np.uint16)
            ds.BitsAllocated = 16
            ds.BitsStored = 16
            ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelData = arr.tobytes()

    buf = BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def test_reject_non_dcm_extension():
    """검사 1: .dcm 확장자가 아니면 거절한다."""
    with pytest.raises(DicomValidationError) as exc_info:
        read_dicom(b"fake data", filename="chest.png")
    assert exc_info.value.message == MSG_INVALID_EXT


def test_reject_oversized_file():
    """검사 2: 20MB를 초과하면 거절한다."""
    oversized = b"\x00" * (MAX_UPLOAD_MB * 1024 * 1024 + 1)
    with pytest.raises(DicomValidationError) as exc_info:
        read_dicom(oversized, filename="huge.dcm")
    assert exc_info.value.message == MSG_FILE_TOO_LARGE


def test_reject_unreadable_dicom():
    """검사 3: 손상되었거나 DICOM이 아닌 바이트는 거절한다."""
    with pytest.raises(DicomValidationError) as exc_info:
        read_dicom(b"not-a-valid-dicom-stream", filename="broken.dcm")
    assert exc_info.value.message == MSG_UNREADABLE_DICOM


def test_reject_corrupted_or_unsupported_compression_pixel_data():
    """검사 3: PixelData는 있으나 픽셀 디코딩(압축 해제 등)에 실패하면 열기 실패 메시지를 반환한다."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = JPEGBaseline8Bit

    ds = FileDataset("compressed.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Rows = 16
    ds.Columns = 16
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = pydicom.encaps.encapsulate([b"corrupted-jpeg-stream"])

    buf = BytesIO()
    ds.save_as(buf, enforce_file_format=True)

    with pytest.raises(DicomValidationError) as exc_info:
        read_dicom(buf.getvalue(), filename="compressed.dcm")
    assert exc_info.value.message == MSG_UNREADABLE_DICOM


def test_reject_dicom_without_pixel_data():
    """검사 4: PixelData가 없으면 거절한다."""
    no_pixel_bytes = _make_dicom_bytes(pixel_array=None)
    with pytest.raises(DicomValidationError) as exc_info:
        read_dicom(no_pixel_bytes, filename="no_pixel.dcm")
    assert exc_info.value.message == MSG_NO_PIXEL_DATA


def test_8bit_pixel_values_preserved_without_stretching():
    """8비트이고 값이 0~255 안이면 최소~최대로 늘리지 않고 원래 값을 그대로 유지한다."""
    pixels = np.array([[20, 80], [140, 200]], dtype=np.uint8)
    raw = _make_dicom_bytes(pixel_array=pixels, window_center=50, window_width=30)

    res = read_dicom(raw, filename="eight_bit.dcm")
    np.testing.assert_array_equal(res["image_uint8"], pixels)


def test_16bit_pixel_values_scaled_to_0_255_ignoring_window():
    """12·16비트 영상은 창(window) 값을 쓰지 않고 최솟값~최댓값으로 0~255 정규화한다."""
    pixels = np.array([[100, 300], [500, 900]], dtype=np.uint16)
    raw = _make_dicom_bytes(pixel_array=pixels, window_center=200, window_width=100)

    res = read_dicom(raw, filename="sixteen_bit.dcm")
    expected = np.array([[0, 64], [128, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(res["image_uint8"], expected)


def test_monochrome1_inversion():
    """MONOCHROME1 영상은 255 - 값으로 반전된다."""
    pixels = np.array([[10, 200]], dtype=np.uint8)
    raw_m1 = _make_dicom_bytes(pixel_array=pixels, photometric="MONOCHROME1")
    res = read_dicom(raw_m1, filename="m1.dcm")

    assert res["image_uint8"][0, 0] == 245
    assert res["image_uint8"][0, 1] == 55


def test_valid_dicom_metadata_and_pii_exclusion():
    """촬영 정보(source_id, view_position, age 정수, sex, width, height)를 추출하고 이름은 제외한다."""
    pixels = np.array([[0, 100], [200, 255]], dtype=np.uint8)
    raw = _make_dicom_bytes(
        pixel_array=pixels,
        photometric="MONOCHROME2",
        view_position="AP",
        patient_age="058Y",
        patient_sex="F",
        patient_name="김환자",
        patient_id="00042482-1111-2222",
    )

    result = read_dicom(raw, filename="CHEST.DCM")
    meta = result["metadata"]

    assert meta == {
        "source_id": "00042482-1111-2222",
        "view_position": "AP",
        "age": 58,
        "sex": "F",
        "width": 2,
        "height": 2,
    }
    assert "patient_name" not in meta
    assert result["image_uint8"].shape == (2, 2)
    assert result["image_rgb"].shape == (2, 2, 3)

    img = Image.open(BytesIO(result["view_png_bytes"]))
    assert img.size == (2, 2)

    # 숫자만 있는 나이와 나이 없는 경우 확인
    raw_plain_age = _make_dicom_bytes(pixel_array=pixels, patient_age="15", patient_sex="M")
    assert read_dicom(raw_plain_age, filename="a.dcm")["metadata"]["age"] == 15

    raw_no_age = _make_dicom_bytes(pixel_array=pixels, patient_age=None)
    assert read_dicom(raw_no_age, filename="b.dcm")["metadata"]["age"] is None


def test_duplicate_sha256_hash():
    """동일한 파일 바이트는 같은 SHA-256 해시를 반환한다."""
    pixels = np.ones((4, 4), dtype=np.uint8) * 100
    raw1 = _make_dicom_bytes(pixel_array=pixels)
    raw2 = bytes(raw1)

    assert compute_sha256(raw1) == compute_sha256(raw2)


def test_storage_save_no_overwrite_and_rollback(tmp_path: Path):
    """저장 시 원본·보기용 파일이 생성되고, 덮어쓰기 방지 및 실패 시 롤백이 동작한다."""
    pixels = np.ones((8, 8), dtype=np.uint8) * 120
    raw = _make_dicom_bytes(pixel_array=pixels)
    parsed = read_dicom(raw, filename="ok.dcm")

    saved = save_case_files("CXR-001", parsed["raw_bytes"], parsed["view_png_bytes"], base_dir=tmp_path)
    assert saved == {
        "original_path": "originals/CXR-001.dcm",
        "view_path": "views/CXR-001.png",
    }
    assert (tmp_path / "originals" / "CXR-001.dcm").exists()
    assert (tmp_path / "views" / "CXR-001.png").exists()

    with pytest.raises(FileExistsError):
        save_case_files("CXR-001", parsed["raw_bytes"], parsed["view_png_bytes"], base_dir=tmp_path)

    delete_case_files("CXR-001", base_dir=tmp_path)
    assert not (tmp_path / "originals" / "CXR-001.dcm").exists()
    assert not (tmp_path / "views" / "CXR-001.png").exists()

    orig_write_bytes = Path.write_bytes
    call_count = 0

    def fail_on_second_write(self: Path, data: bytes):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("disk full")
        return orig_write_bytes(self, data)

    with patch.object(Path, "write_bytes", fail_on_second_write):
        with pytest.raises(OSError):
            save_case_files("CXR-002", parsed["raw_bytes"], parsed["view_png_bytes"], base_dir=tmp_path)

    assert not (tmp_path / "originals" / "CXR-002.dcm").exists()
    assert not (tmp_path / "views" / "CXR-002.png").exists()


def test_delete_result_file_and_missing_ok(tmp_path: Path):
    """results/ 내 파일을 삭제하고, 없는 파일은 통과하며, results/ 밖 경로는 거절한다."""
    delete_result_file("results/not_exist.png", base_dir=tmp_path)

    rel_path = save_result_bytes("CXR-001_log1.png", b"dummy", base_dir=tmp_path)
    assert (tmp_path / rel_path).exists()

    delete_result_file(rel_path, base_dir=tmp_path)
    assert not (tmp_path / rel_path).exists()

    with pytest.raises(ValueError):
        delete_result_file("views/a.png", base_dir=tmp_path)
    with pytest.raises(ValueError):
        delete_result_file("results/../views/a.png", base_dir=tmp_path)


def test_load_gray_image_converts_color_to_2d_uint8(tmp_path: Path):
    """보기용·결과 PNG(컬러 PNG 포함)를 2차원 uint8 흑백 배열(높이×너비)로 읽는다."""
    views_dir = tmp_path / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    color_img = Image.fromarray(np.zeros((32, 48, 3), dtype=np.uint8), mode="RGB")
    color_img.save(views_dir / "color.png")

    arr = load_gray_image("views/color.png", base_dir=tmp_path)
    assert arr.ndim == 2
    assert arr.shape == (32, 48)
    assert arr.dtype == np.uint8
