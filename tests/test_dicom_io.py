"""DICOM 파일 검사 4종, 중복 해시, 촬영 정보 추출(개인정보 제외) 및 저장 롤백 테스트."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage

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
from pacs.storage import delete_case_files, save_case_files


def _make_dicom_bytes(
    pixel_array: np.ndarray | None = None,
    photometric: str = "MONOCHROME2",
    view_position: str = "PA",
    patient_age: str = "045Y",
    patient_sex: str = "M",
    patient_name: str = "홍길동",
    patient_id: str = "SECRET-12345",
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

    if pixel_array is not None:
        arr = np.asarray(pixel_array, dtype=np.uint16)
        ds.Rows, ds.Columns = arr.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = photometric
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelData = arr.tobytes()

    buf = BytesIO()
    pydicom.dcmwrite(buf, ds, write_like_original=False)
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


def test_reject_dicom_without_pixel_data():
    """검사 4: PixelData가 없는 DICOM은 거절한다."""
    no_pixel_bytes = _make_dicom_bytes(pixel_array=None)
    with pytest.raises(DicomValidationError) as exc_info:
        read_dicom(no_pixel_bytes, filename="no_pixel.dcm")
    assert exc_info.value.message == MSG_NO_PIXEL_DATA


def test_valid_dicom_metadata_and_pii_exclusion():
    """정상 DICOM은 촬영 정보를 추출하고 이름·환자ID 등 개인정보 태그는 제외한다."""
    pixels = np.array([[0, 500], [1000, 2000]], dtype=np.uint16)
    raw = _make_dicom_bytes(
        pixel_array=pixels,
        photometric="MONOCHROME2",
        view_position="ap",
        patient_age="062Y",
        patient_sex="f",
        patient_name="김환자",
        patient_id="P-99999",
    )

    result = read_dicom(raw, filename="CHEST.DCM")
    meta = result["metadata"]

    assert meta == {
        "view_position": "AP",
        "patient_age": "62세",
        "patient_sex": "F",
        "width": 2,
        "height": 2,
    }
    assert "patient_name" not in meta
    assert "patient_id" not in meta
    assert result["image_uint8"].shape == (2, 2)
    assert result["image_rgb"].shape == (2, 2, 3)

    # PNG 바이트가 실제 이미지로 열리는지 확인
    img = Image.open(BytesIO(result["view_png_bytes"]))
    assert img.size == (2, 2)


def test_monochrome1_inversion():
    """MONOCHROME1 영상은 반전되어 큰 픽셀 값이 어둡게(낮은 uint8) 변환된다."""
    pixels = np.array([[0, 1000]], dtype=np.uint16)
    raw_m1 = _make_dicom_bytes(pixel_array=pixels, photometric="MONOCHROME1")
    res = read_dicom(raw_m1, filename="m1.dcm")

    assert res["image_uint8"][0, 0] == 255
    assert res["image_uint8"][0, 1] == 0


def test_duplicate_sha256_hash():
    """동일한 파일 바이트는 같은 SHA-256 해시를 반환한다."""
    pixels = np.ones((4, 4), dtype=np.uint16) * 100
    raw1 = _make_dicom_bytes(pixel_array=pixels)
    raw2 = bytes(raw1)

    assert compute_sha256(raw1) == compute_sha256(raw2)


def test_storage_save_no_overwrite_and_rollback(tmp_path: Path):
    """저장 시 원본·보기용 파일이 생성되고, 덮어쓰기 방지 및 실패 시 롤백이 동작한다."""
    pixels = np.ones((8, 8), dtype=np.uint16) * 300
    raw = _make_dicom_bytes(pixel_array=pixels)
    parsed = read_dicom(raw, filename="ok.dcm")

    saved = save_case_files("CXR-001", parsed["raw_bytes"], parsed["view_png_bytes"], base_dir=tmp_path)
    assert saved == {
        "original_path": "originals/CXR-001.dcm",
        "view_path": "views/CXR-001.png",
    }
    assert (tmp_path / "originals" / "CXR-001.dcm").exists()
    assert (tmp_path / "views" / "CXR-001.png").exists()

    # 덮어쓰기 방지 확인
    with pytest.raises(FileExistsError):
        save_case_files("CXR-001", parsed["raw_bytes"], parsed["view_png_bytes"], base_dir=tmp_path)

    # DB 저장 실패 등을 가정한 삭제 롤백 확인
    delete_case_files("CXR-001", base_dir=tmp_path)
    assert not (tmp_path / "originals" / "CXR-001.dcm").exists()
    assert not (tmp_path / "views" / "CXR-001.png").exists()

    # 두 번째 파일 쓰기 중 오류 발생 시 첫 번째 파일 자동 롤백 확인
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