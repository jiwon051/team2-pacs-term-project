"""S-07 케이스 등록(db.register_case) 단위·통합 테스트."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage

import pacs.db as db
from pacs.config import AI_DONE, CASE_PENDING_ANSWER, ROLE_INSTRUCTOR, ROLE_STUDENT
from pacs.dicom_io import DicomValidationError
from pacs.status import PermissionDenied
from tests.test_db import FakeDB, fake_transactional


def _make_dcm_bytes(pixel_value: int = 100, patient_id: str = "patient-001") -> bytes:
    """테스트용 유효 DICOM 바이트를 생성한다."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.6.7.8.9"
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("sample.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.PatientID = patient_id
    ds.PatientAge = "052Y"
    ds.PatientSex = "M"
    ds.ViewPosition = "PA"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.Rows = 64
    ds.Columns = 64
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0

    arr = np.full((64, 64), pixel_value, dtype=np.uint8)
    ds.PixelData = arr.tobytes()

    buf = BytesIO()
    ds.save_as(buf, write_like_original=False)
    return buf.getvalue()


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    """가짜 Firestore와 임시 PACS_DATA_DIR 를 연결한다."""
    fake_db = FakeDB()
    monkeypatch.setattr(db, "_db", fake_db)
    monkeypatch.setattr(db, "_transactional", fake_transactional)
    return fake_db, tmp_path


@pytest.fixture
def instructor():
    return {"uid": "uid_inst1", "role": ROLE_INSTRUCTOR, "name": "지도자1"}


@pytest.fixture
def student():
    return {"uid": "uid_stuA", "role": ROLE_STUDENT, "name": "실습생A"}


def test_register_case_success(fake_env, instructor, monkeypatch):
    fake_db, tmp_path = fake_env
    raw = _make_dcm_bytes(pixel_value=120, patient_id="rsna-123")

    monkeypatch.setattr(
        db,
        "run_inference",
        lambda img, cid: {
            "model": "yolov8",
            "version": "1.0",
            "source": "hf",
            "input_size": 640,
            "threshold": 0.1,
            "boxes": [{"x": 10, "y": 10, "w": 20, "h": 20, "conf": 0.45}],
            "zones": ["RU"],
            "ai_label": "pneumonia",
            "status": AI_DONE,
            "error": None,
            "inference_ms": 150,
        },
    )

    res = db.register_case(instructor, raw, filename="case_a.dcm", base_dir=tmp_path)

    assert res["case_id"] == "CXR-001"
    assert res["status"] == CASE_PENDING_ANSWER
    assert (tmp_path / "originals" / "CXR-001.dcm").exists()
    assert (tmp_path / "views" / "CXR-001.png").exists()

    counter_doc = fake_db.collection("meta").document("counters").get().to_dict()
    assert counter_doc["case_seq"] == 1

    case_doc = fake_db.collection("cases").document("CXR-001").get().to_dict()
    assert case_doc["status"] == CASE_PENDING_ANSWER
    assert case_doc["source_id"] == "rsna-123"
    assert case_doc["age"] == 52

    ai_doc = fake_db.collection("ai_results").document("CXR-001").get().to_dict()
    assert ai_doc["status"] == AI_DONE
    assert ai_doc["ai_label"] == "pneumonia"


def test_register_case_duplicate_blocked_before_sequence(fake_env, instructor, monkeypatch):
    fake_db, tmp_path = fake_env
    raw = _make_dcm_bytes(pixel_value=80)

    monkeypatch.setattr(
        db,
        "run_inference",
        lambda img, cid: {"status": "failed", "boxes": [], "zones": [], "error": "skip"},
    )

    first = db.register_case(instructor, raw, filename="dup.dcm", base_dir=tmp_path)
    assert first["case_id"] == "CXR-001"

    with pytest.raises(DicomValidationError) as exc_info:
        db.register_case(instructor, raw, filename="dup_again.dcm", base_dir=tmp_path)

    assert exc_info.value.message == "이미 등록된 영상입니다: CXR-001"
    counter_doc = fake_db.collection("meta").document("counters").get().to_dict()
    assert counter_doc["case_seq"] == 1


def test_register_case_rolls_back_files_on_db_failure(fake_env, instructor, monkeypatch):
    fake_db, tmp_path = fake_env
    raw = _make_dcm_bytes(pixel_value=200)

    original_run_tx = db.run_transaction
    call_count = {"n": 0}

    def failing_second_tx(fn, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("simulated firestore error")
        return original_run_tx(fn, *args, **kwargs)

    monkeypatch.setattr(db, "run_transaction", failing_second_tx)

    with pytest.raises(RuntimeError, match="simulated firestore error"):
        db.register_case(instructor, raw, filename="fail_db.dcm", base_dir=tmp_path)

    # 파일은 삭제(롤백)되고, 발급된 번호(case_seq=1)는 되돌리지 않는다 (05 16.3장)
    assert not (tmp_path / "originals" / "CXR-001.dcm").exists()
    assert not (tmp_path / "views" / "CXR-001.png").exists()
    counter_doc = fake_db.collection("meta").document("counters").get().to_dict()
    assert counter_doc["case_seq"] == 1


def test_register_case_succeeds_even_when_ai_fails(fake_env, instructor, monkeypatch):
    fake_db, tmp_path = fake_env
    raw = _make_dcm_bytes(pixel_value=50)

    monkeypatch.setattr(
        db,
        "run_inference",
        lambda img, cid: {
            "model": "yolov8",
            "version": "1.0",
            "source": "hf",
            "input_size": 640,
            "threshold": 0.1,
            "boxes": [],
            "zones": [],
            "ai_label": None,
            "status": "failed",
            "error": "AI 모델 파일을 불러오지 못했습니다.",
            "inference_ms": None,
        },
    )

    res = db.register_case(instructor, raw, filename="ai_fail.dcm", base_dir=tmp_path)
    assert res["case_id"] == "CXR-001"
    assert res["status"] == CASE_PENDING_ANSWER
    assert res["ai_result"]["status"] == "failed"


def test_register_case_forbidden_for_student(fake_env, student, tmp_path):
    raw = _make_dcm_bytes()
    with pytest.raises(PermissionDenied):
        db.register_case(student, raw, filename="forbidden.dcm", base_dir=tmp_path)