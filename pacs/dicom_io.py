"""DICOM 파일 검사, 픽셀 변환, 해시 계산 및 촬영 정보 추출 모듈 (R-03, R-04)."""

from __future__ import annotations

import hashlib
import logging
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue
from pydicom.pixel_data_handlers.util import apply_modality_lut

from pacs.config import MAX_UPLOAD_MB

logger = logging.getLogger("pacs.dicom_io")

MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# 사용자 안내 메시지 (01 규칙서 11.1, 04 요구사항 명세서 R-04)
MSG_INVALID_EXT = "DICOM 파일이 아니라서 등록할 수 없습니다. .dcm 파일을 올려 주세요."
MSG_FILE_TOO_LARGE = "파일이 너무 큽니다. 20MB 이하 파일을 올려 주세요."
MSG_UNREADABLE_DICOM = "파일을 열 수 없습니다. 손상되었거나 지원하지 않는 DICOM 형식입니다."
MSG_NO_PIXEL_DATA = "영상 데이터가 없는 DICOM 파일입니다."


class DicomValidationError(Exception):
    """DICOM 파일 검사 실패 시 사용자 안내 메시지를 담아 발생시키는 예외."""

    def __init__(self, message: str, code: str = "invalid_dicom") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


def compute_sha256(raw_bytes: bytes) -> str:
    """파일 바이트의 SHA-256 해시(16진수 소문자 문자열)를 계산한다."""
    return hashlib.sha256(raw_bytes).hexdigest()


def _first_number(value) -> float | None:
    """단일 숫자 또는 MultiValue에서 첫 번째 실수 값을 꺼낸다."""
    if value is None:
        return None
    if isinstance(value, MultiValue):
        return float(value[0]) if len(value) > 0 else None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_and_read_dataset(raw_bytes: bytes, filename: str) -> Dataset:
    """업로드된 파일의 4종 검사를 수행하고 유효한 pydicom Dataset을 돌려준다.

    검사 순서 (계산·처리 규칙 2장, R-04):
    1. 확장자(.dcm) 검사
    2. 파일 크기(20MB 이하) 검사
    3. DICOM 파일 열림 여부 검사
    4. 영상 데이터(PixelData) 존재 및 2D 배열 변환 가능 여부 검사
    """
    # 1. 확장자 검사
    if not filename or Path(filename).suffix.lower() != ".dcm":
        logger.warning("dicom_io.validate_ext failed filename=%s", filename)
        raise DicomValidationError(MSG_INVALID_EXT, code="invalid_extension")

    # 2. 용량 검사
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        logger.warning("dicom_io.validate_size failed filename=%s size=%d", filename, len(raw_bytes))
        raise DicomValidationError(MSG_FILE_TOO_LARGE, code="file_too_large")

    if len(raw_bytes) == 0:
        logger.warning("dicom_io.validate_open empty file filename=%s", filename)
        raise DicomValidationError(MSG_UNREADABLE_DICOM, code="unreadable_dicom")

    # 3. DICOM 열림 여부 검사
    try:
        ds = pydicom.dcmread(BytesIO(raw_bytes), force=False)
    except (InvalidDicomError, Exception) as exc:
        logger.warning("dicom_io.validate_open failed filename=%s err=%s", filename, exc)
        raise DicomValidationError(MSG_UNREADABLE_DICOM, code="unreadable_dicom") from exc

    # 4. 영상 데이터 존재 여부 검사
    if "PixelData" not in ds:
        logger.warning("dicom_io.validate_pixel missing PixelData filename=%s", filename)
        raise DicomValidationError(MSG_NO_PIXEL_DATA, code="no_pixel_data")

    try:
        arr = ds.pixel_array
    except Exception as exc:
        logger.warning("dicom_io.validate_pixel decode failed filename=%s err=%s", filename, exc)
        raise DicomValidationError(MSG_NO_PIXEL_DATA, code="no_pixel_data") from exc

    if arr is None or arr.size == 0 or arr.ndim < 2:
        logger.warning("dicom_io.validate_pixel empty array filename=%s", filename)
        raise DicomValidationError(MSG_NO_PIXEL_DATA, code="no_pixel_data")

    return ds


def dicom_to_uint8(ds: Dataset) -> np.ndarray:
    """DICOM 영상 데이터를 2차원 uint8(0~255) 배열로 정규화한다.

    - Modality LUT(RescaleSlope/Intercept) 적용
    - WindowCenter / WindowWidth가 있으면 윈도우 정규화 적용
    - MONOCHROME1(뼈가 어둡고 폐가 밝은 형식)은 흑백 반전하여 표준 표시로 통일
    """
    arr = apply_modality_lut(ds.pixel_array, ds).astype(np.float32)

    # 다중 프레임이면 첫 프레임을 사용
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            arr = arr[..., :3].mean(axis=-1)
        else:
            arr = arr[0]

    wc = _first_number(getattr(ds, "WindowCenter", None))
    ww = _first_number(getattr(ds, "WindowWidth", None))

    if wc is not None and ww is not None and ww > 0:
        low = wc - ww / 2.0
        high = wc + ww / 2.0
        arr = np.clip(arr, low, high)
        norm = (arr - low) / (high - low) * 255.0
    else:
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        if max_val > min_val:
            norm = (arr - min_val) / (max_val - min_val) * 255.0
        else:
            norm = np.zeros_like(arr, dtype=np.float32)

    img_uint8 = np.clip(np.rint(norm), 0, 255).astype(np.uint8)

    photometric = str(getattr(ds, "PhotometricInterpretation", "") or "").strip().upper()
    if photometric == "MONOCHROME1":
        img_uint8 = 255 - img_uint8

    return img_uint8


def dicom_to_rgb(ds: Dataset) -> np.ndarray:
    """AI 추론 입력용 3채널 RGB(H, W, 3) uint8 배열로 변환한다."""
    gray = dicom_to_uint8(ds)
    return np.stack([gray, gray, gray], axis=-1)


def uint8_to_png_bytes(img_uint8: np.ndarray) -> bytes:
    """2차원 uint8 영상을 보기용 PNG 바이트로 인코딩한다."""
    pil_img = Image.fromarray(img_uint8, mode="L")
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _format_patient_age(raw_age) -> str:
    """DICOM PatientAge 값(예: '045Y')을 읽기 쉬운 나이 문자열로 정리한다."""
    if raw_age is None:
        return ""
    text = str(raw_age).strip().upper()
    if not text:
        return ""
    if text.endswith("Y") and text[:-1].isdigit():
        return f"{int(text[:-1])}세"
    if text.isdigit():
        return f"{int(text)}세"
    return text


def extract_metadata(ds: Dataset, img_uint8: np.ndarray) -> dict:
    """케이스 저장에 필요한 촬영 정보만 추출한다. 이름 등 개인정보 태그는 제외한다 (R-03)."""
    height, width = int(img_uint8.shape[0]), int(img_uint8.shape[1])
    view_position = str(getattr(ds, "ViewPosition", "") or "").strip().upper()
    patient_sex = str(getattr(ds, "PatientSex", "") or "").strip().upper()
    patient_age = _format_patient_age(getattr(ds, "PatientAge", None))

    return {
        "view_position": view_position,
        "patient_age": patient_age,
        "patient_sex": patient_sex,
        "width": width,
        "height": height,
    }


def read_dicom(source: Union[bytes, Path, str, BinaryIO], filename: str | None = None) -> dict:
    """DICOM 입력을 검사·변환하여 저장 및 AI 추론에 필요한 결과를 한 번에 반환한다.

    반환 키:
    - raw_bytes: 원본 .dcm 바이트
    - file_sha256: 중복 검사용 SHA-256 해시
    - metadata: view_position, patient_age, patient_sex, width, height (개인정보 제외)
    - image_uint8: 2D (H, W) uint8 배열 (보기용·영상처리용)
    - image_rgb: 3D (H, W, 3) uint8 배열 (AI 추론용)
    - view_png_bytes: views/에 저장할 PNG 바이트
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        resolved_name = filename or path.name
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        resolved_name = filename or ""
        raw_bytes = source
    else:
        resolved_name = filename or getattr(source, "name", "")
        raw_bytes = source.read()

    ds = validate_and_read_dataset(raw_bytes, resolved_name)
    file_sha256 = compute_sha256(raw_bytes)
    img_uint8 = dicom_to_uint8(ds)
    img_rgb = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)
    png_bytes = uint8_to_png_bytes(img_uint8)
    metadata = extract_metadata(ds, img_uint8)

    return {
        "raw_bytes": raw_bytes,
        "file_sha256": file_sha256,
        "metadata": metadata,
        "image_uint8": img_uint8,
        "image_rgb": img_rgb,
        "view_png_bytes": png_bytes,
    }