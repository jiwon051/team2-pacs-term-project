"""DICOM 파일 검사, 픽셀 변환, 해시 계산 및 촬영 정보 추출 모듈 (R-03, R-04)."""

from __future__ import annotations

import hashlib
import logging
import re
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import Dataset

from pacs.config import MAX_UPLOAD_MB

logger = logging.getLogger("pacs.dicom_io")

MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# 화면 안내 메시지 (05 계산·처리 규칙 2장)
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


def validate_and_read_dataset(raw_bytes: bytes, filename: str) -> Dataset:
    """업로드된 파일의 4종 검사를 순서대로 수행하고 유효한 pydicom Dataset을 돌려준다.

    검사 순서 (05 계산·처리 규칙 2장):
    1. 확장자(.dcm, 대소문자 무시)
    2. 용량(20MB 이하)
    3. 열기(pydicom 읽기 및 픽셀 디코딩 가능 여부, 지원하지 않는 압축 포함)
    4. 영상 데이터(PixelData 존재 여부)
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

    # 3. 열기 검사 (pydicom 파싱)
    try:
        ds = pydicom.dcmread(BytesIO(raw_bytes), force=False)
    except Exception as exc:
        logger.warning("dicom_io.validate_open failed filename=%s err=%s", filename, exc)
        raise DicomValidationError(MSG_UNREADABLE_DICOM, code="unreadable_dicom") from exc

    # 4. 영상 데이터(PixelData) 존재 여부 검사
    if "PixelData" not in ds:
        logger.warning("dicom_io.validate_pixel missing PixelData filename=%s", filename)
        raise DicomValidationError(MSG_NO_PIXEL_DATA, code="no_pixel_data")

    # 3. 열기 검사 (픽셀 꺼내기 및 지원하지 않는 압축 거절)
    try:
        arr = ds.pixel_array
    except Exception as exc:
        logger.warning("dicom_io.validate_decode failed filename=%s err=%s", filename, exc)
        raise DicomValidationError(MSG_UNREADABLE_DICOM, code="unreadable_dicom") from exc

    if arr is None or arr.size == 0 or arr.ndim < 2:
        logger.warning("dicom_io.validate_decode empty array filename=%s", filename)
        raise DicomValidationError(MSG_UNREADABLE_DICOM, code="unreadable_dicom")

    return ds


def dicom_to_uint8(ds: Dataset) -> np.ndarray:
    """DICOM 영상 데이터를 2차원 uint8(0~255) 배열로 맞춘다 (05 계산·처리 규칙 1.2장).

    - 8비트이고 값이 0~255 안이면 그대로 쓴다.
    - 그 밖(12·16비트 등)은 최솟값~최댓값으로 선형 정규화 후 반올림한다.
    - 창(WindowCenter/Width) 값은 쓰지 않는다.
    - MONOCHROME1이면 255 - 값으로 반전한다.
    """
    arr = ds.pixel_array

    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            arr = arr[..., :3].mean(axis=-1)
        else:
            arr = arr[0]

    bits_allocated = int(getattr(ds, "BitsAllocated", 0) or 0)
    is_8bit = arr.dtype == np.uint8 or (
        bits_allocated == 8 and float(np.min(arr)) >= 0 and float(np.max(arr)) <= 255
    )

    if is_8bit:
        img_uint8 = arr.astype(np.uint8, copy=True)
    else:
        arr_f = arr.astype(np.float32)
        min_val = float(np.min(arr_f))
        max_val = float(np.max(arr_f))
        if max_val > min_val:
            norm = (arr_f - min_val) / (max_val - min_val) * 255.0
        else:
            norm = np.zeros_like(arr_f, dtype=np.float32)
        img_uint8 = np.clip(np.rint(norm), 0, 255).astype(np.uint8)

    photometric = str(getattr(ds, "PhotometricInterpretation", "") or "").strip().upper()
    if photometric == "MONOCHROME1":
        img_uint8 = 255 - img_uint8

    return img_uint8


def uint8_to_png_bytes(img_uint8: np.ndarray) -> bytes:
    """2차원 uint8 영상을 보기용 PNG 바이트로 인코딩한다."""
    pil_img = Image.fromarray(img_uint8)
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _parse_patient_age(raw_age) -> int | None:
    """DICOM PatientAge 값에서 숫자만 꺼내 정수로 반환한다 ('058Y' -> 58, '15' -> 15, 없으면 None)."""
    if raw_age is None:
        return None
    match = re.search(r"\d+", str(raw_age))
    if not match:
        return None
    return int(match.group())


def extract_metadata(ds: Dataset, img_uint8: np.ndarray) -> dict:
    """케이스 저장에 필요한 촬영 정보만 추출한다. 이름 등 개인정보 태그는 제외한다 (05 1.3장, 02 1.4장)."""
    height, width = int(img_uint8.shape[0]), int(img_uint8.shape[1])
    source_id = str(getattr(ds, "PatientID", "") or "").strip()
    view_position = str(getattr(ds, "ViewPosition", "") or "").strip()
    age = _parse_patient_age(getattr(ds, "PatientAge", None))
    sex = str(getattr(ds, "PatientSex", "") or "").strip()

    return {
        "source_id": source_id,
        "view_position": view_position,
        "age": age,
        "sex": sex,
        "width": width,
        "height": height,
    }


def read_dicom(source: Union[bytes, Path, str, BinaryIO], filename: str | None = None) -> dict:
    """DICOM 입력을 검사·변환하여 저장 및 AI 추론에 필요한 결과를 한 번에 반환한다."""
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