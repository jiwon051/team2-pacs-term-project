"""ROI 박스 정리·범위 검사·통계·히스토그램 (계산·처리 규칙 3·8·9.1장).

좌표는 원본 픽셀 기준 정수 {x, y, w, h}이고, 영상 배열은 [y : y + h, x : x + w]로 자른다.
"""

from __future__ import annotations

import logging
import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Sequence

import numpy as np

from pacs.processing import _is_integer

logger = logging.getLogger("pacs.roi")

# 화면 메시지 (계산·처리 규칙 9.1)
MSG_ROI_OUT_OF_RANGE = "ROI가 영상 범위를 벗어났습니다."
MSG_ROI_TOO_SMALL = "ROI가 너무 작습니다. 다시 그려 주세요."


# ---------------------------------------------------------------------------
# 반올림 (계산·처리 규칙 3.2: 0.5에서 올림, Python round() 쓰지 않음)
# ---------------------------------------------------------------------------
def round_half_up(value: float) -> int:
    """0.5에서 올려 정수로 만든다 (내림(값 + 0.5))."""
    return math.floor(value + 0.5)


def _round_1(value: float) -> float:
    """0.5에서 올려 소수 첫째 자리로 맞춘다 (평균·표준편차 표시용)."""
    return float(Decimal(repr(float(value))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# 박스 정리 (계산·처리 규칙 3.3)
# ---------------------------------------------------------------------------
def box_from_points(xs: Sequence[float], ys: Sequence[float]) -> dict:
    """화면에서 그린 박스의 두 점을 드래그 방향과 상관없이 정수 {x, y, w, h}로 정리한다."""
    x = round_half_up(min(xs))
    y = round_half_up(min(ys))
    w = round_half_up(max(xs)) - x
    h = round_half_up(max(ys)) - y
    return {"x": x, "y": y, "w": w, "h": h}


# ---------------------------------------------------------------------------
# 검사 (계산·처리 규칙 9.1). 범위를 먼저, 크기를 나중에 본다
# ---------------------------------------------------------------------------
def check_roi(roi: dict, width: int, height: int) -> None:
    """ROI가 영상 안에 있고 크기가 1픽셀 이상인지 검사하고, 틀리면 화면 메시지로 ValueError를 던진다."""
    # 깨진 ROI는 다시 그리면 되므로 화면에는 기존 문구를 보이고, 자세한 내용은 로그에 남긴다 (01 규칙서 11.2)
    if not isinstance(roi, dict) or not all(_is_integer(roi.get(k)) for k in ("x", "y", "w", "h")):
        logger.error("roi.check_roi 잘못된 ROI: %r", roi)
        raise ValueError(MSG_ROI_TOO_SMALL)
    x, y, w, h = (int(roi[k]) for k in ("x", "y", "w", "h"))  # numpy 작은 정수의 합 넘침을 막는다
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError(MSG_ROI_OUT_OF_RANGE)
    if w < 1 or h < 1:
        raise ValueError(MSG_ROI_TOO_SMALL)


def _roi_pixels(image: np.ndarray, roi: dict) -> np.ndarray:
    """ROI를 검사한 뒤 영상에서 ROI 안 픽셀을 잘라 돌려준다."""
    height, width = image.shape[:2]
    check_roi(roi, width, height)
    x, y, w, h = (int(roi[k]) for k in ("x", "y", "w", "h"))
    return image[y : y + h, x : x + w]


# ---------------------------------------------------------------------------
# 통계·히스토그램 (계산·처리 규칙 8.2)
# ---------------------------------------------------------------------------
def roi_stats(image: np.ndarray, roi: dict) -> dict:
    """ROI 안 픽셀의 평균과 모집단 표준편차를 소수 첫째 자리로 돌려준다 ({mean, std})."""
    pixels = _roi_pixels(image, roi).astype(np.float64)
    return {"mean": _round_1(pixels.mean()), "std": _round_1(pixels.std())}


def roi_histogram(image: np.ndarray, roi: dict) -> np.ndarray:
    """ROI 안 픽셀 값을 0~255 256칸으로 센다 (화면 표시용, 저장하지 않음)."""
    if image.dtype != np.uint8:
        raise TypeError(f"roi_histogram 은 uint8 영상만 받습니다: {image.dtype}")  # 코드 오류라 화면 문구 없음
    pixels = _roi_pixels(image, roi)
    return np.bincount(pixels.ravel(), minlength=256)
