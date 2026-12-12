"""영상처리 4종(CLAHE·Median·Otsu·Canny)과 처리 설정 검사 (계산·처리 규칙 7장, 9.2).

입력은 늘 보기용 영상(8비트 흑백)이고, 결과는 입력과 같은 크기의 8비트 흑백 영상이다.
알고리즘 함수는 담당자가 자기 구역에만 채운다.
"""

from __future__ import annotations

import cv2
import numpy as np

from pacs.config import (
    ALGO_CANNY,
    ALGO_CLAHE,
    ALGO_MEDIAN,
    ALGO_OTSU,
    ALGORITHMS,
    PROCESSING_PARAMS,
)

# 화면 메시지 (계산·처리 규칙 9.2)
MSG_UNSUPPORTED_ALGORITHM = "지원하지 않는 처리 방법입니다."
MSG_PARAM_OUT_OF_RANGE = "허용 범위를 벗어난 설정값입니다: {key}"
MSG_CANNY_THRESHOLD = "하위 임계값은 상위 임계값보다 작아야 합니다."


# ---------------------------------------------------------------------------
# 설정 검사 (D)
# ---------------------------------------------------------------------------
def _is_number(value) -> bool:
    """bool을 뺀 정수·실수인지 확인한다."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _is_integer(value) -> bool:
    """bool을 뺀 정수인지 확인한다."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _check_param(key: str, value, spec: dict) -> None:
    """파라미터 하나가 config의 값 목록 또는 정수 범위 안에 있는지 검사한다."""
    message = MSG_PARAM_OUT_OF_RANGE.format(key=key)
    if not _is_number(value):
        raise ValueError(message)
    if "values" in spec:
        allowed = spec["values"]
        if all(isinstance(v, int) for v in allowed) and not _is_integer(value):
            raise ValueError(message)
        if value not in allowed:
            raise ValueError(message)
    else:
        if not _is_integer(value) or not spec["min"] <= value <= spec["max"]:
            raise ValueError(message)


def check_settings(algorithm, params) -> None:
    """처리 설정(알고리즘·파라미터)을 검사하고, 틀리면 화면 메시지로 ValueError를 던진다."""
    if algorithm not in ALGORITHMS:
        raise ValueError(MSG_UNSUPPORTED_ALGORITHM)
    specs = PROCESSING_PARAMS[algorithm]
    params = params if isinstance(params, dict) else {}

    for key in params:
        if key not in specs:
            raise ValueError(MSG_PARAM_OUT_OF_RANGE.format(key=key))
    for key, spec in specs.items():
        if key not in params:
            raise ValueError(MSG_PARAM_OUT_OF_RANGE.format(key=key))
        _check_param(key, params[key], spec)

    if algorithm == ALGO_CANNY and params["low"] >= params["high"]:
        raise ValueError(MSG_CANNY_THRESHOLD)


# ---------------------------------------------------------------------------
# 처리 적용 (D)
# ---------------------------------------------------------------------------
def apply_processing(image: np.ndarray, algorithm: str, params: dict) -> np.ndarray:
    """설정을 검사한 뒤 보기용 영상에 알고리즘 하나를 적용해 결과 영상을 돌려준다."""
    check_settings(algorithm, params)
    func = _ALGORITHM_FUNCS[algorithm]
    result = func(image, **params)
    if result.shape != image.shape or result.dtype != np.uint8:
        raise RuntimeError(
            f"{algorithm} 결과가 입력과 다릅니다: 입력 {image.shape} {image.dtype}, 결과 {result.shape} {result.dtype}"
        )
    return result


def update_used_processing(used: list[dict], algorithm: str, params: dict) -> list[dict]:
    """사용한 처리 목록에 설정을 넣는다. 알고리즘마다 마지막 설정 1개, 다시 쓴 알고리즘은 맨 뒤로 (05 10.1)."""
    kept = [item for item in used if item["algorithm"] != algorithm]
    return kept + [{"algorithm": algorithm, "params": dict(params)}]


# ---------------------------------------------------------------------------
# === D 담당: CLAHE ===
# ---------------------------------------------------------------------------
def apply_clahe(image: np.ndarray, clip_limit: float, tile: int) -> np.ndarray:
    """CLAHE로 국소 대비를 높인다 (clipLimit=clip_limit, tileGridSize=(tile, tile))."""
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(image)


# ---------------------------------------------------------------------------
# === A 담당: Median ===
# ---------------------------------------------------------------------------
def apply_median(image: np.ndarray, kernel: int) -> np.ndarray:
    """Median 필터로 잡음을 줄인다 (medianBlur(kernel))."""
    return cv2.medianBlur(image, kernel)


# ---------------------------------------------------------------------------
# === B 담당: Otsu ===
# ---------------------------------------------------------------------------
def apply_otsu(image: np.ndarray, blur: int) -> np.ndarray:
    """blur > 0이면 가우시안 블러 뒤 Otsu 이진화한다. 결과는 0 또는 255."""
    src = cv2.GaussianBlur(image, (blur, blur), 0) if blur > 0 else image
    _, result = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result


# ---------------------------------------------------------------------------
# === C 담당: Canny ===
# ---------------------------------------------------------------------------
def apply_canny(image: np.ndarray, low: int, high: int, sigma: float) -> np.ndarray:
    """sigma > 0이면 가우시안 블러 뒤 Canny 에지를 검출한다. 결과는 0 또는 255."""
    src = cv2.GaussianBlur(image, (0, 0), float(sigma)) if sigma > 0 else image
    return cv2.Canny(src, int(low), int(high))


# 알고리즘 코드 → 처리 함수 (파라미터 키 = 함수 인자 이름)
_ALGORITHM_FUNCS = {
    ALGO_CLAHE: apply_clahe,
    ALGO_MEDIAN: apply_median,
    ALGO_OTSU: apply_otsu,
    ALGO_CANNY: apply_canny,
}
