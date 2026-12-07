"""processing.py 설정 검사가 계산·처리 규칙 7.2·9.2대로 거절하는지 확인한다."""

import numpy as np
import pytest

from pacs import config
from pacs.processing import apply_median, apply_processing, check_settings

MSG_UNSUPPORTED = "지원하지 않는 처리 방법입니다."
MSG_CANNY = "하위 임계값은 상위 임계값보다 작아야 합니다."


def out_of_range(key):
    """허용 범위 거절 메시지를 만든다."""
    return f"허용 범위를 벗어난 설정값입니다: {key}"


def default_params(algorithm):
    """config 기본값으로 params를 만든다."""
    return {key: spec["default"] for key, spec in config.PROCESSING_PARAMS[algorithm].items()}


@pytest.mark.parametrize("algorithm", config.ALGORITHMS)
def test_default_settings_pass(algorithm):
    """4종 모두 기본값 설정은 통과한다."""
    check_settings(algorithm, default_params(algorithm))


@pytest.mark.parametrize(
    "algorithm, params",
    [
        ("clahe", {"clip_limit": 1.0, "tile": 4}),
        ("clahe", {"clip_limit": 4.0, "tile": 16}),
        ("median", {"kernel": 7}),
        ("otsu", {"blur": 0}),
        ("canny", {"low": 0, "high": 255, "sigma": 0.0}),
        ("canny", {"low": 25, "high": 75, "sigma": 3.0}),
    ],
)
def test_boundary_settings_pass(algorithm, params):
    """값 목록·범위의 양 끝 값은 통과한다."""
    check_settings(algorithm, params)


@pytest.mark.parametrize("algorithm", ["sobel", "CLAHE", "", None])
def test_unsupported_algorithm(algorithm):
    """4종이 아닌 알고리즘 코드는 거절한다."""
    with pytest.raises(ValueError, match=f"^{MSG_UNSUPPORTED}$"):
        check_settings(algorithm, {})


@pytest.mark.parametrize(
    "algorithm, key, value",
    [
        ("clahe", "clip_limit", 0.5),
        ("clahe", "clip_limit", 4.5),
        ("clahe", "clip_limit", 2.2),
        ("clahe", "tile", 5),
        ("clahe", "tile", 8.0),
        ("median", "kernel", 4),
        ("median", "kernel", 9),
        ("otsu", "blur", 2),
        ("canny", "low", -1),
        ("canny", "high", 256),
        ("canny", "low", 50.5),
        ("canny", "sigma", 0.7),
        ("canny", "sigma", 3.5),
        ("median", "kernel", "3"),
        ("median", "kernel", True),
        ("median", "kernel", None),
    ],
)
def test_param_out_of_range(algorithm, key, value):
    """값 목록·범위·간격·형식을 벗어난 값은 키 이름과 함께 거절한다."""
    params = default_params(algorithm)
    params[key] = value
    with pytest.raises(ValueError, match=f"^{out_of_range(key)}$"):
        check_settings(algorithm, params)


def test_missing_param():
    """필요한 키가 빠지면 그 키 이름으로 거절한다."""
    with pytest.raises(ValueError, match=f"^{out_of_range('tile')}$"):
        check_settings("clahe", {"clip_limit": 2.0})


def test_unknown_param():
    """모르는 키가 있으면 그 키 이름으로 거절한다."""
    params = default_params("median")
    params["sigma"] = 1.0
    with pytest.raises(ValueError, match=f"^{out_of_range('sigma')}$"):
        check_settings("median", params)


@pytest.mark.parametrize("low, high", [(150, 150), (200, 100)])
def test_canny_low_not_below_high(low, high):
    """Canny 하위 임계값이 상위 임계값보다 크거나 같으면 거절한다."""
    with pytest.raises(ValueError, match=f"^{MSG_CANNY}$"):
        check_settings("canny", {"low": low, "high": high, "sigma": 1.0})


# ---------------------------------------------------------------------------
# === A 담당: Median ===
# ---------------------------------------------------------------------------
def _median_gray_image(value=100, size=21):
    """한 가지 밝기로 채운 8비트 흑백 영상을 만든다."""
    return np.full((size, size), value, dtype=np.uint8)


@pytest.mark.parametrize("kernel", [3, 5, 7])
def test_median_same_shape_and_type(kernel):
    """커널 3·5·7 모두 결과가 입력과 같은 크기의 8비트 흑백 영상이다."""
    image = np.random.default_rng(0).integers(0, 256, (40, 30), dtype=np.uint8)
    result = apply_median(image, kernel)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_median_removes_single_noise_pixel():
    """고른 회색 영상에 찍힌 점 하나(잡음)는 Median 뒤에 사라진다."""
    image = _median_gray_image(100)
    image[10, 10] = 255
    result = apply_median(image, 3)
    assert np.array_equal(result, _median_gray_image(100))


def test_median_kernel_changes_result():
    """3×3 흰 사각형은 커널 3이면 가운데가 남고, 커널 7이면 사라진다."""
    image = _median_gray_image(0)
    image[9:12, 9:12] = 255
    assert apply_median(image, 3)[10, 10] == 255
    assert apply_median(image, 7)[10, 10] == 0


def test_median_keeps_input():
    """처리 뒤에도 입력 영상은 바뀌지 않는다."""
    image = _median_gray_image(100)
    image[10, 10] = 255
    before = image.copy()
    apply_median(image, 5)
    assert np.array_equal(image, before)


def test_median_through_apply_processing():
    """apply_processing으로 불러도 apply_median과 같은 결과가 나온다."""
    image = np.random.default_rng(1).integers(0, 256, (40, 30), dtype=np.uint8)
    result = apply_processing(image, config.ALGO_MEDIAN, {"kernel": 5})
    assert np.array_equal(result, apply_median(image, 5))
