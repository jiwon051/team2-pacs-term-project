"""processing.py 설정 검사가 계산·처리 규칙 7.2·9.2대로 거절하는지 확인한다."""

import numpy as np
import pytest

from pacs import config
from pacs.processing import (
    apply_canny,
    apply_clahe,
    apply_median,
    apply_otsu,
    apply_processing,
    check_settings,
    update_used_processing,
)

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


# ---------------------------------------------------------------------------
# === B 담당: Otsu ===
# ---------------------------------------------------------------------------
def _otsu_two_level_image():
    """왼쪽 절반은 어둡게(50), 오른쪽 절반은 밝게(200) 채운 8비트 흑백 영상을 만든다."""
    image = np.full((20, 20), 50, dtype=np.uint8)
    image[:, 10:] = 200
    return image


@pytest.mark.parametrize("blur", [0, 3, 5, 7])
def test_otsu_same_shape_and_binary(blur):
    """blur 0·3·5·7 모두 결과가 입력과 같은 크기의 uint8이고 값은 0 또는 255뿐이다."""
    image = np.random.default_rng(2).integers(0, 256, (40, 30), dtype=np.uint8)
    result = apply_otsu(image, blur)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert set(np.unique(result)) <= {0, 255}


def test_otsu_splits_dark_and_bright():
    """어두운 쪽은 0, 밝은 쪽은 255가 된다."""
    result = apply_otsu(_otsu_two_level_image(), 0)
    assert np.all(result[:, :10] == 0)
    assert np.all(result[:, 10:] == 255)


def test_otsu_blur_removes_single_bright_pixel():
    """어두운 쪽의 흰 점 하나는 블러 없이는 남고, blur 3이면 사라진다."""
    image = _otsu_two_level_image()
    image[10, 3] = 255
    assert apply_otsu(image, 0)[10, 3] == 255
    assert apply_otsu(image, 3)[10, 3] == 0


def test_otsu_keeps_input():
    """처리 뒤에도 입력 영상은 바뀌지 않는다."""
    image = _otsu_two_level_image()
    before = image.copy()
    apply_otsu(image, 5)
    assert np.array_equal(image, before)


def test_otsu_through_apply_processing():
    """apply_processing으로 불러도 apply_otsu와 같은 결과가 나온다."""
    image = np.random.default_rng(3).integers(0, 256, (40, 30), dtype=np.uint8)
    result = apply_processing(image, config.ALGO_OTSU, {"blur": 5})
    assert np.array_equal(result, apply_otsu(image, 5))


# ---------------------------------------------------------------------------
# === D 담당: CLAHE ===
# ---------------------------------------------------------------------------
CLAHE_PARAMS = config.PROCESSING_PARAMS[config.ALGO_CLAHE]
CLAHE_CLIPS = CLAHE_PARAMS["clip_limit"]["values"]
CLAHE_TILES = CLAHE_PARAMS["tile"]["values"]
CLIP_DEFAULT = CLAHE_PARAMS["clip_limit"]["default"]
TILE_DEFAULT = CLAHE_PARAMS["tile"]["default"]


def _clahe_smooth_image():
    """밝기 100~140으로 몰린 128×128 영상(가로 그라데이션 + 약한 잡음)을 만든다."""
    rng = np.random.default_rng(5)
    base = np.tile(np.linspace(100, 140, 128), (128, 1))
    return np.clip(base + rng.normal(0, 3, (128, 128)), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("clip_limit", CLAHE_CLIPS)
@pytest.mark.parametrize("tile", CLAHE_TILES)
def test_clahe_same_shape_and_type(clip_limit, tile):
    """clip_limit·tile 모든 조합에서 결과가 입력과 같은 크기의 8비트 흑백 영상이다."""
    image = np.random.default_rng(4).integers(0, 256, (40, 30), dtype=np.uint8)
    result = apply_clahe(image, clip_limit, tile)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_clahe_raises_contrast():
    """밝기가 좁게 몰린 영상은 CLAHE 뒤에 밝기 퍼짐(표준편차)이 커진다."""
    image = np.random.default_rng(0).integers(100, 141, (64, 64), dtype=np.uint8)
    assert apply_clahe(image, CLIP_DEFAULT, TILE_DEFAULT).std() > image.std()


def test_clahe_clip_limit_changes_result():
    """같은 영상에 clip_limit만 바꾸면 결과가 달라진다."""
    image = _clahe_smooth_image()
    low, high = min(CLAHE_CLIPS), max(CLAHE_CLIPS)
    assert not np.array_equal(apply_clahe(image, low, TILE_DEFAULT), apply_clahe(image, high, TILE_DEFAULT))


def test_clahe_tile_changes_result():
    """같은 영상에 tile만 바꾸면 결과가 달라진다."""
    image = _clahe_smooth_image()
    small, large = min(CLAHE_TILES), max(CLAHE_TILES)
    assert not np.array_equal(apply_clahe(image, CLIP_DEFAULT, small), apply_clahe(image, CLIP_DEFAULT, large))


def test_clahe_keeps_input():
    """처리 뒤에도 입력 영상은 바뀌지 않는다."""
    image = _clahe_smooth_image()
    before = image.copy()
    apply_clahe(image, CLIP_DEFAULT, TILE_DEFAULT)
    assert np.array_equal(image, before)


def test_clahe_small_non_square_image():
    """타일보다 작은 가로·세로가 다른 영상도 같은 크기로 처리된다."""
    image = np.random.default_rng(6).integers(0, 256, (5, 7), dtype=np.uint8)
    assert apply_clahe(image, CLIP_DEFAULT, max(CLAHE_TILES)).shape == (5, 7)


def test_clahe_through_apply_processing():
    """apply_processing으로 불러도 apply_clahe와 같은 결과가 나온다."""
    image = _clahe_smooth_image()
    result = apply_processing(image, config.ALGO_CLAHE, {"clip_limit": CLIP_DEFAULT, "tile": TILE_DEFAULT})
    assert np.array_equal(result, apply_clahe(image, CLIP_DEFAULT, TILE_DEFAULT))


# ---------------------------------------------------------------------------
# === D 담당: 사용한 처리 목록 (05 10.1) ===
# ---------------------------------------------------------------------------
CLAHE_2 = {"algorithm": "clahe", "params": {"clip_limit": 2.0, "tile": 8}}
MEDIAN_3 = {"algorithm": "median", "params": {"kernel": 3}}


def test_used_processing_adds_new_algorithm_at_end():
    """처음 쓴 알고리즘은 목록 맨 뒤에 붙는다."""
    assert update_used_processing([CLAHE_2], "median", {"kernel": 3}) == [CLAHE_2, MEDIAN_3]


def test_used_processing_keeps_last_setting_per_algorithm():
    """같은 알고리즘을 다시 쓰면 이전 설정을 지우고 마지막 설정 1개만 맨 뒤에 둔다."""
    result = update_used_processing([CLAHE_2, MEDIAN_3], "clahe", {"clip_limit": 3.0, "tile": 16})
    assert result == [MEDIAN_3, {"algorithm": "clahe", "params": {"clip_limit": 3.0, "tile": 16}}]


def test_used_processing_does_not_change_input():
    """원래 목록과 넘긴 params 는 바뀌지 않는다 (저장된 값이 나중에 같이 바뀌지 않게)."""
    used, params = [CLAHE_2], {"kernel": 5}
    result = update_used_processing(used, "median", params)
    params["kernel"] = 7
    assert used == [CLAHE_2] and result[-1]["params"] == {"kernel": 5}


# ---------------------------------------------------------------------------
# === C 담당: Canny ===
# ---------------------------------------------------------------------------
def _canny_step_image():
    """왼쪽 절반은 어둡게(50), 오른쪽 절반은 밝게(200) 채운 8비트 흑백 영상을 만든다."""
    image = np.full((40, 40), 50, dtype=np.uint8)
    image[:, 20:] = 200
    return image


@pytest.mark.parametrize("sigma", [0.0, 1.0, 2.0])
def test_canny_same_shape_and_binary(sigma):
    """sigma 0·1.0·2.0 모두 결과가 입력과 같은 크기의 uint8이고 값은 0 또는 255뿐이다."""
    image = np.random.default_rng(7).integers(0, 256, (40, 30), dtype=np.uint8)
    result = apply_canny(image, 50, 150, sigma)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert set(np.unique(result)) <= {0, 255}


def test_canny_detects_step_edge():
    """밝기가 크게 바뀌는 경계선에서 에지(255)를 찾고, 평평한 영역은 0이다."""
    result = apply_canny(_canny_step_image(), 50, 150, 0.0)
    assert np.any(result[:, 18:22] == 255)
    assert np.all(result[:, :10] == 0)
    assert np.all(result[:, 30:] == 0)


def test_canny_sigma_changes_result():
    """같은 영상에 sigma만 바꾸면 결과가 달라진다."""
    image = _canny_step_image()
    image[10, 5] = 255
    assert not np.array_equal(apply_canny(image, 50, 150, 0.0), apply_canny(image, 50, 150, 2.0))


def test_canny_keeps_input():
    """처리 뒤에도 입력 영상은 바뀌지 않는다."""
    image = _canny_step_image()
    before = image.copy()
    apply_canny(image, 50, 150, 1.0)
    assert np.array_equal(image, before)


def test_canny_through_apply_processing():
    """apply_processing으로 불러도 apply_canny와 같은 결과가 나온다."""
    image = np.random.default_rng(8).integers(0, 256, (40, 30), dtype=np.uint8)
    result = apply_processing(image, config.ALGO_CANNY, {"low": 50, "high": 150, "sigma": 1.0})
    assert np.array_equal(result, apply_canny(image, 50, 150, 1.0))
