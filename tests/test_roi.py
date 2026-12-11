"""roi.py 박스 정리·범위 검사·통계가 계산·처리 규칙 3·8·9.1·17장대로 동작하는지 확인한다."""

import numpy as np
import pytest

from pacs.roi import MSG_ROI_TOO_SMALL, box_from_points, check_roi, roi_histogram, roi_stats, round_half_up

MSG_OUT = "ROI가 영상 범위를 벗어났습니다."
MSG_SMALL = "ROI가 너무 작습니다. 다시 그려 주세요."


def roi(x, y, w, h):
    """ROI dict를 만든다."""
    return {"x": x, "y": y, "w": w, "h": h}


# ---------------------------------------------------------------------------
# 반올림 (17장 예시)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value, expected", [(2.5, 3), (3.5, 4), (-0.5, 0)])
def test_round_half_up_example(value, expected):
    """17장 반올림 예시: 2.5, 3.5, −0.5 → 3, 4, 0."""
    assert round_half_up(value) == expected


@pytest.mark.parametrize("value, expected", [(2.49, 2), (-1.5, -1), (1023.5, 1024), (7.0, 7)])
def test_round_half_up_other(value, expected):
    """0.5 미만은 내리고, 음수도 내림(값 + 0.5)으로 계산한다."""
    assert round_half_up(value) == expected


# ---------------------------------------------------------------------------
# 박스 정리 (17장 예시, 3.3)
# ---------------------------------------------------------------------------
def test_box_from_points_example():
    """17장 화면 박스 정리 예시: x [700, 92], y [187, 708] → {92, 187, 608, 521}."""
    assert box_from_points([700, 92], [187, 708]) == roi(92, 187, 608, 521)


def test_box_from_points_any_direction():
    """드래그 방향이 달라도 같은 박스가 나온다."""
    expected = roi(92, 187, 608, 521)
    assert box_from_points([92, 700], [187, 708]) == expected
    assert box_from_points([700, 92], [708, 187]) == expected


def test_box_from_points_whole_image():
    """3.3 예시: 영상 전체(−0.5 ~ 1023.5)를 고르면 {0, 0, 1024, 1024}."""
    assert box_from_points([-0.5, 1023.5], [1023.5, -0.5]) == roi(0, 0, 1024, 1024)


def test_box_from_points_rounds_each_end():
    """w·h는 끝점을 각각 반올림한 뒤 뺀다: x 10.4~20.6 → x 10, w 21 − 10 = 11."""
    assert box_from_points([10.4, 20.6], [5.5, 9.4]) == roi(10, 6, 11, 3)


def test_box_from_points_returns_int():
    """좌표는 정수로 저장한다 (3.2)."""
    box = box_from_points([10.4, 20.6], [5.5, 9.4])
    assert all(type(v) is int for v in box.values())


# ---------------------------------------------------------------------------
# 범위·크기 검사 (17장 예시, 9.1)
# ---------------------------------------------------------------------------
def test_check_roi_example_out_of_range():
    """17장 ROI 범위 예시: 1024 영상, {900, 100, 200, 50} → x + w = 1100 > 1024 거절."""
    with pytest.raises(ValueError, match=f"^{MSG_OUT}$"):
        check_roi(roi(900, 100, 200, 50), 1024, 1024)


@pytest.mark.parametrize(
    "box",
    [roi(-1, 0, 10, 10), roi(0, -1, 10, 10), roi(0, 1000, 10, 25), roi(1020, 0, 5, 10)],
)
def test_check_roi_out_of_range(box):
    """x·y가 음수이거나 오른쪽·아래로 넘치면 거절한다."""
    with pytest.raises(ValueError, match=f"^{MSG_OUT}$"):
        check_roi(box, 1024, 1024)


@pytest.mark.parametrize("box", [roi(0, 0, 1024, 1024), roi(1023, 1023, 1, 1), roi(0, 0, 1, 1)])
def test_check_roi_inside_passes(box):
    """영상 끝에 딱 맞는 ROI와 1픽셀 ROI는 통과한다."""
    check_roi(box, 1024, 1024)


@pytest.mark.parametrize("box", [roi(100, 100, 0, 50), roi(100, 100, 50, 0), roi(5, 5, 0, 0)])
def test_check_roi_too_small(box):
    """w나 h가 1보다 작으면 거절한다."""
    with pytest.raises(ValueError, match=f"^{MSG_SMALL}$"):
        check_roi(box, 1024, 1024)


def test_check_roi_range_checked_before_size():
    """영상 밖이면서 크기도 0이면 범위 메시지로 거절한다."""
    with pytest.raises(ValueError, match=f"^{MSG_OUT}$"):
        check_roi(roi(-5, 10, 0, 0), 1024, 1024)


def test_check_roi_non_square_image():
    """가로·세로가 다른 영상에서 너비·높이를 바꿔 쓰지 않는다."""
    check_roi(roi(0, 0, 300, 200), 300, 200)
    with pytest.raises(ValueError, match=f"^{MSG_OUT}$"):
        check_roi(roi(0, 0, 200, 300), 300, 200)


# ---------------------------------------------------------------------------
# 통계 (8.2)
# ---------------------------------------------------------------------------
def test_roi_stats_known_values():
    """ROI 안 값 10·20·30·40 → 평균 25.0, 모집단 표준편차 √125 = 11.18 → 11.2."""
    image = np.zeros((10, 10), dtype=np.uint8)
    image[2:4, 3:5] = [[10, 20], [30, 40]]
    image[0, 0] = 255  # ROI 밖 픽셀은 계산에 들어가지 않는다
    assert roi_stats(image, roi(3, 2, 2, 2)) == {"mean": 25.0, "std": 11.2}


def test_roi_stats_rounds_half_up():
    """소수 첫째 자리도 0.5에서 올린다: 평균 0.25 → 0.3 (round()라면 0.2)."""
    image = np.zeros((4, 4), dtype=np.uint8)
    image[0, 3] = 1
    assert roi_stats(image, roi(0, 0, 4, 1)) == {"mean": 0.3, "std": 0.4}


def test_roi_stats_uses_x_as_column():
    """x는 열, y는 행이다 (배열 [y : y + h, x : x + w])."""
    image = np.zeros((5, 8), dtype=np.uint8)
    image[1, 6] = 200
    assert roi_stats(image, roi(6, 1, 1, 1))["mean"] == 200.0
    assert roi_stats(image, roi(1, 1, 1, 1))["mean"] == 0.0


def test_roi_stats_rejects_bad_roi():
    """잘못된 ROI는 통계를 내지 않고 거절한다."""
    image = np.zeros((1024, 1024), dtype=np.uint8)
    with pytest.raises(ValueError, match=f"^{MSG_OUT}$"):
        roi_stats(image, roi(900, 100, 200, 50))


# ---------------------------------------------------------------------------
# 히스토그램 (8.2)
# ---------------------------------------------------------------------------
def test_roi_histogram_256_bins():
    """히스토그램은 0~255 256칸이고, 합은 ROI 픽셀 수(w × h)다."""
    image = np.random.default_rng(0).integers(0, 256, (50, 40), dtype=np.uint8)
    hist = roi_histogram(image, roi(5, 10, 20, 15))
    assert len(hist) == 256
    assert hist.sum() == 20 * 15


def test_roi_histogram_counts():
    """값마다 개수를 센다."""
    image = np.zeros((4, 4), dtype=np.uint8)
    image[0, :3] = [0, 255, 255]
    hist = roi_histogram(image, roi(0, 0, 3, 1))
    assert hist[0] == 1
    assert hist[255] == 2


def test_roi_histogram_rejects_bad_roi():
    """잘못된 ROI는 히스토그램을 내지 않고 거절한다."""
    image = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(ValueError, match=f"^{MSG_SMALL}$"):
        roi_histogram(image, roi(2, 2, 0, 3))


# --- 모양이 잘못된 ROI·영상 (저장 데이터가 깨졌을 때) ---
@pytest.mark.parametrize(
    "roi",
    [{}, {"x": 1, "y": 1, "w": 5}, {"x": 1.0, "y": 1, "w": 5, "h": 5}, {"x": True, "y": 1, "w": 5, "h": 5}, None, [1, 1, 5, 5]],
)
def test_check_roi_rejects_malformed_roi(roi):
    """키가 빠졌거나 정수가 아닌(실수·bool) ROI는 TypeError·KeyError가 아니라 ValueError로 거절한다."""
    with pytest.raises(ValueError, match=f"^{MSG_ROI_TOO_SMALL}$"):
        check_roi(roi, 1024, 1024)


def test_check_roi_accepts_numpy_integers():
    """numpy 정수로 된 ROI도 통과한다."""
    check_roi({"x": np.int64(1), "y": np.int32(1), "w": np.int64(5), "h": np.int64(5)}, 10, 10)


@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int32])
def test_roi_histogram_rejects_non_uint8_image(dtype):
    """uint8이 아닌 영상은 히스토그램을 만들지 않고 거절한다."""
    with pytest.raises(TypeError, match="uint8"):
        roi_histogram(np.zeros((4, 4), dtype=dtype), {"x": 0, "y": 0, "w": 2, "h": 2})


def test_check_roi_small_numpy_integers_do_not_overflow():
    """np.uint8 같은 작은 정수는 x + w가 넘쳐도 범위 검사를 통과하지 못한다."""
    roi = {"x": np.uint8(200), "y": np.uint8(0), "w": np.uint8(100), "h": np.uint8(10)}
    with pytest.raises(ValueError, match="벗어났습니다"):
        check_roi(roi, 256, 256)


def test_check_roi_malformed_roi_is_logged(caplog):
    """깨진 ROI를 거절할 때 내부 기록(로그)을 남긴다."""
    with caplog.at_level("ERROR", logger="pacs.roi"):
        with pytest.raises(ValueError):
            check_roi({}, 10, 10)
    assert "잘못된 ROI" in caplog.text
