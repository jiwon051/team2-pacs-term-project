"""experiments/run_all.py 공통 틀과 CLAHE 실험이 계산·처리 규칙 7.3대로 계산하는지 확인한다."""

import csv

import cv2
import numpy as np
import pytest

from experiments import run_all
from pacs.config import (
    ALGO_CANNY,
    ALGO_CLAHE,
    ALGO_MEDIAN,
    EXPERIMENT_CANNY_PARAMS,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    PROCESSING_PARAMS,
)

LESION = {"x": 4, "y": 20, "w": 10, "h": 10}
OTHER = {"x": 50, "y": 20, "w": 10, "h": 10}


def _image():
    """음영 ROI 는 130, 반대편 ROI 는 90·110 이 번갈아(평균 100, 표준편차 10) 있는 64×64 영상."""
    image = np.full((64, 64), 60, dtype=np.uint8)
    image[20:30, 4:14] = 130
    image[20:30, 50:60] = 90
    image[20:30, 50:60:2] = 110
    return image


def _case(image=None):
    """실험 케이스 하나 (load_cases 가 만드는 모양)."""
    return {"case_id": "CXR-003", "label": LABEL_PNEUMONIA, "image": _image() if image is None else image,
            "lesion": LESION, "other": OTHER}


def test_parse_cases_reads_ids_and_normal_rois():
    """설명 줄·빈 줄은 건너뛰고, 정상 사진은 왼쪽·오른쪽 ROI 2개를 읽는다."""
    text = "# 설명\n\nCXR-003\nCXR-010 100,300,80,80 400,300,80,80  # 정상\n"
    assert run_all.parse_cases(text) == [
        {"case_id": "CXR-003", "rois": []},
        {"case_id": "CXR-010", "rois": [{"x": 100, "y": 300, "w": 80, "h": 80},
                                        {"x": 400, "y": 300, "w": 80, "h": 80}]},
    ]


def test_parse_cases_rejects_one_roi():
    """ROI 가 1개뿐인 줄은 거절한다."""
    with pytest.raises(ValueError):
        run_all.parse_cases("CXR-010 100,300,80,80")


def test_pneumonia_uses_largest_box_and_mirror():
    """폐렴: 가장 넓은 정답 박스(정수로 정리)가 음영 ROI, x' = W − x − w 가 반대편 ROI."""
    case = {"label": LABEL_PNEUMONIA, "width": 1024,
            "boxes": [{"x": 10, "y": 10, "w": 5, "h": 5}, {"x": 180.4, "y": 420.6, "w": 200, "h": 260}]}
    lesion, other = run_all.case_rois({"case_id": "CXR-003", "rois": []}, case)
    assert lesion == {"x": 180, "y": 421, "w": 200, "h": 260}
    assert other == {"x": 1024 - 180 - 200, "y": 421, "w": 200, "h": 260}


def test_normal_uses_cases_txt_rois():
    """정상: cases.txt 의 왼쪽 ROI 가 음영 자리, 오른쪽 ROI 가 반대편 자리. 없으면 거절."""
    left, right = {"x": 1, "y": 2, "w": 3, "h": 4}, {"x": 9, "y": 2, "w": 3, "h": 4}
    case = {"label": LABEL_NORMAL, "width": 64, "boxes": []}
    assert run_all.case_rois({"case_id": "CXR-010", "rois": [left, right]}, case) == (left, right)
    with pytest.raises(ValueError):
        run_all.case_rois({"case_id": "CXR-010", "rois": []}, case)


def test_cnr_formula():
    """|130 − 100| ÷ 10 = 3.00."""
    assert run_all.cnr(_image(), LESION, OTHER) == 3.0


def test_cnr_zero_std_is_dash():
    """반대편 표준편차가 0이면 계산하지 않고 표에 "—"."""
    image = _image()
    image[20:30, 50:60] = 100
    assert run_all.cnr(image, LESION, OTHER) is None
    assert run_all.show(None) == "—"


@pytest.mark.parametrize("value, places, expected", [(2.345, "0.01", 2.35), (2.335, "0.01", 2.34), (12.25, "0.1", 12.3)])
def test_round_half_up(value, places, expected):
    """0.5 는 올린다 (05 3.2)."""
    assert run_all.round_to(value, places) == expected


def test_clahe_rows_baseline_first_then_all_combos():
    """기준선 줄이 맨 앞(증가율 0.0), 그 뒤로 clip_limit 7 × tile 3 = 21 조합이 붙는다."""
    rows = run_all.clahe_rows([_case()])
    assert len(rows) == 1 + 21
    assert rows[0] == {"케이스 ID": "CXR-003", "판단": "폐렴 의심", "파라미터": "원본", "CNR": 3.0,
                       "CNR 증가율(%)": 0.0, "반대편 ROI 표준편차": 10.0}
    assert rows[1]["파라미터"] == "clip_limit=1.0, tile=4"


def test_clahe_row_matches_app_functions():
    """CLAHE 줄의 값은 앱과 같은 apply_processing·roi_stats 로 계산한 값이다."""
    image = np.random.default_rng(3).integers(0, 256, (64, 64), dtype=np.uint8)
    row = run_all.clahe_rows([_case(image)])[1 + 2 * 3]  # clip 2.0(세 번째) × tile 4(첫 번째)
    result = run_all.apply_processing(image, "clahe", {"clip_limit": 2.0, "tile": 4})
    base, value = run_all.cnr(image, LESION, OTHER), run_all.cnr(result, LESION, OTHER)
    assert row["파라미터"] == "clip_limit=2.0, tile=4"
    assert row["CNR"] == value
    assert row["CNR 증가율(%)"] == run_all.round_to((value - base) / base * 100, "0.1")
    assert row["반대편 ROI 표준편차"] == run_all.roi_stats(result, OTHER)["std"]


def test_clahe_grid_params_min_default_max():
    """대표 파라미터는 clip_limit 최소·기본·최대, tile 기본값."""
    clip, tile = PROCESSING_PARAMS["clahe"]["clip_limit"], PROCESSING_PARAMS["clahe"]["tile"]
    assert run_all.clahe_grid_params() == [
        {"clip_limit": clip["values"][0], "tile": tile["default"]},
        {"clip_limit": clip["default"], "tile": tile["default"]},
        {"clip_limit": clip["values"][-1], "tile": tile["default"]},
    ]


def test_run_saves_clahe_csv_and_grid_and_skips_empty(tmp_path, capsys, monkeypatch):
    """채운 CLAHE 만 CSV·그리드를 저장하고, 비어 있는 알고리즘은 건너뛴다."""
    # 다른 알고리즘 칸이 채워져도 이 테스트가 깨지지 않게 실험 표를 CLAHE + 빈 칸 하나로 고정한다
    monkeypatch.setattr(run_all, "EXPERIMENTS", {ALGO_CLAHE: run_all.EXPERIMENTS[ALGO_CLAHE], ALGO_MEDIAN: None})
    cases = [_case(), {**_case(), "case_id": "CXR-010", "label": LABEL_NORMAL}]
    assert run_all.run(cases, tmp_path) == ["clahe.csv", "clahe_grid.png"]
    with open(tmp_path / "clahe.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 + 2 * 21 and rows[1]["판단"] == "정상"
    grid = cv2.imread(str(tmp_path / "clahe_grid.png"))
    assert grid.shape[:2] == (2 * run_all.GRID_CELL, 4 * run_all.GRID_CELL)  # 2행 × (원본 + 대표 3)
    assert "건너뜁니다" in capsys.readouterr().out


def test_grid_text_is_ascii(tmp_path, monkeypatch):
    """cv2.putText 는 한글·"—"를 못 그리므로 그리드 글자는 ASCII 만 쓴다 (원본 → original, — → -)."""
    texts = []
    real = cv2.putText
    monkeypatch.setattr(run_all.cv2, "putText", lambda img, text, *a, **k: (texts.append(text), real(img, text, *a, **k))[1])
    flat = _image()
    flat[20:30, 50:60] = 100  # 반대편 표준편차 0 → CNR 없음
    run_all.write_grid(tmp_path / "g.png", [_case(flat)], "clahe", run_all.clahe_grid_params())
    assert texts[:2] == ["CXR-003 original", "CNR -"]
    assert all(t.isascii() for t in texts)


def test_cnr_uses_unrounded_stats():
    """평균·표준편차를 소수 첫째 자리로 반올림하지 않고 계산한 뒤 마지막에만 반올림한다."""
    image = _image()
    image[20:30, 4:14] = 133
    image[20:30, 50:60] = 90
    image[20:30, 50:60:3] = 117  # 반대편: 10열 중 4열이 117 → 평균 100.8, 표준편차 13.227… (반올림하면 13.2)
    pixels = image[20:30, 50:60].astype(float)
    exact = run_all.round_to(abs(133 - pixels.mean()) / pixels.std(), "0.01")
    assert run_all.cnr(image, LESION, OTHER) == exact == 2.43  # 반올림한 값으로는 32.2 / 13.2 = 2.44


# --- Median (A) ---
@pytest.mark.parametrize("height, width, count", [(4, 4, 12), (2, 2, 4), (1, 5, 5)])
def test_border_mask_counts_each_edge_pixel_once(height, width, count):
    """테두리 마스크는 안쪽 가장자리 1픽셀 줄이고, 모서리를 두 번 세지 않는다."""
    mask = run_all.border_mask(height, width)
    assert mask.shape == (height, width) and int(mask.sum()) == count


def test_edge_sobel_mean_on_step_edge():
    """왼쪽 0·오른쪽 100 계단에서 ROI (10, 10, 4, 4) 의 왼쪽 변 4픽셀만 gx = 4 × 100 = 400 → 1600 ÷ 12 = 133.33."""
    image = np.zeros((32, 32), dtype=np.uint8)
    image[:, 10:] = 100
    roi = {"x": 10, "y": 10, "w": 4, "h": 4}
    assert run_all.edge_sobel_mean(image, roi) == 133.33  # 네 변을 이어 붙여 모서리를 두 번 세면 2400 ÷ 16 = 150.0
    # ROI 만 잘라 계산하면 잘린 영상에 계단이 없어 0 이 되므로, 영상 전체에서 계산했는지도 확인된다
    assert run_all.edge_sobel_mean(image[10:14, 10:14].copy(), {"x": 0, "y": 0, "w": 4, "h": 4}) == 0.0


def test_median_rows_baseline_first_then_kernels():
    """기준선 줄이 맨 앞, 그 뒤로 kernel 3·5·7 줄이 붙고 열은 공통 열 + Median 보조 지표 2개."""
    rows = run_all.median_rows([_case()])
    assert len(rows) == 1 + 3
    assert list(rows[0]) == ["케이스 ID", "판단", "파라미터", "CNR", "반대편 ROI 표준편차", "음영 ROI 테두리 Sobel 평균"]
    assert [r["파라미터"] for r in rows] == ["원본", "kernel=3", "kernel=5", "kernel=7"]
    assert rows[0]["CNR"] == 3.0 and rows[0]["반대편 ROI 표준편차"] == 10.0
    assert rows[0]["음영 ROI 테두리 Sobel 평균"] == run_all.edge_sobel_mean(_image(), LESION)  # 기준선도 원본으로 계산


def test_median_row_matches_app_functions():
    """Median 줄의 값은 앱과 같은 apply_processing·roi_stats 와 실험 함수로 계산한 값이다."""
    image = np.random.default_rng(5).integers(0, 256, (64, 64), dtype=np.uint8)
    row = run_all.median_rows([_case(image)])[2]  # kernel 5 (두 번째)
    result = run_all.apply_processing(image, "median", {"kernel": 5})
    assert row["파라미터"] == "kernel=5"
    assert row["CNR"] == run_all.show(run_all.cnr(result, LESION, OTHER))
    assert row["반대편 ROI 표준편차"] == run_all.roi_stats(result, OTHER)["std"]
    assert row["음영 ROI 테두리 Sobel 평균"] == run_all.edge_sobel_mean(result, LESION)


def test_median_grid_params_all_kernels():
    """대표 파라미터는 kernel 값 전부 (05 7.3)."""
    assert run_all.median_grid_params() == [{"kernel": 3}, {"kernel": 5}, {"kernel": 7}]


def test_run_saves_median_csv_and_grid(tmp_path, monkeypatch):
    """Median 칸은 median.csv (기준선 + 영상 × 3줄) 와 2행 × (원본 + 대표 3) 그리드를 저장한다."""
    monkeypatch.setattr(run_all, "EXPERIMENTS", {ALGO_MEDIAN: run_all.EXPERIMENTS[ALGO_MEDIAN]})
    cases = [_case(), {**_case(), "case_id": "CXR-010", "label": LABEL_NORMAL}]
    assert run_all.run(cases, tmp_path) == ["median.csv", "median_grid.png"]
    with open(tmp_path / "median.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 + 2 * 3 and rows[1]["판단"] == "정상"
    grid = cv2.imread(str(tmp_path / "median_grid.png"))
    assert grid.shape[:2] == (2 * run_all.GRID_CELL, 4 * run_all.GRID_CELL)


# --- Otsu (B) ---
def test_otsu_rows_baseline_first_then_blurs():
    """기준선 줄 뒤에 blur 4줄."""
    rows = run_all.otsu_rows([_case()])
    assert len(rows) == 1 + 4
    assert rows[0] == {"케이스 ID": "CXR-003", "판단": "폐렴 의심", "파라미터": "원본", "CNR": 3.0,
                       "Otsu 임계값": "—", "255 픽셀 비율(%)": "—", "음영 ROI 255 비율(%)": "—"}
    assert [r["파라미터"] for r in rows[1:]] == ["blur=0", "blur=3", "blur=5", "blur=7"]


def test_otsu_blur0_values():
    """blur 0 값 확인."""
    row = run_all.otsu_rows([_case()])[1]
    assert 60 <= row["Otsu 임계값"] < 90
    assert row["음영 ROI 255 비율(%)"] == 100.0
    assert row["255 픽셀 비율(%)"] == run_all.round_to(200 / 4096 * 100, "0.1")


def test_otsu_row_matches_app_functions():
    """앱 처리 결과와 같은지."""
    image = np.random.default_rng(5).integers(0, 256, (64, 64), dtype=np.uint8)
    row = run_all.otsu_rows([_case(image)])[1 + 2]  # blur 5
    result = run_all.apply_processing(image, "otsu", {"blur": 5})
    threshold = row["Otsu 임계값"]
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    assert np.array_equal(result == 255, blurred > threshold)
    assert row["CNR"] == run_all.show(run_all.cnr(result, LESION, OTHER))
    assert row["255 픽셀 비율(%)"] == run_all.round_to(np.mean(result == 255) * 100, "0.1")
    lesion = result[20:30, 4:14]
    assert row["음영 ROI 255 비율(%)"] == run_all.round_to(np.mean(lesion == 255) * 100, "0.1")


def test_otsu_grid_params():
    """그리드 파라미터는 blur 0·3·7."""
    assert run_all.otsu_grid_params() == [{"blur": 0}, {"blur": 3}, {"blur": 7}]


def test_run_saves_otsu_csv_and_grid(tmp_path):
    """Otsu CSV·그리드 저장."""
    cases = [_case(), {**_case(), "case_id": "CXR-010", "label": LABEL_NORMAL}]
    saved = run_all.run(cases, tmp_path)
    assert "otsu.csv" in saved and "otsu_grid.png" in saved
    with open(tmp_path / "otsu.csv", encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == 2 + 2 * 4
    grid = cv2.imread(str(tmp_path / "otsu_grid.png"))
    assert grid.shape[:2] == (2 * run_all.GRID_CELL, 4 * run_all.GRID_CELL)


# --- Canny (C) ---
def test_canny_combos_nine_combinations():
    """EXPERIMENT_CANNY_PARAMS 의 (low, high) 3쌍 × sigma 3개 = 9조합을 만든다."""
    combos = run_all.canny_combos()
    assert len(combos) == 9
    assert combos[0] == {"low": 25, "high": 75, "sigma": 0.0}
    assert combos[-1] == {"low": 100, "high": 200, "sigma": 2.0}


def test_canny_rows_baseline_first_and_zero_other_density():
    """기준선 줄이 맨 앞(보조 지표는 모두 "—"), 그 뒤로 9조합 줄이 붙는다."""
    rows = run_all.canny_rows([_case()])
    assert len(rows) == 1 + 9
    assert list(rows[0]) == [
        "케이스 ID",
        "판단",
        "파라미터",
        "CNR",
        "영상 전체 에지 픽셀 비율(%)",
        "음영 ROI 에지 밀도 ÷ 반대편 ROI 에지 밀도",
    ]
    assert rows[0]["파라미터"] == "원본"
    assert rows[0]["CNR"] == 3.0
    assert rows[0]["영상 전체 에지 픽셀 비율(%)"] == "—"
    assert rows[0]["음영 ROI 에지 밀도 ÷ 반대편 ROI 에지 밀도"] == "—"
    assert rows[1]["파라미터"] == "low=25, high=75, sigma=0.0"


def test_canny_row_matches_app_functions():
    """Canny 줄의 값은 앱과 같은 apply_processing 과 보조 지표 규칙(05 7.3)으로 계산한 값이다."""
    image = np.random.default_rng(7).integers(0, 256, (64, 64), dtype=np.uint8)
    row = run_all.canny_rows([_case(image)])[1 + 4]  # (50, 150) × sigma 1.0 (다섯 번째 조합)
    params = {"low": 50, "high": 150, "sigma": 1.0}
    result = run_all.apply_processing(image, ALGO_CANNY, params)

    expected_total = run_all.white_ratio(result)
    lesion_edge = float(np.mean(result[LESION["y"]:LESION["y"] + LESION["h"], LESION["x"]:LESION["x"] + LESION["w"]] == 255))
    other_edge = float(np.mean(result[OTHER["y"]:OTHER["y"] + OTHER["h"], OTHER["x"]:OTHER["x"] + OTHER["w"]] == 255))
    expected_ratio = None if other_edge == 0 else run_all.round_to(lesion_edge / other_edge, "0.01")

    assert row["파라미터"] == "low=50, high=150, sigma=1.0"
    assert row["CNR"] == run_all.show(run_all.cnr(result, LESION, OTHER))
    assert row["영상 전체 에지 픽셀 비율(%)"] == expected_total
    assert row["음영 ROI 에지 밀도 ÷ 반대편 ROI 에지 밀도"] == run_all.show(expected_ratio)


def test_canny_grid_params_three_thresholds_with_default_sigma():
    """대표 파라미터는 (low, high) 3쌍과 sigma 기본값(1.0)이다 (05 7.3)."""
    sigma = PROCESSING_PARAMS[ALGO_CANNY]["sigma"]["default"]
    assert run_all.canny_grid_params() == [
        {"low": low, "high": high, "sigma": sigma} for low, high in EXPERIMENT_CANNY_PARAMS["thresholds"]
    ]


def test_run_saves_canny_csv_and_grid(tmp_path, monkeypatch):
    """Canny 칸은 canny.csv (기준선 + 영상 × 9줄) 와 2행 × (원본 + 대표 3) 그리드를 저장한다."""
    monkeypatch.setattr(run_all, "EXPERIMENTS", {ALGO_CANNY: run_all.EXPERIMENTS[ALGO_CANNY]})
    cases = [_case(), {**_case(), "case_id": "CXR-010", "label": LABEL_NORMAL}]
    assert run_all.run(cases, tmp_path) == ["canny.csv", "canny_grid.png"]
    with open(tmp_path / "canny.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 + 2 * 9 and rows[1]["판단"] == "정상"
    grid = cv2.imread(str(tmp_path / "canny_grid.png"))
    assert grid.shape[:2] == (2 * run_all.GRID_CELL, 4 * run_all.GRID_CELL)
