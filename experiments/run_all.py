"""알고리즘 비교 실험 (계산·처리 규칙 7.3).

experiments/cases.txt 의 고정 6장에 네 알고리즘을 같은 기준으로 적용해
알고리즘마다 experiments/results/{알고리즘}.csv 와 {알고리즘}_grid.png 를 만든다.
수치는 앱과 같은 pacs/processing.py·pacs/roi.py 함수로 계산한다.

공통 틀과 CLAHE 는 D, Median 은 A, Otsu 는 B, Canny 는 C 가 채운다 (역할 분담 2장).
채울 자리는 맨 아래 EXPERIMENTS 표에 있다.

실행 (저장소 맨 위에서)
    python experiments/run_all.py                         보기용 영상은 PACS_DATA_DIR 에서 읽는다
    python experiments/run_all.py /home/ubuntu/pacs_data  다른 영상 폴더를 쓸 때
"""
from __future__ import annotations

import argparse
import csv
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pacs import config, db, storage  # noqa: E402
from pacs.config import (  # noqa: E402
    ALGO_CANNY,
    ALGO_CLAHE,
    ALGO_MEDIAN,
    ALGO_OTSU,
    ALGORITHM_NAMES,
    EXPERIMENT_CANNY_PARAMS,
    EXPERIMENT_SOBEL_KSIZE,
    LABEL_NAMES,
    LABEL_PNEUMONIA,
    OVERLAY_ROI,
    PROCESSING_PARAMS,
    ROLE_INSTRUCTOR,
)
from pacs.processing import apply_processing  # noqa: E402
from pacs.roi import _roi_pixels, box_from_points, roi_stats  # noqa: E402

# 데이터 함수를 부를 때 쓰는 사용자. 거절 기록에 스크립트 이름이 남는다
SCRIPT_USER = {"uid": "run_all", "role": ROLE_INSTRUCTOR}
NO_VALUE = "—"  # 표준편차가 0이라 나눌 수 없을 때 (05 7.3)
BASELINE = "원본"
# 그리드 글자는 cv2.putText 가 한글·"—"를 못 그려서 ASCII 로 쓴다
GRID_BASELINE = "original"
GRID_NO_VALUE = "-"
GRID_CELL = 256  # 그리드 한 칸 크기(px). 결과 그림에만 쓰는 값


# ---------------------------------------------------------------------------
# 공통 틀 (D)
# ---------------------------------------------------------------------------
def round_to(value: float, places: str) -> float:
    """0.5에서 올려 places("0.01", "0.1") 자리로 맞춘다 (05 3.2, Python round() 쓰지 않음)."""
    return float(Decimal(repr(float(value))).quantize(Decimal(places), rounding=ROUND_HALF_UP))


def _parse_box(text: str) -> dict:
    """"x,y,w,h" 글자를 ROI {x, y, w, h} 로 바꾼다."""
    x, y, w, h = (int(v) for v in text.split(","))
    return {"x": x, "y": y, "w": w, "h": h}


def parse_cases(text: str) -> list[dict]:
    """cases.txt 를 읽어 [{case_id, rois}] 로 만든다. rois 는 정상 사진의 [왼쪽 ROI, 오른쪽 ROI] 또는 빈 목록."""
    cases = []
    for line in text.splitlines():
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        rois = [_parse_box(p) for p in parts[1:]]
        if len(rois) not in (0, 2):
            raise ValueError(f"cases.txt 줄에 ROI는 0개 또는 2개여야 합니다: {line!r}")
        cases.append({"case_id": parts[0], "rois": rois})
    return cases


def to_roi(box: dict) -> dict:
    """정답 박스를 05 3.3대로 정수 ROI 로 바꾼다."""
    return box_from_points([box["x"], box["x"] + box["w"]], [box["y"], box["y"] + box["h"]])


def largest_box(boxes: list[dict]) -> dict:
    """정답 박스가 여러 개면 넓이가 가장 큰 박스를 고른다."""
    return max(boxes, key=lambda b: b["w"] * b["h"])


def mirror_roi(roi: dict, width: int) -> dict:
    """ROI 를 좌우로 뒤집은 반대편 ROI: x' = W − x − w, y·w·h 그대로."""
    return {**roi, "x": width - roi["x"] - roi["w"]}


def case_rois(entry: dict, case: dict) -> tuple[dict, dict]:
    """(음영 ROI, 반대편 ROI) 를 정한다. 폐렴은 가장 큰 정답 박스와 그 반대편, 정상은 cases.txt 의 ROI 2개."""
    if case["label"] == LABEL_PNEUMONIA:
        lesion = to_roi(largest_box(case["boxes"]))
        return lesion, mirror_roi(lesion, case["width"])
    if not entry["rois"]:
        raise ValueError(f"정상 사진은 cases.txt 에 ROI 2개를 적어야 합니다: {entry['case_id']}")
    left, right = entry["rois"]
    return left, right


def load_cases(cases_file: Path, data_dir: Optional[Path] = None) -> list[dict]:
    """cases.txt 의 케이스마다 정답과 보기용 영상을 읽어 [{case_id, label, image, lesion, other}] 로 만든다. data_dir 가 없으면 PACS_DATA_DIR."""
    loaded = []
    for entry in parse_cases(cases_file.read_text(encoding="utf-8")):
        case = db.get_experiment_case(SCRIPT_USER, entry["case_id"])
        lesion, other = case_rois(entry, case)
        loaded.append({
            "case_id": entry["case_id"],
            "label": case["label"],
            "image": storage.load_gray_image(case["view_path"], data_dir),
            "lesion": lesion,
            "other": other,
        })
    return loaded


def cnr(image: np.ndarray, lesion: dict, other: dict) -> Optional[float]:
    """CNR = |음영 평균 − 반대편 평균| ÷ 반대편 표준편차 (소수 둘째 자리). 표준편차가 0이면 None."""
    # 표시용으로 반올림한 roi_stats 대신 ROI 픽셀로 바로 계산하고 마지막에만 반올림한다
    a = _roi_pixels(image, lesion).astype(np.float64)
    b = _roi_pixels(image, other).astype(np.float64)
    if b.std() == 0:
        return None
    return round_to(abs(a.mean() - b.mean()) / b.std(), "0.01")


def show(value) -> object:
    """None 을 표에 "—" 로 적는다."""
    return NO_VALUE if value is None else value


def params_text(params: Optional[dict]) -> str:
    """파라미터를 "clip_limit=2.0, tile=8" 글자로 바꾼다. 없으면 "원본"."""
    return ", ".join(f"{k}={v}" for k, v in params.items()) if params else BASELINE


def base_row(case: dict, params: Optional[dict], value: Optional[float]) -> dict:
    """모든 CSV 에 들어가는 앞 열 (케이스 ID, 판단, 파라미터, CNR)."""
    return {
        "케이스 ID": case["case_id"],
        "판단": LABEL_NAMES[case["label"]],
        "파라미터": params_text(params),
        "CNR": show(value),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    """줄 목록을 CSV 로 저장한다. 엑셀에서 한글이 깨지지 않게 BOM 을 붙인다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cell(image: np.ndarray, lesion: dict, other: dict, title: str) -> np.ndarray:
    """그리드 한 칸: 영상을 줄이고 음영·반대편 ROI 와 파라미터·CNR 글자를 그린다."""
    height, width = image.shape[:2]
    sx, sy = GRID_CELL / width, GRID_CELL / height
    cell = cv2.cvtColor(cv2.resize(image, (GRID_CELL, GRID_CELL), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    color = tuple(int(OVERLAY_ROI["color"][i:i + 2], 16) for i in (5, 3, 1))  # "#RRGGBB" -> BGR
    for roi in (lesion, other):
        p0 = (int(roi["x"] * sx), int(roi["y"] * sy))
        p1 = (int((roi["x"] + roi["w"]) * sx), int((roi["y"] + roi["h"]) * sy))
        cv2.rectangle(cell, p0, p1, color, OVERLAY_ROI["width"])
    value = cnr(image, lesion, other)
    for i, text in enumerate((title, f"CNR {GRID_NO_VALUE if value is None else value}")):
        cv2.putText(cell, text, (4, 16 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return cell


def write_grid(path: Path, cases: list[dict], algorithm: str, grid_params: list[dict]) -> None:
    """영상(행) × 원본·대표 파라미터(열) 전후 비교 그리드 PNG 를 저장한다."""
    rows = []
    for case in cases:
        cells = [_cell(case["image"], case["lesion"], case["other"], f"{case['case_id']} {GRID_BASELINE}")]
        for params in grid_params:
            result = apply_processing(case["image"], algorithm, params)
            cells.append(_cell(result, case["lesion"], case["other"], params_text(params)))
        rows.append(np.hstack(cells))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise RuntimeError(f"그리드 PNG 를 저장하지 못했습니다: {path}")


def combos(algorithm: str) -> list[dict]:
    """config 의 값 목록으로 파라미터 조합을 모두 만든다 (값 목록이 있는 알고리즘만)."""
    result = [{}]
    for key, spec in PROCESSING_PARAMS[algorithm].items():
        result = [{**r, key: v} for r in result for v in spec["values"]]
    return result


# ---------------------------------------------------------------------------
# CLAHE (D)
# ---------------------------------------------------------------------------
def clahe_rows(cases: list[dict]) -> list[dict]:
    """CLAHE clip_limit × tile 조합마다 CNR, 기준선 대비 CNR 증가율(%), 반대편 ROI 표준편차를 낸다."""
    def row(case, params, image, baseline):
        """한 줄: 공통 열 + CLAHE 보조 지표."""
        value = cnr(image, case["lesion"], case["other"])
        gain = None if value is None or not baseline else round_to((value - baseline) / baseline * 100, "0.1")
        return {**base_row(case, params, value), "CNR 증가율(%)": show(gain),
                "반대편 ROI 표준편차": roi_stats(image, case["other"])["std"]}

    baselines = {c["case_id"]: cnr(c["image"], c["lesion"], c["other"]) for c in cases}
    rows = [row(c, None, c["image"], baselines[c["case_id"]]) for c in cases]  # 기준선을 첫 줄에 (05 7.3)
    for params in combos(ALGO_CLAHE):
        for c in cases:
            rows.append(row(c, params, apply_processing(c["image"], ALGO_CLAHE, params), baselines[c["case_id"]]))
    return rows


def clahe_grid_params() -> list[dict]:
    """그리드 대표 파라미터: clip_limit 최소·기본·최대, tile 은 기본값."""
    clip, tile = PROCESSING_PARAMS[ALGO_CLAHE]["clip_limit"], PROCESSING_PARAMS[ALGO_CLAHE]["tile"]
    return [{"clip_limit": v, "tile": tile["default"]} for v in (clip["values"][0], clip["default"], clip["values"][-1])]


# ---------------------------------------------------------------------------
# Median (A)
# ---------------------------------------------------------------------------
def border_mask(height: int, width: int) -> np.ndarray:
    """ROI 크기의 마스크에서 안쪽 가장자리 1픽셀 줄(네 변)만 True 로 둔다. 모서리는 한 번만 센다."""
    mask = np.ones((height, width), dtype=bool)
    mask[1:-1, 1:-1] = False
    return mask


def edge_sobel_mean(image: np.ndarray, roi: dict) -> float:
    """영상 전체의 Sobel 기울기 크기 √(gx²+gy²)를 ROI 테두리 픽셀에서 평균한다 (소수 둘째 자리, 05 7.3)."""
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=EXPERIMENT_SOBEL_KSIZE)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=EXPERIMENT_SOBEL_KSIZE)
    magnitude = _roi_pixels(np.hypot(gx, gy), roi)  # ROI 만 잘라 계산하면 테두리 값이 달라져서 전체에서 계산한 뒤 자른다
    return round_to(magnitude[border_mask(*magnitude.shape)].mean(), "0.01")


def median_rows(cases: list[dict]) -> list[dict]:
    """Median kernel 마다 CNR, 반대편 ROI 표준편차, 음영 ROI 테두리 Sobel 평균을 낸다."""
    def row(case, params, image):
        """한 줄: 공통 열 + Median 보조 지표."""
        return {**base_row(case, params, cnr(image, case["lesion"], case["other"])),
                "반대편 ROI 표준편차": roi_stats(image, case["other"])["std"],
                "음영 ROI 테두리 Sobel 평균": edge_sobel_mean(image, case["lesion"])}

    rows = [row(c, None, c["image"]) for c in cases]  # 기준선을 첫 줄에 (05 7.3)
    for params in combos(ALGO_MEDIAN):
        for c in cases:
            rows.append(row(c, params, apply_processing(c["image"], ALGO_MEDIAN, params)))
    return rows


def median_grid_params() -> list[dict]:
    """그리드 대표 파라미터: kernel 값 전부 (3·5·7)."""
    return [{"kernel": v} for v in PROCESSING_PARAMS[ALGO_MEDIAN]["kernel"]["values"]]


# ---------------------------------------------------------------------------
# Otsu (B)
# ---------------------------------------------------------------------------
def otsu_threshold(image: np.ndarray, blur: int) -> float:
    """Otsu 임계값."""
    src = cv2.GaussianBlur(image, (blur, blur), 0) if blur > 0 else image
    threshold, _ = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return threshold


def white_ratio(pixels: np.ndarray) -> float:
    """255 픽셀 비율(%)."""
    return round_to(np.mean(pixels == 255) * 100, "0.1")


def otsu_rows(cases: list[dict]) -> list[dict]:
    """Otsu blur 별 CSV 줄."""
    rows = []
    for c in cases:  # 기준선
        rows.append({**base_row(c, None, cnr(c["image"], c["lesion"], c["other"])),
                     "Otsu 임계값": NO_VALUE, "255 픽셀 비율(%)": NO_VALUE, "음영 ROI 255 비율(%)": NO_VALUE})
    for params in combos(ALGO_OTSU):
        for c in cases:
            result = apply_processing(c["image"], ALGO_OTSU, params)
            rows.append({**base_row(c, params, cnr(result, c["lesion"], c["other"])),
                         "Otsu 임계값": otsu_threshold(c["image"], params["blur"]),
                         "255 픽셀 비율(%)": white_ratio(result),
                         "음영 ROI 255 비율(%)": white_ratio(_roi_pixels(result, c["lesion"]))})
    return rows


def otsu_grid_params() -> list[dict]:
    """그리드 파라미터: blur 0·3·7."""
    values = PROCESSING_PARAMS[ALGO_OTSU]["blur"]["values"]
    return [{"blur": v} for v in (values[0], values[1], values[-1])]


# ---------------------------------------------------------------------------
# Canny (C)
# ---------------------------------------------------------------------------
def canny_combos() -> list[dict]:
    """EXPERIMENT_CANNY_PARAMS 의 (low, high) × sigma 9조합을 만든다."""
    return [
        {"low": low, "high": high, "sigma": sigma}
        for low, high in EXPERIMENT_CANNY_PARAMS["thresholds"]
        for sigma in EXPERIMENT_CANNY_PARAMS["sigmas"]
    ]


def canny_rows(cases: list[dict]) -> list[dict]:
    """Canny (low, high) × sigma 조합마다 CNR, 영상 전체 에지 픽셀 비율(%), 음영/반대편 ROI 에지 밀도 비를 낸다."""
    def row(case, params, image):
        """한 줄: 공통 열 + Canny 보조 지표 (기준선 원본은 "—")."""
        if params is None:
            total_ratio = None
            density_ratio = None
        else:
            total_ratio = white_ratio(image)
            lesion_density = float(np.mean(_roi_pixels(image, case["lesion"]) == 255))
            other_density = float(np.mean(_roi_pixels(image, case["other"]) == 255))
            density_ratio = None if other_density == 0 else round_to(lesion_density / other_density, "0.01")
        return {
            **base_row(case, params, cnr(image, case["lesion"], case["other"])),
            "영상 전체 에지 픽셀 비율(%)": show(total_ratio),
            "음영 ROI 에지 밀도 ÷ 반대편 ROI 에지 밀도": show(density_ratio),
        }

    rows = [row(c, None, c["image"]) for c in cases]  # 기준선을 첫 줄에 (05 7.3)
    for params in canny_combos():
        for c in cases:
            rows.append(row(c, params, apply_processing(c["image"], ALGO_CANNY, params)))
    return rows


def canny_grid_params() -> list[dict]:
    """그리드 대표 파라미터: (low, high) 3쌍과 sigma 기본값(1.0)."""
    sigma = PROCESSING_PARAMS[ALGO_CANNY]["sigma"]["default"]
    return [{"low": low, "high": high, "sigma": sigma} for low, high in EXPERIMENT_CANNY_PARAMS["thresholds"]]


# ---------------------------------------------------------------------------
# 알고리즘별 실험 표: (CSV 줄 만들기, 그리드 대표 파라미터). None 은 담당자가 채울 자리
#   CSV 줄은 base_row(case, params, cnr값) 에 05 7.3 보조 지표 열을 더해 만든다. 기준선 줄을 먼저 둔다
# ---------------------------------------------------------------------------
Experiment = tuple[Callable[[list[dict]], list[dict]], Callable[[], list[dict]]]
EXPERIMENTS: dict[str, Optional[Experiment]] = {
    ALGO_CLAHE: (clahe_rows, clahe_grid_params),  # D
    ALGO_MEDIAN: (median_rows, median_grid_params),  # A
    ALGO_OTSU: (otsu_rows, otsu_grid_params),  # B
    ALGO_CANNY: (canny_rows, canny_grid_params),  # C
}


def run(cases: list[dict], results_dir: Path) -> list[str]:
    """채워진 알고리즘마다 CSV 와 그리드를 저장하고, 저장한 파일 이름 목록을 돌려준다."""
    saved = []
    for algorithm, experiment in EXPERIMENTS.items():
        if experiment is None:
            print(f"{ALGORITHM_NAMES[algorithm]}: 아직 채우지 않아 건너뜁니다")
            continue
        make_rows, grid_params = experiment
        write_csv(results_dir / f"{algorithm}.csv", make_rows(cases))
        write_grid(results_dir / f"{algorithm}_grid.png", cases, algorithm, grid_params())
        saved += [f"{algorithm}.csv", f"{algorithm}_grid.png"]
    return saved


def main() -> None:
    """명령줄에서 영상 폴더를 받아 실험을 실행한다."""
    parser = argparse.ArgumentParser(description="알고리즘 비교 실험 (계산·처리 규칙 7.3)")
    parser.add_argument("data_dir", type=Path, nargs="?", help="보기용 영상이 있는 폴더. 없으면 PACS_DATA_DIR")
    args = parser.parse_args()
    cases = load_cases(REPO / config.EXPERIMENT_CASES_FILE, args.data_dir)
    for name in run(cases, REPO / config.EXPERIMENT_RESULTS_DIR):
        print(f"저장: {name}")


if __name__ == "__main__":
    main()
