"""report.py 테스트: 제출할 때 만드는 판독 리포트 값."""
import numpy as np
import pytest

from pacs.processing import apply_processing
from pacs.report import (
    ai_summary,
    compare_rows,
    make_attempt,
    make_roi_stats,
    score_text,
    score_zones_text,
    zone_names,
)
from pacs.roi import roi_stats

ASSIGNMENT = {"id": "CXR-007_sA", "case_id": "CXR-007", "student_uid": "sA", "status": "in_review"}
ANSWER = {"label": "pneumonia", "zones": ["RM", "LM"]}
ROI = {"x": 10, "y": 10, "w": 20, "h": 20}
CLAHE = {"algorithm": "clahe", "params": {"clip_limit": 2.0, "tile": 8}}


def image():
    """값이 고르지 않은 64×64 8비트 영상."""
    return (np.arange(64 * 64) % 251).astype(np.uint8).reshape(64, 64)


# ROI 통계
def test_no_roi_gives_empty_stats():
    assert make_roi_stats(image(), {}) == {}
    assert make_roi_stats(image(), {"roi": {}, "roi_source": CLAHE}) == {}


def test_roi_without_source_uses_view_image():
    img = image()
    assert make_roi_stats(img, {"roi": ROI}) == roi_stats(img, ROI)


def test_roi_with_source_uses_processed_image():
    """ROI를 그릴 때 처리가 있었으면 그 처리 결과에서 잰다."""
    img = image()
    expected = roi_stats(apply_processing(img, CLAHE["algorithm"], CLAHE["params"]), ROI)
    assert make_roi_stats(img, {"roi": ROI, "roi_source": CLAHE}) == expected
    assert expected != roi_stats(img, ROI)


def test_roi_out_of_range_is_rejected():
    with pytest.raises(ValueError, match="ROI가 영상 범위를 벗어났습니다."):
        make_roi_stats(image(), {"roi": {"x": 50, "y": 0, "w": 20, "h": 10}})


# 판독 리포트 내용
def test_make_attempt_fields():
    draft = {"label": "pneumonia", "zones": ["LL", "RL"], "memo": "아래쪽이 뿌옇다",
             "processing": [CLAHE], "roi": ROI, "roi_source": CLAHE, "saved_at": "x"}
    stats = {"mean": 112.4, "std": 21.7}
    attempt = make_attempt(ASSIGNMENT, draft, ANSWER, stats)
    assert attempt == {
        "assignment_id": "CXR-007_sA",
        "case_id": "CXR-007",
        "student_uid": "sA",
        "attempt_no": 1,
        "label": "pneumonia",
        "zones": ["RL", "LL"],
        "memo": "아래쪽이 뿌옇다",
        "processing": [CLAHE],
        "roi": ROI,
        "roi_source": CLAHE,
        "roi_stats": stats,
        # 05 17장 예: 학생 RL·LL / 정답 RM·LM
        "score": {"label_ok": True, "hit": [], "miss": ["RM", "LM"], "over": ["RL", "LL"], "perfect": False},
        "is_mock": False,
    }


def test_make_attempt_normal_case():
    """05 17장 예: 학생 normal·RU / 정답 normal·없음 → 판단 정답, 과잉 RU."""
    attempt = make_attempt(ASSIGNMENT, {"label": "normal", "zones": ["RU"]}, {"label": "normal", "zones": []}, None)
    assert attempt["score"] == {"label_ok": True, "hit": [], "miss": [], "over": ["RU"], "perfect": False}
    assert (attempt["memo"], attempt["processing"], attempt["roi"], attempt["roi_source"], attempt["roi_stats"]) == (
        "", [], {}, {}, {})


def test_make_attempt_drops_source_without_roi():
    """ROI가 없으면 기준 처리도 빈 값으로 둔다."""
    attempt = make_attempt(ASSIGNMENT, {"label": "normal", "roi_source": CLAHE}, {"label": "normal"}, {})
    assert attempt["roi_source"] == {}


# 리포트 화면 글자
SCORE = {"label_ok": True, "hit": ["RM"], "miss": ["LM"], "over": [], "perfect": False}
AI = {"status": "done", "ai_label": "pneumonia", "threshold": 0.3, "zones": ["RM", "LM"],
      "boxes": [{"conf": 0.72}, {"conf": 0.41}, {"conf": 0.9 - 0.65}]}


def test_score_text():
    """06 10.2 예."""
    assert score_text(SCORE) == "판단 ○ · 적중 1 · 누락 1 · 과잉 0 · 완전 정답 ×"
    assert score_zones_text(SCORE) == "적중 우중 · 누락 좌중"


def test_zone_names_sorted():
    assert zone_names(["LM", "RM"]) == "우중, 좌중"
    assert zone_names([]) == "—"


def test_ai_summary():
    """임계값 이상 박스 중 최고 확신도."""
    assert ai_summary(AI) == "폐렴 의심 (확신도 0.72)"
    assert ai_summary({**AI, "ai_label": "normal", "zones": [], "boxes": [{"conf": 0.2}]}) == "정상"
    assert ai_summary({**AI, "status": "failed"}) == "AI 결과 없음"
    assert ai_summary(None) == "AI 결과 없음"


def test_compare_rows():
    """06 10.2 3열 비교 예."""
    attempt = {"label": "pneumonia", "zones": ["RM"]}
    answer = {"label": "pneumonia", "zones": ["RM", "LM"],
              "explanation": "정답: 폐렴 의심 · 음영 위치: 우중, 좌중 구역 (RSNA 판독자 라벨 기준)"}
    rows = compare_rows(attempt, AI, answer)
    assert [list(r.values()) for r in rows] == [
        ["판단", "폐렴 의심", "폐렴 의심 (확신도 0.72)", "폐렴 의심"],
        ["구역", "우중", "우중, 좌중", "우중, 좌중"],
        ["해설", "—", "—", "정답: 폐렴 의심 · 음영 위치: 우중, 좌중 구역 (RSNA 판독자 라벨 기준)"],
    ]
    assert compare_rows(attempt, None, answer)[1]["AI 판독 (참고)"] == "—"
