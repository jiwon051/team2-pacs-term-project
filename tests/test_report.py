"""report.py 테스트: 제출할 때 만드는 판독 리포트 값."""
import numpy as np
import pytest

from pacs.processing import apply_processing
from pacs.report import make_attempt, make_roi_stats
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
