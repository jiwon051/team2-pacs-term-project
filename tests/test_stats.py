"""정답률 계산·결과 표 줄 테스트 (계산·처리 규칙 6장·17장, 화면 명세서 7.11)."""

import pytest

from pacs import stats
from pacs.config import ASSIGNED, CANCELLED, FEEDBACK_DONE, GRADED, LABEL_NORMAL, LABEL_PNEUMONIA


def attempt(case_id, uid="sA", label_ok=True, hit=(), miss=(), attempt_no=1, is_mock=False):
    """판독 리포트 하나 (배정 ID = 케이스ID_uid)."""
    return {
        "id": f"{case_id}_{uid}_{attempt_no}",
        "assignment_id": f"{case_id}_{uid}",
        "case_id": case_id,
        "student_uid": uid,
        "attempt_no": attempt_no,
        "score": {"label_ok": label_ok, "hit": list(hit), "miss": list(miss)},
        "is_mock": is_mock,
    }


def assignment(case_id, uid="sA", status=GRADED):
    """배정 하나."""
    return {"id": f"{case_id}_{uid}", "case_id": case_id, "student_uid": uid, "status": status}


# ---------------------------------------------------------------------------
# 계산·처리 규칙 17장 예시
# ---------------------------------------------------------------------------
def test_label_rate_example():
    """제출 3개 중 label_ok 2개 → 66.7% (2/3)."""
    attempts = [attempt("CXR-001"), attempt("CXR-002"), attempt("CXR-003", label_ok=False)]
    assert stats.format_rate(*stats.label_counts(attempts)) == "66.7% (2/3)"


def test_normal_only_example():
    """정상 사진만 3개 제출, 모두 맞힘 → 판단 정답률 100.0% (3/3), 구역 적중률 —."""
    attempts = [attempt("CXR-001"), attempt("CXR-002"), attempt("CXR-003")]
    assert stats.format_rate(*stats.label_counts(attempts)) == "100.0% (3/3)"
    assert stats.format_rate(*stats.zone_counts(attempts)) == "—"


def test_no_submission_shows_dash_for_both():
    """제출이 하나도 없으면 둘 다 — (계산·처리 규칙 6.2)."""
    assert stats.format_rate(*stats.label_counts([])) == "—"
    assert stats.format_rate(*stats.zone_counts([])) == "—"


# ---------------------------------------------------------------------------
# 계산
# ---------------------------------------------------------------------------
def test_zone_rate_is_hits_over_answer_zones():
    """구역 적중률 = 적중 칸 합 ÷ (적중 + 누락) 칸 합. 정상 정답 케이스는 분모에 들어가지 않는다."""
    attempts = [
        attempt("CXR-001", hit=["RM"], miss=["LM"]),     # 정답 2칸 중 1칸
        attempt("CXR-002", hit=["RL", "LL"]),            # 정답 2칸 중 2칸
        attempt("CXR-003", label_ok=False),              # 정답 정상 (정답 칸 0)
    ]
    assert stats.zone_counts(attempts) == (3, 4)
    assert stats.format_rate(3, 4) == "75.0% (3/4)"


@pytest.mark.parametrize(
    ("num", "den", "text"),
    [
        (1, 8, "12.5% (1/8)"),       # 소수 둘째 자리가 없는 값은 그대로
        (1, 16, "6.3% (1/16)"),      # 6.25 → 0.5에서 올림 (기본 round()면 6.2)
        (5, 16, "31.3% (5/16)"),     # 31.25 → 31.3
        (1, 3, "33.3% (1/3)"),
        (0, 4, "0.0% (0/4)"),
        (4, 4, "100.0% (4/4)"),
    ],
)
def test_format_rate_rounds_half_up(num, den, text):
    """퍼센트는 소수 첫째 자리에서 0.5 올림으로 쓴다 (계산·처리 규칙 3.2·6.2)."""
    assert stats.format_rate(num, den) == text


def test_only_first_attempt_of_active_assignment_counts():
    """첫 제출만 세고, 취소된 배정의 리포트는 세지 않는다 (계산·처리 규칙 6.1)."""
    assignments = [assignment("CXR-001"), assignment("CXR-002", status=CANCELLED)]
    attempts = [
        attempt("CXR-001", label_ok=False),
        attempt("CXR-001", attempt_no=2),   # 재풀이: 세지 않음
        attempt("CXR-002"),                 # 취소된 배정: 세지 않음
    ]
    counted = stats.counted_attempts(attempts, assignments)
    assert [t["id"] for t in counted] == ["CXR-001_sA_1"]


def test_count_mock():
    """모의 판독 리포트(is_mock = 참)만 센다."""
    attempts = [attempt("CXR-001", is_mock=True), attempt("CXR-002"), attempt("CXR-003", is_mock=True)]
    assert stats.count_mock(attempts) == 2


# ---------------------------------------------------------------------------
# 결과 표 줄 (화면 명세서 7.11)
# ---------------------------------------------------------------------------
STUDENTS = [{"id": "sB", "name": "실습생B"}, {"id": "sA", "name": "실습생A"}, {"id": "sC", "name": "실습생C"}]


def test_student_rows_progress_and_rates():
    """진행은 제출 수 / 배정 수(취소 제외), 정답률은 첫 제출만. 이름순, 배정이 없는 학생도 나온다."""
    assignments = [
        assignment("CXR-001", "sA"),
        assignment("CXR-002", "sA", FEEDBACK_DONE),
        assignment("CXR-003", "sA", ASSIGNED),       # 아직 제출 안 함
        assignment("CXR-004", "sA", CANCELLED),      # 진행에서 빠짐
        assignment("CXR-001", "sB"),
    ]
    attempts = [
        attempt("CXR-001", "sA", hit=["RM"], miss=["LM"]),
        attempt("CXR-002", "sA", label_ok=False),
        attempt("CXR-001", "sB", label_ok=False, miss=["RM"]),
    ]
    rows = stats.student_rows(STUDENTS, assignments, attempts)
    assert rows == [
        {"student": "실습생A", "progress": "2 / 3", "label_rate": "50.0% (1/2)", "zone_rate": "50.0% (1/2)"},
        {"student": "실습생B", "progress": "1 / 1", "label_rate": "0.0% (0/1)", "zone_rate": "0.0% (0/1)"},
        {"student": "실습생C", "progress": "0 / 0", "label_rate": "—", "zone_rate": "—"},
    ]


def test_student_progress_ignores_resubmission():
    """재풀이 리포트가 있어도 제출 수는 배정 하나로 센다."""
    assignments = [assignment("CXR-001", "sA")]
    attempts = [attempt("CXR-001", "sA"), attempt("CXR-001", "sA", attempt_no=2)]
    row = stats.student_rows([{"id": "sA", "name": "실습생A"}], assignments, attempts)[0]
    assert row["progress"] == "1 / 1"
    assert row["label_rate"] == "100.0% (1/1)"


def test_case_rows_rate_per_case():
    """케이스별 정답률 = 맞힌 학생 수 ÷ 제출한 학생 수. 케이스 ID순, 제출이 없으면 —."""
    answers = [
        {"id": "CXR-002", "label": LABEL_NORMAL},
        {"id": "CXR-001", "label": LABEL_PNEUMONIA},
    ]
    assignments = [assignment("CXR-001", uid) for uid in ("sA", "sB", "sC")]
    attempts = [attempt("CXR-001", "sA"), attempt("CXR-001", "sB"), attempt("CXR-001", "sC", label_ok=False)]
    assert stats.case_rows(answers, assignments, attempts) == [
        {"case_id": "CXR-001", "answer_label": "폐렴 의심", "case_rate": "66.7% (2/3)"},
        {"case_id": "CXR-002", "answer_label": "정상", "case_rate": "—"},
    ]
