# ai_results 저장·조회 데이터 함수 테스트 (02 1.10, 05 11.2·14장, 03 7·12장)
from datetime import datetime, timezone

import pytest

import pacs.db as db
from pacs.config import (
    AI_DONE,
    AI_FAILED,
    ASSIGNED,
    CASE_PENDING_ANSWER,
    CASE_READY,
    FEEDBACK_DONE,
    GRADED,
    IN_REVIEW,
)
from pacs.status import InvalidState, PermissionDenied
from tests.test_db import FakeDB, fake_transactional, put

TEACHER = {"uid": "t1", "name": "지도자", "role": "instructor"}
STU_A = {"uid": "sA", "name": "실습생A", "role": "student"}
STU_B = {"uid": "sB", "name": "실습생B", "role": "student"}

FIELDS = {"model", "version", "source", "input_size", "threshold", "boxes", "zones",
          "ai_label", "status", "error", "inference_ms", "run_at", "history"}


@pytest.fixture
def fake(monkeypatch):
    """메모리 안의 가짜 Firestore로 바꿔 끼운다."""
    f = FakeDB()
    monkeypatch.setattr(db, "_db", f)
    monkeypatch.setattr(db, "_transactional", fake_transactional)
    return f


def result(conf=0.8, status=AI_DONE, error=""):
    """run_inference 가 돌려주는 모양의 결과를 만든다."""
    boxes = [{"x": 10, "y": 20, "w": 30, "h": 40, "conf": conf}] if status == AI_DONE else []
    return {
        "model": "m", "version": "v1", "source": "repo", "input_size": 1024, "threshold": 0.1,
        "boxes": boxes, "zones": ["RM"] if boxes else [], "ai_label": "pneumonia" if boxes else "normal",
        "status": status, "error": error, "inference_ms": 123,
        "run_at": datetime(2026, 12, 10, tzinfo=timezone.utc), "extra": "버림",
    }


def stored(fake, case_id="CXR-031"):
    """저장된 ai_results 문서를 돌려준다."""
    return fake.store[db.AI_RESULTS][case_id]


# ---------------------------------------------------------------------------
# 저장
# ---------------------------------------------------------------------------
def test_first_save_keeps_spec_fields_and_server_time(fake):
    """처음 저장하면 02 1.10 필드만 들어가고 run_at 은 서버 시각, history 는 빈 목록이다."""
    put(fake, db.CASES, "CXR-031", {"status": CASE_PENDING_ANSWER})
    db.save_ai_result(TEACHER, "CXR-031", result())
    doc = stored(fake)
    assert set(doc) == FIELDS
    assert doc["run_at"] is db.SERVER_TIME
    assert doc["history"] == []
    assert doc["boxes"] == [{"x": 10, "y": 20, "w": 30, "h": 40, "conf": 0.8}]
    assert db.STATUS_HISTORY not in fake.store


def test_failed_result_is_saved(fake):
    """실패 결과도 상태·이유와 빈 박스 그대로 저장한다 (05 14장)."""
    put(fake, db.CASES, "CXR-031", {"status": CASE_PENDING_ANSWER})
    db.save_ai_result(TEACHER, "CXR-031", result(status=AI_FAILED, error="모델 파일 없음"))
    doc = stored(fake)
    assert (doc["status"], doc["error"], doc["boxes"]) == (AI_FAILED, "모델 파일 없음", [])


def test_rerun_moves_old_result_to_history(fake):
    """다시 실행하면 이전 결과 전체가 history 에 쌓이고, 쌓인 항목에는 history 가 없다."""
    put(fake, db.CASES, "CXR-031", {"status": CASE_PENDING_ANSWER})
    db.save_ai_result(TEACHER, "CXR-031", result(conf=0.5))
    db.save_ai_result(TEACHER, "CXR-031", result(conf=0.6))
    db.save_ai_result(TEACHER, "CXR-031", result(conf=0.7))
    doc = stored(fake)
    assert doc["boxes"][0]["conf"] == 0.7
    assert [h["boxes"][0]["conf"] for h in doc["history"]] == [0.5, 0.6]
    assert all("history" not in h and "id" not in h for h in doc["history"])
    assert set(doc["history"][0]) == FIELDS - {"history"}
    assert db.STATUS_HISTORY not in fake.store


def test_save_on_ready_case_is_rejected(fake):
    """접수 케이스에는 AI 다시 실행을 할 수 없다 (03 4장)."""
    put(fake, db.CASES, "CXR-007", {"status": CASE_READY})
    with pytest.raises(InvalidState) as e:
        db.save_ai_result(TEACHER, "CXR-007", result())
    assert e.value.message == "현재 상태(접수)에서는 할 수 없는 작업입니다."
    assert db.AI_RESULTS not in fake.store


def test_save_missing_case_is_rejected(fake):
    with pytest.raises(InvalidState) as e:
        db.save_ai_result(TEACHER, "CXR-999", result())
    assert e.value.message == "항목을 찾을 수 없습니다."


def test_student_cannot_save(fake):
    put(fake, db.CASES, "CXR-031", {"status": CASE_PENDING_ANSWER})
    with pytest.raises(PermissionDenied):
        db.save_ai_result(STU_A, "CXR-031", result())
    assert db.AI_RESULTS not in fake.store


# ---------------------------------------------------------------------------
# 조회
# ---------------------------------------------------------------------------
def seed_saved(fake, assignment_status):
    """저장된 AI 결과(history 1개)와 실습생A 배정을 넣는다."""
    put(fake, db.AI_RESULTS, "CXR-007", {"status": AI_DONE, "boxes": [], "history": [{"status": AI_FAILED}]})
    put(fake, db.ASSIGNMENTS, "CXR-007_sA", {"case_id": "CXR-007", "student_uid": "sA", "status": assignment_status})


def test_instructor_gets_result_with_history(fake):
    seed_saved(fake, ASSIGNED)
    doc = db.get_ai_result(TEACHER, "CXR-007")
    assert doc["id"] == "CXR-007"
    assert doc["history"] == [{"status": AI_FAILED}]


def test_missing_result_returns_none(fake):
    assert db.get_ai_result(TEACHER, "CXR-999") is None


@pytest.mark.parametrize("status", [GRADED, FEEDBACK_DONE])
def test_student_gets_latest_after_submit(fake, status):
    """채점 완료·피드백 완료면 실습생도 최신 결과를 받고, history 는 빠진다."""
    seed_saved(fake, status)
    doc = db.get_ai_result(STU_A, "CXR-007", "CXR-007_sA")
    assert doc["status"] == AI_DONE
    assert "history" not in doc


@pytest.mark.parametrize("status", [ASSIGNED, IN_REVIEW])
def test_student_cannot_see_before_submit(fake, status):
    seed_saved(fake, status)
    with pytest.raises(InvalidState):
        db.get_ai_result(STU_A, "CXR-007", "CXR-007_sA")


def test_student_rejected_for_other_assignment_or_case(fake):
    seed_saved(fake, GRADED)
    put(fake, db.AI_RESULTS, "CXR-008", {"status": AI_DONE})
    with pytest.raises(PermissionDenied):
        db.get_ai_result(STU_B, "CXR-007", "CXR-007_sA")  # 다른 학생 배정
    with pytest.raises(PermissionDenied):
        db.get_ai_result(STU_A, "CXR-008", "CXR-007_sA")  # 배정과 다른 케이스
    with pytest.raises(PermissionDenied):
        db.get_ai_result(STU_A, "CXR-007")  # 배정 ID 없음


# ---------------------------------------------------------------------------
# 임계값 실험용 조회·다시 계산 (05 12장)
# ---------------------------------------------------------------------------
RM_BOX = {"x": 180, "y": 420, "w": 200, "h": 260}  # 05 17장: RM 칸 안


def seed_experiment(fake):
    """성공 결과 1개(확신도 0.45·0.25·0.10), 실패 결과 1개, 케이스 없는 결과 1개를 넣는다."""
    for cid, src in (("CXR-001", "P1"), ("CXR-002", "P2")):
        put(fake, db.CASES, cid, {"status": CASE_READY, "source_id": src, "width": 1024, "height": 1024})
    boxes = [dict(RM_BOX, conf=c) for c in (0.45, 0.25, 0.10)]
    put(fake, db.AI_RESULTS, "CXR-001", {"status": AI_DONE, "boxes": boxes, "threshold": 0.1,
                                         "zones": ["RM"], "ai_label": "pneumonia", "history": [{"old": 1}]})
    put(fake, db.AI_RESULTS, "CXR-002", {"status": AI_FAILED, "boxes": [], "threshold": 0.1,
                                         "zones": [], "ai_label": "normal"})
    put(fake, db.AI_RESULTS, "CXR-099", {"status": AI_DONE, "boxes": [], "threshold": 0.1})
    return boxes


def test_list_for_experiment_joins_case_info(fake):
    boxes = seed_experiment(fake)
    rows = db.list_ai_results_for_experiment(TEACHER)
    assert rows == [
        {"case_id": "CXR-001", "source_id": "P1", "width": 1024, "height": 1024, "status": AI_DONE, "boxes": boxes},
        {"case_id": "CXR-002", "source_id": "P2", "width": 1024, "height": 1024, "status": AI_FAILED, "boxes": []},
    ]


def test_recalc_updates_done_results_only(fake):
    """임계값 0.5로 다시 계산하면 박스 0개 → normal. 박스·history 는 그대로, 실패 결과는 건너뛴다."""
    boxes = seed_experiment(fake)
    assert db.recalc_ai_threshold(TEACHER, 0.5) == 1
    doc = stored(fake, "CXR-001")
    assert (doc["threshold"], doc["zones"], doc["ai_label"]) == (0.5, [], "normal")
    assert doc["boxes"] == boxes and doc["history"] == [{"old": 1}]
    assert stored(fake, "CXR-002")["threshold"] == 0.1
    assert db.STATUS_HISTORY not in fake.store


def test_recalc_threshold_02_example(fake):
    """05 17장: 확신도 [0.45, 0.25, 0.10], 임계값 0.2 → 박스 2개, pneumonia."""
    seed_experiment(fake)
    db.recalc_ai_threshold(TEACHER, 0.2)
    doc = stored(fake, "CXR-001")
    assert (doc["threshold"], doc["zones"], doc["ai_label"]) == (0.2, ["RM"], "pneumonia")


def test_student_cannot_use_experiment_functions(fake):
    seed_experiment(fake)
    with pytest.raises(PermissionDenied):
        db.list_ai_results_for_experiment(STU_A)
    with pytest.raises(PermissionDenied):
        db.recalc_ai_threshold(STU_A, 0.5)
    assert stored(fake, "CXR-001")["threshold"] == 0.1
