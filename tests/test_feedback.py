"""S-09 피드백 대기 목록 및 S-04 피드백 코멘트 저장·수정·조회 테스트."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

import pacs.db as db
from pacs.config import (
    ASSIGNED,
    FEEDBACK_DONE,
    GRADED,
    IN_REVIEW,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    ROLE_INSTRUCTOR,
    ROLE_STUDENT,
)
from pacs.status import MSG_EMPTY_COMMENT, InvalidState, PermissionDenied
from tests.test_db import FakeDB, fake_transactional, put


@pytest.fixture
def fake_db(monkeypatch):
    """가짜 Firestore와 트랜잭션 래퍼를 연결한다."""
    fake = FakeDB()
    monkeypatch.setattr(db, "_db", fake)
    monkeypatch.setattr(db, "_transactional", fake_transactional)
    return fake


@pytest.fixture
def instructor():
    return {"uid": "uid_inst1", "role": ROLE_INSTRUCTOR, "name": "지도자1"}


@pytest.fixture
def student_a():
    return {"uid": "uid_stuA", "role": ROLE_STUDENT, "name": "실습생A"}


@pytest.fixture
def student_b():
    return {"uid": "uid_stuB", "role": ROLE_STUDENT, "name": "실습생B"}


def _seed_assignment(
    fake,
    assignment_id: str = "CXR-001_uid_stuA",
    case_id: str = "CXR-001",
    student_uid: str = "uid_stuA",
    status: str = GRADED,
):
    put(
        fake,
        db.ASSIGNMENTS,
        assignment_id,
        {
            "case_id": case_id,
            "student_uid": student_uid,
            "status": status,
        },
    )


def test_save_feedback_first_creates_doc_and_transitions_to_feedback_done(fake_db, instructor):
    """채점 완료 배정에 코멘트를 처음 저장하면 feedback 문서 생성과 피드백 완료 전환·이력이 함께 기록된다."""
    _seed_assignment(fake_db, "CXR-001_uid_stuA", status=GRADED)

    res = db.save_feedback(instructor, "CXR-001_uid_stuA", "  우중폐야 음영 위치를 정확히 찾았습니다.  ")

    assert res["id"] == "CXR-001_uid_stuA"
    assert res["comment"] == "우중폐야 음영 위치를 정확히 찾았습니다."
    assert res["author"] == "uid_inst1"
    assert res["history"] == []

    assignment_doc = fake_db.collection(db.ASSIGNMENTS).document("CXR-001_uid_stuA").get().to_dict()
    assert assignment_doc["status"] == FEEDBACK_DONE

    histories = [d.to_dict() for d in fake_db.collection(db.STATUS_HISTORY).stream()]
    assert len(histories) == 1
    assert histories[0]["from_status"] == GRADED
    assert histories[0]["to_status"] == FEEDBACK_DONE


def test_save_feedback_edit_backs_up_history_without_status_history(fake_db, instructor):
    """피드백 완료 상태에서 코멘트를 수정하면 이전 코멘트를 history 에 백업하고 status_history 는 늘리지 않는다."""
    _seed_assignment(fake_db, "CXR-002_uid_stuA", case_id="CXR-002", status=GRADED)
    db.save_feedback(instructor, "CXR-002_uid_stuA", "첫 번째 코멘트")
    history_count_before = len(list(fake_db.collection(db.STATUS_HISTORY).stream()))

    updated = db.save_feedback(instructor, "CXR-002_uid_stuA", "수정된 두 번째 코멘트")

    assert updated["comment"] == "수정된 두 번째 코멘트"
    assert len(updated["history"]) == 1
    assert updated["history"][0]["comment"] == "첫 번째 코멘트"
    assert "at" in updated["history"][0]

    history_count_after = len(list(fake_db.collection(db.STATUS_HISTORY).stream()))
    assert history_count_after == history_count_before


def test_save_feedback_validation_and_permissions(fake_db, instructor, student_a):
    """빈 문자열·공백 코멘트, 채점 전 상태, 없는 배정, 실습생 호출을 모두 거절한다."""
    _seed_assignment(fake_db, "CXR-003_uid_stuA", case_id="CXR-003", status=GRADED)
    _seed_assignment(fake_db, "CXR-004_uid_stuA", case_id="CXR-004", status=IN_REVIEW)

    with pytest.raises(ValueError, match=MSG_EMPTY_COMMENT):
        db.save_feedback(instructor, "CXR-003_uid_stuA", "   ")

    with pytest.raises(InvalidState):
        db.save_feedback(instructor, "CXR-004_uid_stuA", "아직 제출 전입니다.")

    with pytest.raises(InvalidState):
        db.save_feedback(instructor, "CXR-999_uid_stuA", "없는 배정입니다.")

    with pytest.raises(PermissionDenied):
        db.save_feedback(student_a, "CXR-003_uid_stuA", "실습생은 저장 불가")


def test_get_feedback_role_visibility_and_ownership(fake_db, instructor, student_a, student_b):
    """지도자는 수정 이력 포함 전체를 보고, 본인 실습생은 피드백 완료 후 이력 없이 조회하며, 타인은 거절된다."""
    _seed_assignment(fake_db, "CXR-005_uid_stuA", case_id="CXR-005", status=GRADED)

    assert db.get_feedback(student_a, "CXR-005_uid_stuA") is None

    db.save_feedback(instructor, "CXR-005_uid_stuA", "초안 피드백")
    db.save_feedback(instructor, "CXR-005_uid_stuA", "최종 피드백")

    inst_view = db.get_feedback(instructor, "CXR-005_uid_stuA")
    assert inst_view is not None
    assert inst_view["comment"] == "최종 피드백"
    assert len(inst_view["history"]) == 1

    stu_view = db.get_feedback(student_a, "CXR-005_uid_stuA")
    assert stu_view is not None
    assert stu_view["comment"] == "최종 피드백"
    assert "history" not in stu_view

    with pytest.raises(PermissionDenied):
        db.get_feedback(student_b, "CXR-005_uid_stuA")


def test_list_feedback_pending_filters_and_sorts_latest_first(fake_db, instructor, student_a):
    """S-09 피드백 대기 목록은 채점 완료 배정만 제출 시각 최신순으로 반환한다."""
    put(fake_db, db.USERS, "uid_stuA", {"role": ROLE_STUDENT, "name": "실습생A"})
    put(fake_db, db.USERS, "uid_stuB", {"role": ROLE_STUDENT, "name": "실습생B"})

    t_older = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    t_newer = datetime(2026, 12, 12, 14, 30, tzinfo=timezone.utc)

    _seed_assignment(fake_db, "CXR-001_uid_stuA", "CXR-001", "uid_stuA", status=GRADED)
    _seed_assignment(fake_db, "CXR-002_uid_stuB", "CXR-002", "uid_stuB", status=GRADED)
    _seed_assignment(fake_db, "CXR-003_uid_stuA", "CXR-003", "uid_stuA", status=ASSIGNED)
    _seed_assignment(fake_db, "CXR-004_uid_stuA", "CXR-004", "uid_stuA", status=FEEDBACK_DONE)

    put(
        fake_db,
        db.ATTEMPTS,
        "att_1",
        {
            "assignment_id": "CXR-001_uid_stuA",
            "attempt_no": 1,
            "label": LABEL_PNEUMONIA,
            "submitted_at": t_older,
            "is_mock": False,
            "score": {"label_ok": True, "perfect": False},
        },
    )
    put(
        fake_db,
        db.ATTEMPTS,
        "att_2",
        {
            "assignment_id": "CXR-002_uid_stuB",
            "attempt_no": 1,
            "label": LABEL_NORMAL,
            "submitted_at": t_newer,
            "is_mock": True,
            "score": {"label_ok": True, "perfect": True},
        },
    )
    put(
        fake_db,
        db.ATTEMPTS,
        "att_4",
        {
            "assignment_id": "CXR-004_uid_stuA",
            "attempt_no": 1,
            "label": LABEL_NORMAL,
            "submitted_at": t_newer,
            "is_mock": False,
            "score": {"label_ok": False, "perfect": False},
        },
    )

    rows = db.list_feedback_pending(instructor)
    assert [r["assignment_id"] for r in rows] == ["CXR-002_uid_stuB", "CXR-001_uid_stuA"]
    assert rows[0]["student_name"] == "실습생B"
    assert rows[0]["perfect"] is True
    assert rows[0]["is_mock"] is True
    assert rows[1]["student_name"] == "실습생A"
    assert rows[1]["label_ok"] is True
    assert rows[1]["perfect"] is False

    with pytest.raises(PermissionDenied):
        db.list_feedback_pending(student_a)


def test_list_feedback_done_sorts_by_commented_at_latest_first(fake_db, instructor):
    """S-10 완료 업무 목록은 피드백 완료 배정만 코멘트 시각 최신순으로 반환한다."""
    put(fake_db, db.USERS, "uid_stuA", {"role": ROLE_STUDENT, "name": "실습생A"})

    t_sub = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)
    t_fb1 = datetime(2026, 12, 12, 11, 0, tzinfo=timezone.utc)
    t_fb2 = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)

    _seed_assignment(fake_db, "CXR-001_uid_stuA", "CXR-001", "uid_stuA", status=FEEDBACK_DONE)
    _seed_assignment(fake_db, "CXR-002_uid_stuA", "CXR-002", "uid_stuA", status=FEEDBACK_DONE)
    _seed_assignment(fake_db, "CXR-003_uid_stuA", "CXR-003", "uid_stuA", status=GRADED)

    for aid in ("CXR-001_uid_stuA", "CXR-002_uid_stuA", "CXR-003_uid_stuA"):
        put(
            fake_db,
            db.ATTEMPTS,
            f"att_{aid}",
            {
                "assignment_id": aid,
                "attempt_no": 1,
                "submitted_at": t_sub,
                "is_mock": False,
                "score": {"label_ok": True, "perfect": True},
            },
        )

    put(fake_db, db.FEEDBACK, "CXR-001_uid_stuA", {"comment": "이전 피드백", "created_at": t_fb1})
    put(fake_db, db.FEEDBACK, "CXR-002_uid_stuA", {"comment": "최신 피드백", "created_at": t_fb2})

    rows = db.list_feedback_done(instructor)
    assert [r["assignment_id"] for r in rows] == ["CXR-002_uid_stuA", "CXR-001_uid_stuA"]
    assert rows[0]["commented_at"] == t_fb2


def test_get_case_done_detail_returns_reports_and_logs(fake_db, instructor, student_a):
    """S-10 케이스별 상세 조회는 채점·피드백 완료 리포트와 전체 학생 처리 이력을 최신순으로 반환한다."""
    put(fake_db, db.CASES, "CXR-010", {"view_position": "PA", "status": "ready"})
    put(fake_db, db.USERS, "uid_stuA", {"role": ROLE_STUDENT, "name": "실습생A"})
    put(fake_db, db.USERS, "uid_stuB", {"role": ROLE_STUDENT, "name": "실습생B"})

    t_sub1 = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    t_sub2 = datetime(2026, 12, 12, 11, 0, tzinfo=timezone.utc)
    t_fb = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)

    _seed_assignment(fake_db, "CXR-010_uid_stuA", "CXR-010", "uid_stuA", status=FEEDBACK_DONE)
    _seed_assignment(fake_db, "CXR-010_uid_stuB", "CXR-010", "uid_stuB", status=GRADED)
    _seed_assignment(fake_db, "CXR-010_uid_stuC", "CXR-010", "uid_stuC", status=IN_REVIEW)

    put(
        fake_db,
        db.ATTEMPTS,
        "att_a",
        {
            "assignment_id": "CXR-010_uid_stuA",
            "case_id": "CXR-010",
            "attempt_no": 1,
            "label": LABEL_PNEUMONIA,
            "submitted_at": t_sub1,
            "is_mock": False,
            "score": {"label_ok": True, "perfect": True},
        },
    )
    put(
        fake_db,
        db.ATTEMPTS,
        "att_b",
        {
            "assignment_id": "CXR-010_uid_stuB",
            "case_id": "CXR-010",
            "attempt_no": 1,
            "label": LABEL_NORMAL,
            "submitted_at": t_sub2,
            "is_mock": True,
            "score": {"label_ok": False, "perfect": False},
        },
    )
    put(fake_db, db.FEEDBACK, "CXR-010_uid_stuA", {"comment": "잘했습니다.", "created_at": t_fb})

    put(
        fake_db,
        db.PROCESSING_LOGS,
        "log_1",
        {
            "case_id": "CXR-010",
            "created_by": "uid_stuA",
            "algorithm": "clahe",
            "params": {"clip_limit": 2.0, "tile": 8},
            "roi": {},
            "roi_stats": {},
            "result_path": "results/CXR-010_log_1.png",
            "created_at": t_sub1,
        },
    )
    put(
        fake_db,
        db.PROCESSING_LOGS,
        "log_2",
        {
            "case_id": "CXR-010",
            "created_by": "uid_stuB",
            "algorithm": "canny",
            "params": {"low": 50, "high": 150, "sigma": 1.0},
            "roi": {"x": 10, "y": 20, "w": 30, "h": 40},
            "roi_stats": {"mean": 100.5, "std": 12.3},
            "result_path": "results/CXR-010_log_2.png",
            "created_at": t_sub2,
        },
    )

    detail = db.get_case_done_detail(instructor, "CXR-010")
    assert [r["assignment_id"] for r in detail["reports"]] == ["CXR-010_uid_stuB", "CXR-010_uid_stuA"]
    assert [lg["id"] for lg in detail["processing_logs"]] == ["log_2", "log_1"]
    assert detail["processing_logs"][0]["student_name"] == "실습생B"

    with pytest.raises(InvalidState):
        db.get_case_done_detail(instructor, "CXR-999")

    with pytest.raises(PermissionDenied):
        db.get_case_done_detail(student_a, "CXR-010")
        
def test_instructor_done_format_params_order(monkeypatch):
    """Firestore 키 이름순으로 들어온 파라미터가 PROCESSING_PARAMS 표 순서로 정렬된다."""
    import ui.common
    from pacs import db

    monkeypatch.setattr(ui.common, "require_login", lambda *a, **kw: {"uid": "u1", "role": "instructor"})
    monkeypatch.setattr(db, "list_feedback_done", lambda *a, **kw: [])
    monkeypatch.setattr(db, "list_cases", lambda *a, **kw: {"rows": [], "pending_count": 0})

    from pages.instructor_done import _format_params

    assert _format_params({"tile": 8, "clip_limit": 2.0}, "clahe") == "clip_limit=2.0, tile=8"
    assert _format_params({"high": 150, "low": 50, "sigma": 1.0}, "canny") == "low=50, high=150, sigma=1.0"