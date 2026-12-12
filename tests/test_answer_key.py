"""S-08 정답 확정·수정·조회(confirm_answer_key, update_answer_key, get_answer_key) 테스트."""

from __future__ import annotations

import pytest

import pacs.db as db
from pacs.config import (
    ASSIGNED,
    CASE_PENDING_ANSWER,
    CASE_READY,
    GRADED,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    ROLE_INSTRUCTOR,
    ROLE_STUDENT,
)
from pacs.status import InvalidState, PermissionDenied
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
def student():
    return {"uid": "uid_stuA", "role": ROLE_STUDENT, "name": "실습생A"}


def _seed_case(fake, case_id: str = "CXR-001", status: str = CASE_PENDING_ANSWER, width: int = 1024, height: int = 1024):
    put(
        fake,
        db.CASES,
        case_id,
        {
            "source_id": "rsna-001",
            "view_position": "PA",
            "width": width,
            "height": height,
            "status": status,
        },
    )


def test_confirm_answer_key_pneumonia_success(fake_db, instructor):
    """정답 대기 케이스에 폐렴 의심 정답을 확정하면 구역·해설·잠금 상태와 접수 전환·이력이 한 트랜잭션으로 저장된다."""
    _seed_case(fake_db, "CXR-001", status=CASE_PENDING_ANSWER)

    res = db.confirm_answer_key(
        instructor,
        "CXR-001",
        LABEL_PNEUMONIA,
        boxes=[{"x": 180.5, "y": 420, "w": 200, "h": 260, "source": "AI 1"}],
        ai_draft_used=True,
        ai_boxes_edited=1,
    )

    assert res["id"] == "CXR-001"
    assert res["label"] == LABEL_PNEUMONIA
    assert res["boxes"] == [{"x": 181, "y": 420, "w": 200, "h": 260}]
    assert res["zones"] == ["RM"]
    assert res["explanation"] == "정답: 폐렴 의심 · 음영 위치: 우중 구역 (RSNA 판독자 라벨 기준)"
    assert res["ai_draft_used"] is True
    assert res["ai_boxes_edited"] == 1
    assert res["locked"] is False
    assert res["history"] == []

    case_doc = fake_db.collection(db.CASES).document("CXR-001").get().to_dict()
    assert case_doc["status"] == CASE_READY

    answer_doc = fake_db.collection(db.ANSWER_KEYS).document("CXR-001").get().to_dict()
    assert answer_doc["zones"] == ["RM"]
    assert answer_doc["locked"] is False

    histories = [d.to_dict() for d in fake_db.collection(db.STATUS_HISTORY).stream()]
    assert len(histories) == 1
    assert histories[0]["from_status"] == CASE_PENDING_ANSWER
    assert histories[0]["to_status"] == CASE_READY


def test_confirm_answer_key_normal_clears_boxes(fake_db, instructor):
    """정상 판단으로 확정하면 박스와 구역은 빈 목록이 되고 AI 미사용 시 ai_boxes_edited 는 0으로 저장된다."""
    _seed_case(fake_db, "CXR-002", status=CASE_PENDING_ANSWER)

    res = db.confirm_answer_key(
        instructor,
        "CXR-002",
        LABEL_NORMAL,
        boxes=[{"x": 100, "y": 100, "w": 50, "h": 50}],
        ai_draft_used=False,
        ai_boxes_edited=3,
    )

    assert res["label"] == LABEL_NORMAL
    assert res["boxes"] == []
    assert res["zones"] == []
    assert res["explanation"] == "정답: 정상 (RSNA 판독자 라벨 기준)"
    assert res["ai_draft_used"] is False
    assert res["ai_boxes_edited"] == 0


def test_confirm_answer_key_rejects_pneumonia_without_boxes(fake_db, instructor):
    """폐렴 의심인데 박스가 0개면 거절하고 케이스는 정답 대기로 남는다 (05 17장 예시 표)."""
    _seed_case(fake_db, "CXR-003", status=CASE_PENDING_ANSWER)

    with pytest.raises(ValueError, match="폐렴 의심이면 박스를 1개 이상 입력해 주세요."):
        db.confirm_answer_key(instructor, "CXR-003", LABEL_PNEUMONIA, boxes=[])

    case_doc = fake_db.collection(db.CASES).document("CXR-003").get().to_dict()
    assert case_doc["status"] == CASE_PENDING_ANSWER
    assert not fake_db.collection(db.ANSWER_KEYS).document("CXR-003").get().exists


def test_confirm_answer_key_validation_and_permissions(fake_db, instructor, student):
    """범위 초과 박스, 이미 접수된 케이스, 없는 케이스, 실습생 호출을 모두 거절한다."""
    _seed_case(fake_db, "CXR-004", status=CASE_PENDING_ANSWER, width=1024, height=1024)

    with pytest.raises(ValueError):
        db.confirm_answer_key(
            instructor,
            "CXR-004",
            LABEL_PNEUMONIA,
            boxes=[{"x": 900, "y": 100, "w": 200, "h": 50}],
        )

    with pytest.raises(PermissionDenied):
        db.confirm_answer_key(student, "CXR-004", LABEL_NORMAL)

    with pytest.raises(InvalidState):
        db.confirm_answer_key(instructor, "CXR-999", LABEL_NORMAL)

    db.confirm_answer_key(instructor, "CXR-004", LABEL_NORMAL)
    with pytest.raises(InvalidState):
        db.confirm_answer_key(instructor, "CXR-004", LABEL_NORMAL)


def test_update_answer_key_unlocked_recomputes_and_records_history(fake_db, instructor):
    """접수 상태이고 locked=False 면 정답을 수정할 수 있으며, 구역·해설을 재계산하고 이전 내용을 history 에 백업한다 (05 15·17장)."""
    _seed_case(fake_db, "CXR-005", status=CASE_PENDING_ANSWER)
    db.confirm_answer_key(
        instructor,
        "CXR-005",
        LABEL_PNEUMONIA,
        boxes=[{"x": 180, "y": 420, "w": 200, "h": 260}],
        ai_draft_used=True,
        ai_boxes_edited=1,
    )
    history_count_before = len(list(fake_db.collection(db.STATUS_HISTORY).stream()))

    updated = db.update_answer_key(
        instructor,
        "CXR-005",
        LABEL_PNEUMONIA,
        boxes=[
            {"x": 180, "y": 420, "w": 200, "h": 260},  # RM
            {"x": 600, "y": 750, "w": 200, "h": 200},  # LL
        ],
    )

    assert updated["zones"] == ["RM", "LL"]
    assert updated["explanation"] == "정답: 폐렴 의심 · 음영 위치: 우중, 좌하 구역 (RSNA 판독자 라벨 기준)"
    assert updated["ai_draft_used"] is True
    assert updated["ai_boxes_edited"] == 1
    assert len(updated["history"]) == 1
    assert updated["history"][0]["zones"] == ["RM"]
    assert updated["history"][0]["explanation"] == "정답: 폐렴 의심 · 음영 위치: 우중 구역 (RSNA 판독자 라벨 기준)"

    # 상태 변경이 아니므로 status_history 는 늘어나지 않는다 (03 12장)
    history_count_after = len(list(fake_db.collection(db.STATUS_HISTORY).stream()))
    assert history_count_after == history_count_before


def test_update_answer_key_blocked_when_locked(fake_db, instructor):
    """제출된 답안이 있어 answer_keys.locked=True 가 되면 정답 수정을 거절하고 기존 정답을 보존한다 (05 17장)."""
    _seed_case(fake_db, "CXR-006", status=CASE_PENDING_ANSWER)
    db.confirm_answer_key(instructor, "CXR-006", LABEL_NORMAL)
    fake_db.store[db.ANSWER_KEYS]["CXR-006"]["locked"] = True

    with pytest.raises(InvalidState, match="제출된 답안이 있어 정답을 고칠 수 없습니다."):
        db.update_answer_key(
            instructor,
            "CXR-006",
            LABEL_PNEUMONIA,
            boxes=[{"x": 180, "y": 420, "w": 200, "h": 260}],
        )

    saved = fake_db.collection(db.ANSWER_KEYS).document("CXR-006").get().to_dict()
    assert saved["label"] == LABEL_NORMAL
    assert saved["boxes"] == []
    assert saved["history"] == []


def test_get_answer_key_role_visibility(fake_db, instructor, student):
    """지도자는 history 포함 전체 정답을 보고, 실습생은 채점 완료 후 history 없이 조회한다."""
    _seed_case(fake_db, "CXR-007", status=CASE_PENDING_ANSWER)
    db.confirm_answer_key(instructor, "CXR-007", LABEL_NORMAL)
    db.update_answer_key(
        instructor,
        "CXR-007",
        LABEL_PNEUMONIA,
        boxes=[{"x": 180, "y": 420, "w": 200, "h": 260}],
    )

    inst_view = db.get_answer_key(instructor, "CXR-007")
    assert inst_view is not None
    assert len(inst_view["history"]) == 1

    put(
        fake_db,
        db.ASSIGNMENTS,
        "CXR-007_uid_stuA",
        {
            "case_id": "CXR-007",
            "student_uid": "uid_stuA",
            "status": ASSIGNED,
        },
    )
    with pytest.raises(InvalidState):
        db.get_answer_key(student, "CXR-007", assignment_id="CXR-007_uid_stuA")

    fake_db.store[db.ASSIGNMENTS]["CXR-007_uid_stuA"]["status"] = GRADED
    stu_view = db.get_answer_key(student, "CXR-007", assignment_id="CXR-007_uid_stuA")
    assert stu_view is not None
    assert stu_view["label"] == LABEL_PNEUMONIA
    assert "history" not in stu_view