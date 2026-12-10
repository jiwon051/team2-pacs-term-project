"""S-05 내 판독 기록 테스트: 데이터 함수(list_my_attempts) (실제 Firebase 연결 없음)."""

from datetime import datetime, timedelta, timezone

import pytest

import pacs.db as db
from pacs.config import FEEDBACK_DONE, GRADED, LABEL_NORMAL, LABEL_PNEUMONIA, ROLE_INSTRUCTOR, ROLE_STUDENT
from pacs.status import PermissionDenied

STU_A = {"uid": "sA", "name": "실습생A", "role": ROLE_STUDENT}
TEACHER = {"uid": "t1", "name": "지도자", "role": ROLE_INSTRUCTOR}
T0 = datetime(2026, 12, 9, 5, 0, tzinfo=timezone.utc)  # 한국 시간 14:00


def at(minutes: int) -> datetime:
    """기준 시각에서 minutes 분 뒤의 UTC 시각."""
    return T0 + timedelta(minutes=minutes)


# ---------------------------------------------------------------------------
# 가짜 Firestore (조건 하나 조회만)
# ---------------------------------------------------------------------------
class FakeSnap:
    """가짜 문서 스냅샷."""

    def __init__(self, doc_id, data):
        """문서 ID와 내용을 담는다."""
        self.id, self.exists, self._data = doc_id, data is not None, data

    def to_dict(self):
        """문서 내용을 dict로 돌려준다."""
        return dict(self._data)


class FakeQuery:
    """가짜 조회 결과."""

    def __init__(self, snaps):
        """조건에 맞는 스냅샷 목록을 담는다."""
        self.snaps = snaps

    def stream(self):
        """스냅샷을 하나씩 돌려준다."""
        return iter(self.snaps)


class FakeCollection:
    """가짜 컬렉션 (조건 하나 조회만)."""

    def __init__(self, docs):
        """{문서 ID: 내용}을 담는다."""
        self.docs = docs

    def where(self, filter):
        """field == value 조건 하나로 거른다."""
        assert filter.op_string == "=="
        return FakeQuery([FakeSnap(k, v) for k, v in self.docs.items() if v.get(filter.field_path) == filter.value])


class FakeDB:
    """가짜 Firestore 클라이언트."""

    def __init__(self):
        """컬렉션 이름별 문서 저장소를 만든다."""
        self.store = {}

    def collection(self, name):
        """이름에 맞는 가짜 컬렉션을 돌려준다."""
        return FakeCollection(self.store.setdefault(name, {}))


@pytest.fixture
def fake(monkeypatch):
    """db 모듈이 가짜 Firestore를 쓰게 바꿔 끼운다."""
    f = FakeDB()
    monkeypatch.setattr(db, "_db", f)
    return f


def put(fake, collection, doc_id, data):
    """가짜 Firestore에 문서 하나를 넣는다."""
    fake.store.setdefault(collection, {})[doc_id] = dict(data)


# ---------------------------------------------------------------------------
# 데이터 함수
# ---------------------------------------------------------------------------
def test_list_my_attempts_returns_only_mine_with_status(fake):
    """본인 판독 리포트만, 배정 상태를 붙여 돌려준다. 메모·ROI 같은 필드는 빠진다."""
    put(fake, db.ASSIGNMENTS, "CXR-001_sA", {"case_id": "CXR-001", "student_uid": "sA", "status": FEEDBACK_DONE})
    put(fake, db.ASSIGNMENTS, "CXR-001_sB", {"case_id": "CXR-001", "student_uid": "sB", "status": GRADED})
    put(fake, db.ATTEMPTS, "x1", {"assignment_id": "CXR-001_sA", "case_id": "CXR-001", "student_uid": "sA",
                                  "attempt_no": 1, "label": LABEL_PNEUMONIA, "score": {"perfect": True},
                                  "submitted_at": at(5), "is_mock": True, "memo": "메모", "roi": {"x": 1}})
    put(fake, db.ATTEMPTS, "x2", {"assignment_id": "CXR-001_sB", "case_id": "CXR-001", "student_uid": "sB",
                                  "attempt_no": 1, "label": LABEL_NORMAL, "score": {}, "submitted_at": at(6)})
    assert db.list_my_attempts(STU_A) == [{
        "id": "x1", "assignment_id": "CXR-001_sA", "case_id": "CXR-001", "attempt_no": 1,
        "label": LABEL_PNEUMONIA, "score": {"perfect": True}, "submitted_at": at(5), "is_mock": True,
        "status": FEEDBACK_DONE,
    }]


def test_list_my_attempts_empty(fake):
    """제출한 리포트가 없으면 빈 목록."""
    assert db.list_my_attempts(STU_A) == []


def test_instructor_is_rejected(fake):
    """지도자는 내 판독 기록 함수를 쓰지 않는다."""
    with pytest.raises(PermissionDenied):
        db.list_my_attempts(TEACHER)


def test_not_logged_in_is_rejected(fake):
    """로그인하지 않은 요청은 거절한다."""
    with pytest.raises(PermissionDenied):
        db.list_my_attempts(None)
