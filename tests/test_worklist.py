"""S-02 내 과제 테스트: 데이터 함수(list_my_worklist)·시각 표시·화면 (실제 Firebase 연결 없음)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import pacs.db as db
from pacs import auth
from pacs.config import (
    ASSIGNED,
    CANCELLED,
    FEEDBACK_DONE,
    GRADED,
    IN_REVIEW,
    ROLE_INSTRUCTOR,
    ROLE_STUDENT,
    STATUS_NAMES,
    STUDENT_TABS,
)
from pacs.status import PermissionDenied
from ui.common import format_time, status_cell_style, status_label

STU_A = {"uid": "sA", "name": "실습생A", "role": ROLE_STUDENT}
TEACHER = {"uid": "t1", "name": "지도자", "role": ROLE_INSTRUCTOR}
APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
T0 = datetime(2026, 12, 9, 5, 0, tzinfo=timezone.utc)  # 한국 시간 14:00


def at(minutes: int) -> datetime:
    """기준 시각에서 minutes 분 뒤의 UTC 시각."""
    return T0 + timedelta(minutes=minutes)


# ---------------------------------------------------------------------------
# 가짜 Firestore (읽기만)
# ---------------------------------------------------------------------------
class FakeSnap:
    def __init__(self, doc_id, data):
        self.id = doc_id
        self.exists = data is not None
        self._data = data

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class FakeRef:
    def __init__(self, docs, doc_id):
        self.docs, self.id = docs, doc_id

    def get(self, transaction=None):
        return FakeSnap(self.id, self.docs.get(self.id))


class FakeQuery:
    def __init__(self, snaps):
        self.snaps = snaps

    def stream(self):
        return iter(self.snaps)


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs

    def document(self, doc_id=None):
        return FakeRef(self.docs, doc_id)

    def where(self, filter):
        assert filter.op_string == "=="
        return FakeQuery([FakeSnap(k, v) for k, v in self.docs.items() if v.get(filter.field_path) == filter.value])


class FakeDB:
    def __init__(self):
        self.store = {}

    def collection(self, name):
        return FakeCollection(self.store.setdefault(name, {}))

    def get_all(self, refs):
        return [r.get() for r in refs]


@pytest.fixture
def fake(monkeypatch):
    f = FakeDB()
    monkeypatch.setattr(db, "_db", f)
    return f


def put(fake, collection, doc_id, data):
    fake.store.setdefault(collection, {})[doc_id] = dict(data)


def assign(fake, case_id, uid, status, created_at, view="PA"):
    """케이스와 배정을 하나 만든다."""
    put(fake, db.CASES, case_id, {"view_position": view})
    put(fake, db.ASSIGNMENTS, f"{case_id}_{uid}", {
        "case_id": case_id, "student_uid": uid, "status": status, "created_at": created_at,
    })
    return f"{case_id}_{uid}"


def ids(rows):
    return [r["assignment_id"] for r in rows]


# ---------------------------------------------------------------------------
# 데이터 함수
# ---------------------------------------------------------------------------
def test_tabs_split_by_status(fake):
    a1 = assign(fake, "CXR-001", "sA", ASSIGNED, at(1))
    a2 = assign(fake, "CXR-002", "sA", IN_REVIEW, at(2))
    a3 = assign(fake, "CXR-003", "sA", GRADED, at(3))
    a4 = assign(fake, "CXR-004", "sA", FEEDBACK_DONE, at(4))
    result = db.list_my_worklist(STU_A)
    assert list(result) == ["미판독", "판독 완료", "피드백 완료"]
    assert set(ids(result["미판독"])) == {a1, a2}
    assert ids(result["판독 완료"]) == [a3]
    assert ids(result["피드백 완료"]) == [a4]


def test_cancelled_and_other_students_hidden(fake):
    assign(fake, "CXR-001", "sA", CANCELLED, at(1))
    assign(fake, "CXR-002", "sB", ASSIGNED, at(2))
    mine = assign(fake, "CXR-003", "sA", ASSIGNED, at(3))
    result = db.list_my_worklist(STU_A)
    all_rows = [r for rows in result.values() for r in rows]
    assert ids(all_rows) == [mine]


def test_each_tab_sorted_newest_first(fake):
    # 미판독 = 배정 시각
    old = assign(fake, "CXR-001", "sA", ASSIGNED, at(1))
    new = assign(fake, "CXR-002", "sA", IN_REVIEW, at(9))
    # 판독 완료 = 제출 시각 (배정 순서와 반대로 제출)
    g1 = assign(fake, "CXR-003", "sA", GRADED, at(1))
    g2 = assign(fake, "CXR-004", "sA", GRADED, at(2))
    put(fake, db.ATTEMPTS, "x1", {"assignment_id": g1, "student_uid": "sA", "attempt_no": 1, "submitted_at": at(30)})
    put(fake, db.ATTEMPTS, "x2", {"assignment_id": g2, "student_uid": "sA", "attempt_no": 1, "submitted_at": at(20)})
    # 피드백 완료 = 코멘트 시각
    f1 = assign(fake, "CXR-005", "sA", FEEDBACK_DONE, at(1))
    f2 = assign(fake, "CXR-006", "sA", FEEDBACK_DONE, at(2))
    put(fake, db.FEEDBACK, f1, {"comment": "좋음", "created_at": at(50)})
    put(fake, db.FEEDBACK, f2, {"comment": "보완", "created_at": at(40)})
    result = db.list_my_worklist(STU_A)
    assert ids(result["미판독"]) == [new, old]
    assert ids(result["판독 완료"]) == [g1, g2]
    assert ids(result["피드백 완료"]) == [f1, f2]


def test_row_has_case_attempt_and_feedback_fields(fake):
    a = assign(fake, "CXR-007", "sA", FEEDBACK_DONE, at(1), view="AP")
    put(fake, db.ATTEMPTS, "x1", {"assignment_id": a, "student_uid": "sA", "attempt_no": 1,
                                  "submitted_at": at(10), "is_mock": True})
    put(fake, db.FEEDBACK, a, {"comment": "좋음", "created_at": at(20)})
    row = db.list_my_worklist(STU_A)["피드백 완료"][0]
    assert row == {
        "assignment_id": a,
        "case_id": "CXR-007",
        "view_position": "AP",
        "status": FEEDBACK_DONE,
        "assigned_at": at(1),
        "submitted_at": at(10),
        "is_mock": True,
        "commented_at": at(20),
    }


def test_latest_attempt_is_used(fake):
    a = assign(fake, "CXR-001", "sA", GRADED, at(1))
    put(fake, db.ATTEMPTS, "x1", {"assignment_id": a, "student_uid": "sA", "attempt_no": 1, "submitted_at": at(10)})
    put(fake, db.ATTEMPTS, "x2", {"assignment_id": a, "student_uid": "sA", "attempt_no": 2, "submitted_at": at(20)})
    assert db.list_my_worklist(STU_A)["판독 완료"][0]["submitted_at"] == at(20)


def test_not_submitted_has_empty_attempt_fields(fake):
    assign(fake, "CXR-001", "sA", ASSIGNED, at(1))
    row = db.list_my_worklist(STU_A)["미판독"][0]
    assert row["submitted_at"] is None
    assert row["is_mock"] is False
    assert row["commented_at"] is None


def test_instructor_is_rejected(fake):
    with pytest.raises(PermissionDenied):
        db.list_my_worklist(TEACHER)


def test_not_logged_in_is_rejected(fake):
    with pytest.raises(PermissionDenied):
        db.list_my_worklist(None)


def test_student_tabs_cover_visible_statuses_once():
    """한 배정은 언제나 탭 하나에만 들어가고, 취소됨은 어느 탭에도 없다 (화면 명세서 4.3)."""
    statuses = [s for group in STUDENT_TABS.values() for s in group]
    assert sorted(statuses) == sorted([ASSIGNED, IN_REVIEW, GRADED, FEEDBACK_DONE])
    assert set(db._WORKLIST_SORT_KEYS) == set(STUDENT_TABS)


# ---------------------------------------------------------------------------
# 시각·상태 표시 (ui/common.py)
# ---------------------------------------------------------------------------
def test_format_time_in_korea_time():
    assert format_time(datetime(2026, 12, 9, 5, 5, tzinfo=timezone.utc)) == "2026-12-09 14:05"
    # 한국 시간으로 날짜가 넘어가는 경우
    assert format_time(datetime(2026, 12, 9, 15, 30, tzinfo=timezone.utc)) == "2026-12-10 00:30"


def test_format_time_without_timezone_is_utc():
    assert format_time(datetime(2026, 12, 9, 5, 5)) == "2026-12-09 14:05"


def test_format_time_empty():
    assert format_time(None) == ""


def test_status_label_and_color():
    assert status_label(IN_REVIEW) == "판독 중"
    assert status_label(None) == ""
    assert "#60A5FA" in status_cell_style(STATUS_NAMES[IN_REVIEW])  # 밝은 파랑 (#108)
    assert "#C084FC" in status_cell_style(STATUS_NAMES[FEEDBACK_DONE])
    assert status_cell_style("") == ""


# ---------------------------------------------------------------------------
# 화면 (S-02)
# ---------------------------------------------------------------------------
def _fake_login(email, password, get_user):
    """비밀번호와 상관없이 실습생A로 로그인하는 가짜 로그인."""
    return dict(STU_A)


def _open_worklist(monkeypatch, worklist):
    """가짜 로그인·가짜 내 과제를 넣고 로그인해서 S-02를 연다. worklist 가 함수면 그 함수로 조회한다."""
    monkeypatch.setattr(auth, "login", _fake_login)
    monkeypatch.setattr(db, "list_my_worklist", worklist if callable(worklist) else lambda user: worklist)
    app = AppTest.from_file(APP_FILE, default_timeout=30).run()
    app.text_input[0].input("a@test.com")
    app.text_input[1].input("pw")
    app.button[0].click()
    return app.run()


def _row(case_id, status, **kw):
    """화면 테스트용 내 과제 한 줄."""
    row = {
        "assignment_id": f"{case_id}_sA", "case_id": case_id, "view_position": "PA", "status": status,
        "assigned_at": at(1), "submitted_at": None, "is_mock": False, "commented_at": None,
    }
    row.update(kw)
    return row


def test_page_shows_tab_counts(monkeypatch):
    worklist = {
        "미판독": [_row("CXR-001", ASSIGNED), _row("CXR-002", IN_REVIEW)],
        "판독 완료": [_row("CXR-003", GRADED, submitted_at=at(5), is_mock=True)],
        "피드백 완료": [],
    }
    app = _open_worklist(monkeypatch, worklist)
    assert not app.exception
    assert [t.value for t in app.title] == ["내 과제"]
    assert [t.label for t in app.tabs] == ["미판독 (2)", "판독 완료 (1)", "피드백 완료 (0)"]
    assert [i.value for i in app.info] == ["피드백을 받은 과제가 없습니다."]


def test_page_shows_empty_messages(monkeypatch):
    app = _open_worklist(monkeypatch, {tab: [] for tab in STUDENT_TABS})
    assert not app.exception
    assert [i.value for i in app.info] == [
        "배정된 과제가 없습니다.",
        "제출한 과제가 없습니다.",
        "피드백을 받은 과제가 없습니다.",
    ]


def test_page_load_failure_shows_message_only(monkeypatch, caplog):
    def broken(user):
        """Firestore 연결이 끊긴 것처럼 예외를 던진다."""
        raise RuntimeError("firestore down")

    app = _open_worklist(monkeypatch, broken)
    assert not app.exception
    assert [e.value for e in app.error] == ["데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요."]
    assert len(app.tabs) == 0
    assert "student_worklist.main uid=sA RuntimeError(firestore down)" in caplog.text
