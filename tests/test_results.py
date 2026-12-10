"""S-11 결과 표 테스트: 데이터 함수(load_results)·화면 (실제 Firebase 연결 없음)."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import pacs.db as db
from pacs.config import GRADED, LABEL_PNEUMONIA, ROLE_INSTRUCTOR, ROLE_STUDENT
from pacs.status import MSG_PERMISSION, PermissionDenied

TEACHER = {"uid": "t1", "name": "지도자", "role": ROLE_INSTRUCTOR}
STU_A = {"uid": "sA", "name": "실습생A", "role": ROLE_STUDENT}
PAGE_FILE = str(Path(__file__).resolve().parent.parent / "pages" / "instructor_results.py")


# ---------------------------------------------------------------------------
# 가짜 Firestore (읽기만)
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
    """가짜 컬렉션 (전체 읽기와 조건 하나 조회만)."""

    def __init__(self, docs):
        """{문서 ID: 내용}을 담는다."""
        self.docs = docs

    def stream(self):
        """컬렉션 전체 문서를 돌려준다."""
        return iter(FakeSnap(k, v) for k, v in self.docs.items())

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
def test_load_results_reads_students_and_needed_fields(fake):
    """실습생 계정만 읽고, 계산에 쓰는 필드만 돌려준다 (해설·메모·ROI 통계는 빠진다)."""
    put(fake, db.USERS, "sA", {"name": "실습생A", "role": ROLE_STUDENT, "email": "a@test.com"})
    put(fake, db.USERS, "t1", {"name": "지도자", "role": ROLE_INSTRUCTOR})
    put(fake, db.ASSIGNMENTS, "CXR-001_sA", {"case_id": "CXR-001", "student_uid": "sA", "status": GRADED,
                                             "draft": {"memo": "임시"}})
    put(fake, db.ATTEMPTS, "x1", {"assignment_id": "CXR-001_sA", "case_id": "CXR-001", "student_uid": "sA",
                                  "attempt_no": 1, "score": {"label_ok": True}, "is_mock": True,
                                  "memo": "메모", "roi_stats": {"mean": 1.0}})
    put(fake, db.ANSWER_KEYS, "CXR-001", {"label": LABEL_PNEUMONIA, "explanation": "해설"})
    data = db.load_results(TEACHER)
    assert data == {
        "students": [{"id": "sA", "name": "실습생A"}],   # 지도자 계정은 빠진다
        "assignments": [{"id": "CXR-001_sA", "case_id": "CXR-001", "student_uid": "sA", "status": GRADED}],
        "attempts": [{"id": "x1", "assignment_id": "CXR-001_sA", "case_id": "CXR-001", "student_uid": "sA",
                      "attempt_no": 1, "score": {"label_ok": True}, "is_mock": True}],
        "answers": [{"id": "CXR-001", "label": LABEL_PNEUMONIA}],
    }


def test_student_is_rejected(fake):
    """실습생은 결과 표를 볼 수 없다 (03 7장: 다른 학생의 기록·통계)."""
    with pytest.raises(PermissionDenied):
        db.load_results(STU_A)


def test_not_logged_in_is_rejected(fake):
    """로그인하지 않은 요청은 거절한다."""
    with pytest.raises(PermissionDenied):
        db.load_results(None)


# ---------------------------------------------------------------------------
# 화면 (S-11)
# ---------------------------------------------------------------------------
@pytest.fixture
def cache():
    """결과 표 캐시를 앞뒤로 비운다."""
    st.cache_data.clear()
    yield
    st.cache_data.clear()


DATA = {
    "students": [{"id": "sA", "name": "실습생A"}, {"id": "sB", "name": "실습생B"}],
    "assignments": [
        {"id": "CXR-001_sA", "case_id": "CXR-001", "student_uid": "sA", "status": GRADED},
        {"id": "CXR-001_sB", "case_id": "CXR-001", "student_uid": "sB", "status": GRADED},
    ],
    "attempts": [
        {"id": "x1", "assignment_id": "CXR-001_sA", "case_id": "CXR-001", "student_uid": "sA", "attempt_no": 1,
         "score": {"label_ok": True, "hit": ["RM"], "miss": []}, "is_mock": True},
        {"id": "x2", "assignment_id": "CXR-001_sB", "case_id": "CXR-001", "student_uid": "sB", "attempt_no": 1,
         "score": {"label_ok": False, "hit": [], "miss": ["RM"]}, "is_mock": False},
    ],
    "answers": [{"id": "CXR-001", "label": LABEL_PNEUMONIA}],
}


def _open(monkeypatch, user, load):
    """로그인한 사용자로 결과 표 화면을 연다. load 는 db.load_results 대신 쓸 함수."""
    monkeypatch.setattr(db, "load_results", load)
    app = AppTest.from_file(PAGE_FILE, default_timeout=30)
    app.session_state["user"] = dict(user)
    return app.run()


def test_page_shows_two_tables_and_mock_note(monkeypatch, cache):
    """학생별 표·케이스별 표가 화면 명세서 7.11 열로 나오고, 표 아래에 모의 리포트 수가 나온다."""
    app = _open(monkeypatch, TEACHER, lambda user: DATA)
    assert not app.exception
    assert [t.value for t in app.title] == ["결과 표"]
    assert [s.value for s in app.subheader] == ["학생별 표", "케이스별 표"]
    students, cases = (d.value for d in app.dataframe)
    assert list(students.columns) == ["실습생", "진행", "판단 정답률", "구역 적중률"]
    assert students.values.tolist() == [
        ["실습생A", "1 / 1", "100.0% (1/1)", "100.0% (1/1)"],
        ["실습생B", "1 / 1", "0.0% (0/1)", "0.0% (0/1)"],
    ]
    assert list(cases.columns) == ["케이스 ID", "정답 판단", "케이스별 정답률"]
    assert cases.values.tolist() == [["CXR-001", "폐렴 의심", "50.0% (1/2)"]]
    assert [c.value for c in app.caption] == ["모의 판독 리포트 1개 포함"]


def test_page_empty_tables_keep_columns(monkeypatch, cache):
    """데이터가 없어도 두 표의 열 이름은 보이고 모의 리포트 수는 0개다."""
    empty = {"students": [], "assignments": [], "attempts": [], "answers": []}
    app = _open(monkeypatch, TEACHER, lambda user: empty)
    assert not app.exception
    students, cases = (d.value for d in app.dataframe)
    assert list(students.columns) == ["실습생", "진행", "판단 정답률", "구역 적중률"]
    assert len(students) == 0 and len(cases) == 0
    assert [c.value for c in app.caption] == ["모의 판독 리포트 0개 포함"]


def test_page_is_cached_between_runs(monkeypatch, cache):
    """다시 그릴 때 캐시 시간 안에서는 데이터를 다시 읽지 않는다 (N-08)."""
    calls = []
    app = _open(monkeypatch, TEACHER, lambda user: calls.append(1) or DATA)
    app.run()
    assert not app.exception
    assert len(calls) == 1


def test_student_cannot_open_page(monkeypatch, cache):
    """실습생이 열면 권한 문구만 보이고 데이터를 읽지 않는다."""
    calls = []
    app = _open(monkeypatch, STU_A, lambda user: calls.append(1) or DATA)
    assert not app.exception
    assert [e.value for e in app.error] == [MSG_PERMISSION]
    assert calls == []


def test_page_load_failure_shows_message_only(monkeypatch, cache, caplog):
    """읽기에 실패하면 안내 문구만 보이고, 자세한 내용은 서버 기록에 남는다."""
    def broken(user):
        """Firestore 연결이 끊긴 것처럼 예외를 던진다."""
        raise RuntimeError("firestore down")

    app = _open(monkeypatch, TEACHER, broken)
    assert not app.exception
    assert [e.value for e in app.error] == ["데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요."]
    assert len(app.dataframe) == 0
    assert "instructor_results.main uid=t1 RuntimeError(firestore down)" in caplog.text
