"""S-05 내 판독 기록 테스트: 데이터 함수(list_my_attempts)·화면 (실제 Firebase 연결 없음)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import pacs.db as db
from pacs.config import CANCELLED, FEEDBACK_DONE, GRADED, LABEL_NORMAL, LABEL_PNEUMONIA, ROLE_INSTRUCTOR, ROLE_STUDENT
from pacs.status import MSG_PERMISSION, PermissionDenied

STU_A = {"uid": "sA", "name": "실습생A", "role": ROLE_STUDENT}
TEACHER = {"uid": "t1", "name": "지도자", "role": ROLE_INSTRUCTOR}
PAGE_FILE = str(Path(__file__).resolve().parent.parent / "pages" / "student_history.py")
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


def test_list_my_attempts_skips_missing_or_cancelled_assignment(fake):
    """배정 문서가 없거나 취소된 배정의 리포트는 빼고, 결과 표(S-11)와 같은 기준으로 센다."""
    put(fake, db.ASSIGNMENTS, "CXR-001_sA", {"case_id": "CXR-001", "student_uid": "sA", "status": GRADED})
    put(fake, db.ASSIGNMENTS, "CXR-002_sA", {"case_id": "CXR-002", "student_uid": "sA", "status": CANCELLED})
    for doc_id, case_id in (("x1", "CXR-001"), ("x2", "CXR-002"), ("x3", "CXR-009")):  # CXR-009 는 배정 문서 없음
        put(fake, db.ATTEMPTS, doc_id, {"assignment_id": f"{case_id}_sA", "case_id": case_id, "student_uid": "sA",
                                        "attempt_no": 1, "score": {}, "submitted_at": at(1)})
    assert [r["id"] for r in db.list_my_attempts(STU_A)] == ["x1"]


def test_list_my_attempts_sorted_newest_first(fake):
    """제출 시각 최신순으로 돌려주고, 시각이 없는 리포트는 맨 뒤에 둔다 (화면 명세서 7.5)."""
    for case_id, minutes in (("CXR-001", 10), ("CXR-002", 30), ("CXR-003", None), ("CXR-004", 20)):
        put(fake, db.ASSIGNMENTS, f"{case_id}_sA", {"case_id": case_id, "student_uid": "sA", "status": GRADED})
        put(fake, db.ATTEMPTS, case_id, {"assignment_id": f"{case_id}_sA", "case_id": case_id, "student_uid": "sA",
                                         "attempt_no": 1, "submitted_at": at(minutes) if minutes else None})
    assert [r["case_id"] for r in db.list_my_attempts(STU_A)] == ["CXR-002", "CXR-004", "CXR-001", "CXR-003"]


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


# ---------------------------------------------------------------------------
# 화면 (S-05)
# ---------------------------------------------------------------------------
def row(case_id, minutes, label_ok=True, hit=(), miss=(), over=(), perfect=None, attempt_no=1,
        status=GRADED, is_mock=False, label=LABEL_PNEUMONIA):
    """화면 테스트용 판독 리포트 한 줄."""
    if perfect is None:
        perfect = label_ok and not miss and not over
    return {
        "id": f"{case_id}_{attempt_no}", "assignment_id": f"{case_id}_sA", "case_id": case_id,
        "attempt_no": attempt_no, "label": label, "submitted_at": at(minutes), "is_mock": is_mock,
        "score": {"label_ok": label_ok, "hit": list(hit), "miss": list(miss), "over": list(over), "perfect": perfect},
        "status": status,
    }


# db.list_my_attempts 처럼 제출 시각 최신순으로 둔다
ROWS = [
    row("CXR-002", 30, label_ok=False, miss=["LL"], label=LABEL_NORMAL),  # 판단 틀림
    row("CXR-003", 20, hit=["RU"], over=["LU"], status=FEEDBACK_DONE, is_mock=True),  # 판단 맞음, 과잉 1
    row("CXR-001", 10, hit=["RM"]),                                   # 완전 정답
]


def _open(monkeypatch, user, load):
    """로그인한 사용자로 내 판독 기록 화면을 연다. load 는 db.list_my_attempts 대신 쓸 함수."""
    monkeypatch.setattr(db, "list_my_attempts", load)
    app = AppTest.from_file(PAGE_FILE, default_timeout=30)
    app.session_state["user"] = dict(user)
    return app.run()


def test_page_shows_rates_and_table(monkeypatch):
    """위에 정답률(첫 제출만), 아래에 화면 명세서 7.5 열의 표가 받은 순서(최신순) 그대로 나온다."""
    app = _open(monkeypatch, STU_A, lambda user: ROWS)
    assert not app.exception
    assert [t.value for t in app.title] == ["내 판독 기록"]
    # 판단: 3개 중 2개 맞음 (계산·처리 규칙 17장 예시 값), 구역: 정답 칸 3개(RM·LL·RU) 중 적중 2개
    assert [(m.label, m.value) for m in app.metric] == [("판단 정답률", "66.7% (2/3)"), ("구역 적중률", "66.7% (2/3)")]
    table = app.dataframe[0].value
    assert list(table.columns) == ["케이스 ID", "제출 시각", "내 판단", "판단 정답", "적중", "누락", "과잉",
                                   "완전 정답", "상태", "모의 데이터"]
    assert table.values.tolist() == [
        ["CXR-002", "2026-12-09 14:30", "정상", "×", 0, 1, 0, "×", "채점 완료", ""],
        ["CXR-003", "2026-12-09 14:20", "폐렴 의심", "○", 1, 0, 1, "×", "피드백 완료", "모의 데이터"],
        ["CXR-001", "2026-12-09 14:10", "폐렴 의심", "○", 1, 0, 0, "○", "채점 완료", ""],
    ]


def test_wrong_filter_keeps_not_perfect_only(monkeypatch):
    """[틀린 것]은 완전 정답이 아닌 리포트(판단 틀림·누락·과잉)만 보여 주고, 정답률은 그대로다."""
    app = _open(monkeypatch, STU_A, lambda user: ROWS)
    assert [r.options for r in app.radio] == [["전체", "틀린 것"]]
    app.radio[0].set_value("틀린 것").run()
    assert not app.exception
    assert app.dataframe[0].value["케이스 ID"].tolist() == ["CXR-002", "CXR-003"]
    assert app.metric[0].value == "66.7% (2/3)"


def test_wrong_filter_with_all_perfect_shows_empty_table(monkeypatch):
    """모두 완전 정답이면 [틀린 것]은 문구 없이 빈 표를 보여 준다."""
    app = _open(monkeypatch, STU_A, lambda user: [row("CXR-001", 10, label=LABEL_NORMAL)])
    app.radio[0].set_value("틀린 것").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 0
    assert len(app.info) == 0
    # 정상 사진만 맞힌 경우: 판단 100.0% (3/3) 와 같은 규칙으로 구역 적중률은 — (17장)
    assert [m.value for m in app.metric] == ["100.0% (1/1)", "—"]


def test_resubmission_listed_but_not_counted(monkeypatch):
    """재풀이 리포트는 목록에는 보이지만 정답률에는 첫 제출만 센다."""
    rows = [row("CXR-001", 10, label_ok=False), row("CXR-001", 40, attempt_no=2)]
    app = _open(monkeypatch, STU_A, lambda user: rows)
    assert len(app.dataframe[0].value) == 2
    assert app.metric[0].value == "0.0% (0/1)"


def test_page_empty_message(monkeypatch):
    """제출한 리포트가 없으면 "제출한 판독이 없습니다."를 보여 주고 정답률은 — 다."""
    app = _open(monkeypatch, STU_A, lambda user: [])
    assert not app.exception
    assert [i.value for i in app.info] == ["제출한 판독이 없습니다."]
    assert [m.value for m in app.metric] == ["—", "—"]
    assert len(app.dataframe) == 0 and len(app.radio) == 0


def test_instructor_cannot_open_page(monkeypatch):
    """지도자가 열면 권한 문구만 보이고 데이터를 읽지 않는다."""
    calls = []
    app = _open(monkeypatch, TEACHER, lambda user: calls.append(1) or ROWS)
    assert not app.exception
    assert [e.value for e in app.error] == [MSG_PERMISSION]
    assert calls == []


def test_page_load_failure_shows_message_only(monkeypatch, caplog):
    """읽기에 실패하면 안내 문구만 보이고, 자세한 내용은 서버 기록에 남는다."""
    def broken(user):
        """Firestore 연결이 끊긴 것처럼 예외를 던진다."""
        raise RuntimeError("firestore down")

    app = _open(monkeypatch, STU_A, broken)
    assert not app.exception
    assert [e.value for e in app.error] == ["데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요."]
    assert len(app.dataframe) == 0
    assert "student_history.main uid=sA RuntimeError(firestore down)" in caplog.text
