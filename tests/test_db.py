# pacs/db.py 공통 틀 테스트 (03 상태·권한 규칙 9·11·12장)
# 실제 Firebase에 접속하지 않고, 메모리 안의 가짜 Firestore로 시험한다.
import itertools
import logging

import pytest

import pacs.db as db
from pacs.config import ASSIGNED, CANCELLED, CASE_READY, IN_REVIEW
from pacs.status import InvalidState, PermissionDenied, check_cancel

TEACHER = {"uid": "t1", "name": "지도자", "role": "instructor"}
STU_A = {"uid": "sA", "name": "실습생A", "role": "student"}


# ---------------------------------------------------------------------------
# 가짜 Firestore (테스트에서 쓰는 기능만)
# ---------------------------------------------------------------------------
class FakeSnap:
    def __init__(self, doc_id, data):
        self.id = doc_id
        self.exists = data is not None
        self._data = data

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class FakeRef:
    def __init__(self, store, collection, doc_id):
        self.store, self.collection, self.id = store, collection, doc_id

    def get(self, transaction=None):
        return FakeSnap(self.id, self.store.setdefault(self.collection, {}).get(self.id))


class FakeQuery:
    def __init__(self, docs):
        self.docs = docs

    def stream(self):
        return iter(self.docs)


class FakeCollection:
    _ids = itertools.count(1)

    def __init__(self, store, name):
        self.store, self.name = store, name

    def document(self, doc_id=None):
        return FakeRef(self.store, self.name, doc_id or f"auto{next(self._ids)}")

    def _snaps(self):
        return [FakeSnap(k, v) for k, v in self.store.get(self.name, {}).items()]

    def where(self, filter):
        assert filter.op_string == "=="
        return FakeQuery([s for s in self._snaps() if s.to_dict().get(filter.field_path) == filter.value])

    def stream(self):
        return iter(self._snaps())


class FakeTx:
    # 쓰기를 모아 두었다가 함수가 끝까지 성공했을 때만 반영한다
    def __init__(self):
        self.writes = []

    def set(self, ref, data):
        self.writes.append(("set", ref, data))

    def update(self, ref, data):
        self.writes.append(("update", ref, data))

    def commit(self):
        for kind, ref, data in self.writes:
            docs = ref.store.setdefault(ref.collection, {})
            if kind == "set":
                docs[ref.id] = dict(data)
            else:
                docs[ref.id].update(data)


class FakeDB:
    def __init__(self):
        self.store = {}

    def collection(self, name):
        return FakeCollection(self.store, name)

    def transaction(self):
        return FakeTx()


def fake_transactional(fn):
    def run(tx, *args, **kwargs):
        result = fn(tx, *args, **kwargs)
        tx.commit()
        return result

    return run


@pytest.fixture
def fake(monkeypatch):
    f = FakeDB()
    monkeypatch.setattr(db, "_db", f)
    monkeypatch.setattr(db, "_transactional", fake_transactional)
    return f


def put(fake, collection, doc_id, data):
    fake.store.setdefault(collection, {})[doc_id] = dict(data)


def history(fake):
    return list(fake.store.get(db.STATUS_HISTORY, {}).values())


# 공통 틀 사용 예: 배정 취소 (실제 함수는 B 구역에 따로 만든다)
def cancel_example(tx, user, assignment_id):
    ref = db._ref(db.ASSIGNMENTS, assignment_id)
    current = db._get_in_tx(tx, ref)
    if current is None:
        raise PermissionDenied()
    check_cancel(user, current)
    db._set_status(tx, user, ref, current, CANCELLED)


# ---------------------------------------------------------------------------
# 읽기 도우미
# ---------------------------------------------------------------------------
def test_get_returns_dict_with_id(fake):
    put(fake, db.CASES, "CXR-007", {"status": CASE_READY})
    assert db._get(db.CASES, "CXR-007") == {"status": CASE_READY, "id": "CXR-007"}


def test_get_missing_returns_none(fake):
    assert db._get(db.CASES, "CXR-999") is None
    assert db._get(db.CASES, "") is None


def test_query_single_condition(fake):
    put(fake, db.ASSIGNMENTS, "CXR-001_sA", {"student_uid": "sA", "status": ASSIGNED})
    put(fake, db.ASSIGNMENTS, "CXR-002_sB", {"student_uid": "sB", "status": ASSIGNED})
    put(fake, db.ASSIGNMENTS, "CXR-003_sA", {"student_uid": "sA", "status": CANCELLED})
    ids = sorted(d["id"] for d in db._query(db.ASSIGNMENTS, "student_uid", "sA"))
    assert ids == ["CXR-001_sA", "CXR-003_sA"]


# ---------------------------------------------------------------------------
# 상태 변경 + 이력 (03 11.2·12장)
# ---------------------------------------------------------------------------
def test_new_status_writes_doc_and_history(fake):
    def assign(tx):
        ref = db._ref(db.ASSIGNMENTS, "CXR-007_sA")
        db._set_status(tx, TEACHER, ref, db._get_in_tx(tx, ref), ASSIGNED, {"student_uid": "sA"})

    db.run_transaction(assign)
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"] == {"student_uid": "sA", "status": ASSIGNED}
    [h] = history(fake)
    assert h["target_id"] == "CXR-007_sA"
    assert h["from_status"] is None
    assert h["to_status"] == ASSIGNED
    assert h["by"] == "t1"
    assert h["at"] is db.SERVER_TIME


def test_cancel_updates_status_and_history(fake):
    put(fake, db.ASSIGNMENTS, "CXR-007_sA", {"student_uid": "sA", "status": ASSIGNED})
    db.run_transaction(cancel_example, TEACHER, "CXR-007_sA")
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["status"] == CANCELLED
    [h] = history(fake)
    assert (h["from_status"], h["to_status"]) == (ASSIGNED, CANCELLED)


# ---------------------------------------------------------------------------
# 권한 거절: 거절되면 아무것도 저장되지 않는다
# ---------------------------------------------------------------------------
def test_student_cannot_change_status(fake):
    put(fake, db.ASSIGNMENTS, "CXR-007_sA", {"student_uid": "sA", "status": ASSIGNED})
    with pytest.raises(PermissionDenied):
        db.run_transaction(cancel_example, STU_A, "CXR-007_sA")
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["status"] == ASSIGNED
    assert history(fake) == []


def test_not_logged_in_is_rejected(fake):
    put(fake, db.ASSIGNMENTS, "CXR-007_sA", {"student_uid": "sA", "status": ASSIGNED})
    with pytest.raises(PermissionDenied) as e:
        db.run_transaction(cancel_example, None, "CXR-007_sA")
    assert e.value.message == "로그인이 필요합니다."
    assert history(fake) == []


def test_state_reread_in_transaction(fake):
    # 실습생이 먼저 열어 판독 중이 되었으면 지도자의 배정 취소는 거절된다 (03 11.2 예)
    put(fake, db.ASSIGNMENTS, "CXR-007_sA", {"student_uid": "sA", "status": IN_REVIEW})
    with pytest.raises(InvalidState) as e:
        db.run_transaction(cancel_example, TEACHER, "CXR-007_sA")
    assert e.value.message == "현재 상태(판독 중)에서는 할 수 없는 작업입니다."
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["status"] == IN_REVIEW
    assert history(fake) == []


def test_set_status_rejects_transition_not_in_table(fake):
    # check_* 를 빠뜨려도 _set_status 가 전환표로 한 번 더 막는다
    put(fake, db.ASSIGNMENTS, "CXR-007_sA", {"student_uid": "sA", "status": IN_REVIEW})

    def bad(tx):
        ref = db._ref(db.ASSIGNMENTS, "CXR-007_sA")
        db._set_status(tx, TEACHER, ref, db._get_in_tx(tx, ref), CANCELLED)

    with pytest.raises(InvalidState):
        db.run_transaction(bad)
    assert history(fake) == []


# ---------------------------------------------------------------------------
# 거절 기록 (03 9.2)
# ---------------------------------------------------------------------------
def test_db_function_logs_rejection(fake, caplog):
    @db.db_function
    def cancel_assignment(user, assignment_id):
        return db.run_transaction(cancel_example, user, assignment_id)

    put(fake, db.ASSIGNMENTS, "CXR-007_sA", {"student_uid": "sA", "status": ASSIGNED})
    with caplog.at_level(logging.WARNING, logger="pacs.db"):
        with pytest.raises(PermissionDenied):
            cancel_assignment(STU_A, "CXR-007_sA")
    [rec] = caplog.records
    assert rec.levelname == "WARNING"
    assert rec.getMessage() == (
        "db.cancel_assignment uid=sA target=CXR-007_sA PermissionDenied(이 작업을 할 권한이 없습니다.)"
    )


def test_db_function_passes_result(fake, caplog):
    @db.db_function
    def get_case(user, case_id):
        return db._get(db.CASES, case_id)

    put(fake, db.CASES, "CXR-007", {"status": CASE_READY})
    with caplog.at_level(logging.WARNING, logger="pacs.db"):
        assert get_case(TEACHER, "CXR-007")["id"] == "CXR-007"
    assert caplog.records == []


# ---------------------------------------------------------------------------
# === A 구역 ===
# ---------------------------------------------------------------------------
def test_get_user_returns_doc(fake):
    """users 문서가 있으면 이름·역할이 담긴 dict를 돌려준다."""
    put(fake, db.USERS, "sA", {"name": "실습생A", "email": "a@test.com", "role": "student"})
    user = db.get_user("sA")
    assert user["id"] == "sA"
    assert user["name"] == "실습생A"
    assert user["role"] == "student"


def test_get_user_missing_returns_none(fake):
    """users 문서가 없으면 None을 돌려준다."""
    assert db.get_user("ghost") is None
