# pacs/db.py 공통 틀 테스트 (03 상태·권한 규칙 9·11·12장)
# 실제 Firebase에 접속하지 않고, 메모리 안의 가짜 Firestore로 시험한다.
import itertools
import logging
from datetime import date, datetime, timezone

import numpy as np
import pytest

import pacs.db as db
from pacs.config import ANSWER_FILTER_NONE, ASSIGNED, CANCELLED, CASE_PENDING_ANSWER, CASE_READY, GRADED, IN_REVIEW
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

    def get_all(self, refs):
        return [ref.get() for ref in refs]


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


# ---------------------------------------------------------------------------
# === B 구역 === 케이스 목록·배정·배정 취소
# ---------------------------------------------------------------------------
STU_B = {"uid": "sB", "name": "실습생B", "role": "student"}


def at(day, hour=0):
    """12월 day일 hour시(UTC) 시각을 만든다."""
    return datetime(2026, 12, day, hour, tzinfo=timezone.utc)


def seed_people(fake):
    """지도자 1명과 실습생 2명을 넣는다."""
    for u in (TEACHER, STU_A, STU_B):
        put(fake, db.USERS, u["uid"], {"name": u["name"], "role": u["role"]})


def seed_case(fake, case_id, status=CASE_READY, registered_at=None, label=None):
    """케이스를 넣는다. label을 주면 정답도 넣는다."""
    put(fake, db.CASES, case_id, {"status": status, "registered_at": registered_at or at(1), "view_position": "PA",
                                  "view_path": f"views/{case_id}.png"})
    if label:
        put(fake, db.ANSWER_KEYS, case_id, {"label": label, "zones": ["RM"] if label == "pneumonia" else []})


def asg_doc(fake, case_id, student, status):
    """배정 문서를 넣는다."""
    put(fake, db.ASSIGNMENTS, f"{case_id}_{student['uid']}",
        {"case_id": case_id, "student_uid": student["uid"], "status": status, "assigned_by": "old", "created_at": at(1)})


# 배정
def test_assign_creates_assignments_and_history(fake):
    seed_people(fake)
    seed_case(fake, "CXR-007")
    result = db.assign_case(TEACHER, "CXR-007", ["sA", "sB"])
    assert result == {"case_id": "CXR-007", "assigned": ["실습생A", "실습생B"], "skipped": []}
    doc = fake.store[db.ASSIGNMENTS]["CXR-007_sA"]
    assert doc["status"] == ASSIGNED
    assert doc["case_id"] == "CXR-007" and doc["student_uid"] == "sA" and doc["assigned_by"] == "t1"
    assert doc["draft"] == {}
    assert sorted((h["target_id"], h["from_status"], h["to_status"]) for h in history(fake)) == [
        ("CXR-007_sA", None, ASSIGNED), ("CXR-007_sB", None, ASSIGNED)]


def test_reassign_cancelled(fake):
    """취소된 학생을 다시 배정하면 같은 배정이 살아나고 배정한 사람·시각이 바뀐다."""
    seed_people(fake)
    seed_case(fake, "CXR-007")
    asg_doc(fake, "CXR-007", STU_A, CANCELLED)
    db.assign_case(TEACHER, "CXR-007", ["sA"])
    doc = fake.store[db.ASSIGNMENTS]["CXR-007_sA"]
    assert doc["status"] == ASSIGNED
    assert doc["assigned_by"] == "t1"
    assert doc["created_at"] is db.SERVER_TIME
    [h] = history(fake)
    assert (h["from_status"], h["to_status"]) == (CANCELLED, ASSIGNED)


def test_assign_skips_already_assigned(fake):
    """이미 받은 학생은 건너뛰고 나머지만 배정한다."""
    seed_people(fake)
    seed_case(fake, "CXR-007")
    asg_doc(fake, "CXR-007", STU_A, IN_REVIEW)
    result = db.assign_case(TEACHER, "CXR-007", ["sA", "sB"])
    assert result["assigned"] == ["실습생B"]
    assert result["skipped"] == ["실습생A"]
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["status"] == IN_REVIEW
    assert [h["target_id"] for h in history(fake)] == ["CXR-007_sB"]


def test_assign_all_already_assigned_is_rejected(fake):
    seed_people(fake)
    seed_case(fake, "CXR-007")
    asg_doc(fake, "CXR-007", STU_A, ASSIGNED)
    with pytest.raises(InvalidState) as e:
        db.assign_case(TEACHER, "CXR-007", ["sA"])
    assert e.value.message == "이미 이 케이스를 배정받은 학생입니다: 실습생A"
    assert history(fake) == []


def test_assign_pending_answer_case_is_rejected(fake):
    """정답 대기 케이스는 배정할 수 없다."""
    seed_people(fake)
    seed_case(fake, "CXR-031", status=CASE_PENDING_ANSWER)
    with pytest.raises(InvalidState) as e:
        db.assign_case(TEACHER, "CXR-031", ["sA"])
    assert e.value.message == "현재 상태(정답 대기)에서는 할 수 없는 작업입니다."
    assert db.ASSIGNMENTS not in fake.store or fake.store[db.ASSIGNMENTS] == {}


def test_assign_missing_case_is_rejected(fake):
    seed_people(fake)
    with pytest.raises(InvalidState) as e:
        db.assign_case(TEACHER, "CXR-999", ["sA"])
    assert e.value.message == "항목을 찾을 수 없습니다."


def test_assign_non_student_is_rejected(fake):
    seed_people(fake)
    seed_case(fake, "CXR-007")
    with pytest.raises(PermissionDenied):
        db.assign_case(TEACHER, "CXR-007", ["t1"])
    assert history(fake) == []


def test_student_cannot_assign_or_list(fake):
    seed_people(fake)
    seed_case(fake, "CXR-007")
    with pytest.raises(PermissionDenied):
        db.assign_case(STU_A, "CXR-007", ["sA"])
    with pytest.raises(PermissionDenied):
        db.list_cases(STU_A)
    with pytest.raises(PermissionDenied):
        db.list_students(STU_A)
    with pytest.raises(PermissionDenied):
        db.list_case_assignments(STU_A, "CXR-007")


# 배정 취소
def test_cancel_assignment(fake):
    asg_doc(fake, "CXR-007", STU_A, ASSIGNED)
    db.cancel_assignment(TEACHER, "CXR-007_sA")
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["status"] == CANCELLED
    [h] = history(fake)
    assert (h["from_status"], h["to_status"], h["by"]) == (ASSIGNED, CANCELLED, "t1")


def test_cancel_after_open_is_rejected(fake):
    asg_doc(fake, "CXR-007", STU_A, IN_REVIEW)
    with pytest.raises(InvalidState) as e:
        db.cancel_assignment(TEACHER, "CXR-007_sA")
    assert e.value.message == "현재 상태(판독 중)에서는 할 수 없는 작업입니다."
    assert history(fake) == []


def test_cancel_missing_assignment(fake):
    """없는 배정을 취소하면 "항목을 찾을 수 없습니다."가 나온다."""
    with pytest.raises(InvalidState) as e:
        db.cancel_assignment(TEACHER, "CXR-007_ghost")
    assert e.value.message == "항목을 찾을 수 없습니다."


# 목록
def test_list_cases_rows_and_order(fake):
    """목록에 정답 판단과 배정 인원이 붙고, 최신 등록순으로 나온다. 취소는 인원에서 뺀다."""
    seed_case(fake, "CXR-001", registered_at=at(1), label="pneumonia")
    seed_case(fake, "CXR-002", registered_at=at(3), label="normal")
    seed_case(fake, "CXR-003", status=CASE_PENDING_ANSWER, registered_at=at(2))
    asg_doc(fake, "CXR-001", STU_A, GRADED)
    asg_doc(fake, "CXR-001", STU_B, CANCELLED)
    result = db.list_cases(TEACHER)
    rows = result["rows"]
    assert [r["id"] for r in rows] == ["CXR-002", "CXR-003", "CXR-001"]
    assert result["pending_count"] == 1
    r1 = rows[2]
    assert (r1["label"], r1["zones"], r1["assigned_count"], r1["student_uids"]) == ("pneumonia", ["RM"], 1, ["sA"])
    assert r1["view_path"] == "views/CXR-001.png"  # S-06 미리보기용
    assert rows[1]["label"] is None


def test_list_cases_filters(fake):
    seed_case(fake, "CXR-001", registered_at=at(1), label="pneumonia")
    seed_case(fake, "CXR-002", registered_at=at(3), label="normal")
    seed_case(fake, "CXR-013", status=CASE_PENDING_ANSWER, registered_at=at(5))
    asg_doc(fake, "CXR-002", STU_A, ASSIGNED)
    asg_doc(fake, "CXR-001", STU_A, CANCELLED)

    def ids(**kw):
        return [r["id"] for r in db.list_cases(TEACHER, **kw)["rows"]]

    assert ids(keyword="cxr-00") == ["CXR-002", "CXR-001"]  # 글자 포함, 대소문자 무시
    assert ids(date_from=date(2026, 12, 2), date_to=date(2026, 12, 4)) == ["CXR-002"]
    assert ids(label="normal") == ["CXR-002"]
    assert ids(label=ANSWER_FILTER_NONE) == ["CXR-013"]
    assert ids(status=CASE_PENDING_ANSWER) == ["CXR-013"]
    assert ids(student_uid="sA") == ["CXR-002"]  # 취소된 배정은 담당 학생에서 빠짐


def test_list_cases_pending_count_ignores_filters(fake):
    """정답 대기 수는 검색 조건과 상관없이 전체에서 센다."""
    seed_case(fake, "CXR-001", registered_at=at(1), label="pneumonia")
    seed_case(fake, "CXR-013", status=CASE_PENDING_ANSWER, registered_at=at(5))
    result = db.list_cases(TEACHER, keyword="001")
    assert [r["id"] for r in result["rows"]] == ["CXR-001"]
    assert result["pending_count"] == 1


def test_list_cases_date_uses_kst(fake):
    """등록일은 한국 날짜로 본다. UTC 12/1 16시는 한국으로 12/2다."""
    seed_case(fake, "CXR-001", registered_at=at(1, 16))
    assert [r["id"] for r in db.list_cases(TEACHER, date_from=date(2026, 12, 2))["rows"]] == ["CXR-001"]


def test_list_students(fake):
    seed_people(fake)
    assert db.list_students(TEACHER) == [
        {"uid": "sA", "name": "실습생A", "email": ""},
        {"uid": "sB", "name": "실습생B", "email": ""},
    ]


def test_list_case_assignments(fake):
    """배정 현황에 취소된 학생도 나오고, 제출 시각과 모의 데이터 여부가 붙는다."""
    seed_people(fake)
    put(fake, db.ASSIGNMENTS, "CXR-007_sA",
        {"case_id": "CXR-007", "student_uid": "sA", "status": GRADED, "created_at": at(1)})
    put(fake, db.ASSIGNMENTS, "CXR-007_sB",
        {"case_id": "CXR-007", "student_uid": "sB", "status": CANCELLED, "created_at": at(2)})
    put(fake, db.ATTEMPTS, "t1",
        {"case_id": "CXR-007", "assignment_id": "CXR-007_sA", "attempt_no": 1, "submitted_at": at(3), "is_mock": True})
    rows = db.list_case_assignments(TEACHER, "CXR-007")
    assert [(r["student_name"], r["status"]) for r in rows] == [("실습생B", CANCELLED), ("실습생A", GRADED)]
    assert rows[1]["submitted_at"] == at(3) and rows[1]["is_mock"] is True
    assert rows[0]["submitted_at"] is None and rows[0]["is_mock"] is False


# ---------------------------------------------------------------------------
# === B 구역 === 제출
# ---------------------------------------------------------------------------
VIEW = np.full((64, 64), 100, dtype=np.uint8)
DRAFT = {"label": "pneumonia", "zones": ["RL", "LL"], "memo": "메모", "processing": [],
         "roi": {"x": 0, "y": 0, "w": 10, "h": 10}, "roi_source": {}}


def seed_submit(fake, status=IN_REVIEW, draft=None, answer_zones=("RM", "LM")):
    """판독 중 배정 하나와 정답을 넣는다."""
    put(fake, db.ASSIGNMENTS, "CXR-007_sA",
        {"case_id": "CXR-007", "student_uid": "sA", "status": status, "draft": DRAFT if draft is None else draft})
    put(fake, db.ANSWER_KEYS, "CXR-007", {"label": "pneumonia", "zones": list(answer_zones), "locked": False})


def attempts(fake):
    return list(fake.store.get(db.ATTEMPTS, {}).values())


def test_submit_saves_attempt_and_locks_answer(fake):
    """제출하면 판독 리포트가 생기고, 채점 완료·draft 비움·이력·정답 잠금이 함께 저장된다."""
    seed_submit(fake)
    attempt_id = db.submit_attempt(STU_A, "CXR-007_sA", VIEW)
    attempt = fake.store[db.ATTEMPTS][attempt_id]
    assert attempt["assignment_id"] == "CXR-007_sA" and attempt["attempt_no"] == 1
    assert attempt["score"] == {"label_ok": True, "hit": [], "miss": ["RM", "LM"], "over": ["RL", "LL"], "perfect": False}
    assert attempt["roi_stats"] == {"mean": 100.0, "std": 0.0}
    assert attempt["submitted_at"] is db.SERVER_TIME and attempt["is_mock"] is False
    doc = fake.store[db.ASSIGNMENTS]["CXR-007_sA"]
    assert doc["status"] == GRADED and doc["draft"] == {}
    assert fake.store[db.ANSWER_KEYS]["CXR-007"]["locked"] is True
    [h] = history(fake)
    assert (h["target_id"], h["from_status"], h["to_status"], h["by"]) == ("CXR-007_sA", IN_REVIEW, GRADED, "sA")


def test_submit_uses_answer_read_in_transaction(fake):
    """제출 전에 정답이 고쳐졌으면 고친 정답으로 채점한다."""
    seed_submit(fake, answer_zones=("RL", "LL"))
    attempt_id = db.submit_attempt(STU_A, "CXR-007_sA", VIEW)
    assert fake.store[db.ATTEMPTS][attempt_id]["score"]["perfect"] is True


def test_submit_twice_is_rejected(fake):
    seed_submit(fake, status=GRADED)
    with pytest.raises(InvalidState) as e:
        db.submit_attempt(STU_A, "CXR-007_sA", VIEW)
    assert e.value.message == "이미 제출된 과제입니다."
    assert attempts(fake) == [] and history(fake) == []


def test_submit_before_open_is_rejected(fake):
    seed_submit(fake, status=ASSIGNED)
    with pytest.raises(InvalidState) as e:
        db.submit_attempt(STU_A, "CXR-007_sA", VIEW)
    assert e.value.message == "현재 상태(배정)에서는 할 수 없는 작업입니다."
    assert attempts(fake) == []


def test_submit_without_label_is_rejected(fake):
    seed_submit(fake, draft={"zones": ["RU"]})
    with pytest.raises(ValueError, match="판단"):
        db.submit_attempt(STU_A, "CXR-007_sA", VIEW)
    assert attempts(fake) == []
    assert fake.store[db.ANSWER_KEYS]["CXR-007"]["locked"] is False


def test_submit_other_student_or_teacher_is_rejected(fake):
    seed_submit(fake)
    with pytest.raises(PermissionDenied):
        db.submit_attempt(STU_B, "CXR-007_sA", VIEW)
    with pytest.raises(PermissionDenied):
        db.submit_attempt(TEACHER, "CXR-007_sA", VIEW)
    assert attempts(fake) == [] and history(fake) == []


def test_submit_missing_assignment(fake):
    with pytest.raises(InvalidState) as e:
        db.submit_attempt(STU_A, "CXR-007_sA", VIEW)
    assert e.value.message == "항목을 찾을 수 없습니다."


def test_submit_bad_roi_saves_nothing(fake):
    """ROI가 영상 밖이면 제출이 거절되고 아무것도 저장되지 않는다."""
    seed_submit(fake, draft={**DRAFT, "roi": {"x": 60, "y": 0, "w": 10, "h": 10}})
    with pytest.raises(ValueError):
        db.submit_attempt(STU_A, "CXR-007_sA", VIEW)
    assert attempts(fake) == []
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["status"] == IN_REVIEW


# ---------------------------------------------------------------------------
# === D 구역 === 과제 열기·임시 저장·처리 이력
# ---------------------------------------------------------------------------
STU_B2 = {"uid": "sB", "name": "실습생B", "role": "student"}
CASE_007 = {"status": CASE_READY, "view_path": "views/CXR-007.png", "view_position": "PA",
            "width": 64, "height": 64, "age": 58, "sex": "M", "source_id": "rsna-1"}


def seed_review(fake, status=ASSIGNED, draft=None):
    """케이스와 실습생A의 배정 하나, 정답·AI 결과를 넣는다."""
    put(fake, db.CASES, "CXR-007", CASE_007)
    put(fake, db.ASSIGNMENTS, "CXR-007_sA",
        {"case_id": "CXR-007", "student_uid": "sA", "status": status, "draft": draft or {}})
    put(fake, db.ANSWER_KEYS, "CXR-007", {"label": "pneumonia", "zones": ["RM"], "locked": False})
    put(fake, db.AI_RESULTS, "CXR-007", {"boxes": [{"x": 1, "y": 1, "w": 5, "h": 5, "conf": 0.9}]})


def test_open_assignment_moves_to_in_review_with_history(fake):
    """처음 열면 배정 -> 판독 중으로 바뀌고 상태 변경 이력이 같이 남는다."""
    seed_review(fake)
    opened = db.open_assignment(STU_A, "CXR-007_sA")
    assert opened["status"] == IN_REVIEW
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["status"] == IN_REVIEW
    assert [(h["from_status"], h["to_status"]) for h in history(fake)] == [(ASSIGNED, IN_REVIEW)]


def test_open_assignment_returns_only_review_fields(fake):
    """케이스는 보기용 영상·방향·크기만 돌려주고 정답·AI 결과·개인 정보는 돌려주지 않는다 (R-18)."""
    seed_review(fake)
    opened = db.open_assignment(STU_A, "CXR-007_sA")
    assert opened["case"] == {"id": "CXR-007", "view_path": "views/CXR-007.png",
                              "view_position": "PA", "width": 64, "height": 64}
    assert set(opened) == {"assignment_id", "status", "case", "draft"}


def test_open_assignment_again_loads_draft_without_new_history(fake):
    """판독 중에 다시 열면 상태는 그대로이고 임시 저장 내용을 불러온다."""
    seed_review(fake, status=IN_REVIEW, draft={"label": "normal", "zones": [], "memo": "m"})
    opened = db.open_assignment(STU_A, "CXR-007_sA")
    assert opened["status"] == IN_REVIEW and opened["draft"]["memo"] == "m"
    assert history(fake) == []


def test_open_assignment_after_submit_returns_status(fake):
    """채점 완료된 배정은 상태만 그대로 돌려준다 (화면이 "이미 제출된 과제입니다." 표시)."""
    seed_review(fake, status=GRADED)
    assert db.open_assignment(STU_A, "CXR-007_sA")["status"] == GRADED
    assert history(fake) == []


@pytest.mark.parametrize("user, status", [(STU_B2, ASSIGNED), (STU_A, CANCELLED), (TEACHER, ASSIGNED)])
def test_open_assignment_rejects_other_student_cancelled_or_teacher(fake, user, status):
    """다른 학생·취소된 배정·지도자는 "이 작업을 할 권한이 없습니다." 로 거절한다 (06 8.2)."""
    seed_review(fake, status=status)
    with pytest.raises(PermissionDenied) as e:
        db.open_assignment(user, "CXR-007_sA")
    assert e.value.message == "이 작업을 할 권한이 없습니다."
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["status"] == status and history(fake) == []


def test_open_assignment_missing(fake):
    """없는 배정 ID는 "항목을 찾을 수 없습니다." 로 거절한다."""
    with pytest.raises(InvalidState) as e:
        db.open_assignment(STU_A, "CXR-999_sA")
    assert e.value.message == "항목을 찾을 수 없습니다."


GOOD_DRAFT = {"label": "pneumonia", "zones": ["LL", "RM", "RM"], "memo": "우중엽 음영",
              "processing": [{"algorithm": "clahe", "params": {"clip_limit": 2.0, "tile": 8}}],
              "roi": {"x": np.int64(10), "y": 20, "w": 30, "h": 20},
              "roi_source": {"algorithm": "clahe", "params": {"clip_limit": 2.0, "tile": 8}}}


def test_save_draft_overwrites_draft(fake):
    """임시 저장은 02 5장 필드로 덮어쓰고, 구역은 RU…LL 순서로 정리하고, ROI는 파이썬 정수로 저장한다."""
    seed_review(fake, status=IN_REVIEW, draft={"label": "normal", "memo": "예전"})
    db.save_draft(STU_A, "CXR-007_sA", GOOD_DRAFT)
    saved = fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["draft"]
    assert saved["label"] == "pneumonia" and saved["zones"] == ["RM", "LL"] and saved["memo"] == "우중엽 음영"
    assert saved["roi"] == {"x": 10, "y": 20, "w": 30, "h": 20} and type(saved["roi"]["x"]) is int
    assert saved["roi_source"] == GOOD_DRAFT["roi_source"] and saved["processing"] == GOOD_DRAFT["processing"]
    assert saved["saved_at"] is db.SERVER_TIME


def test_save_draft_without_label_or_roi(fake):
    """판단을 아직 안 골라도, ROI를 안 그려도 임시 저장할 수 있다. ROI가 없으면 기준 처리도 빈 값."""
    seed_review(fake, status=IN_REVIEW)
    db.save_draft(STU_A, "CXR-007_sA", {"label": None, "zones": [], "memo": "",
                                         "roi_source": {"algorithm": "median", "params": {"kernel": 3}}})
    saved = fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["draft"]
    assert saved["label"] is None and saved["roi"] == {} and saved["roi_source"] == {} and saved["processing"] == []


@pytest.mark.parametrize("status, error", [(ASSIGNED, InvalidState), (GRADED, InvalidState), (CANCELLED, PermissionDenied)])
def test_save_draft_only_in_review(fake, status, error):
    """판독 중이 아니면 임시 저장을 거절하고 아무것도 바꾸지 않는다 (03 4장)."""
    seed_review(fake, status=status, draft={"memo": "그대로"})
    with pytest.raises(error):
        db.save_draft(STU_A, "CXR-007_sA", GOOD_DRAFT)
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["draft"] == {"memo": "그대로"}


def test_save_draft_other_student_rejected(fake):
    """다른 학생의 배정에는 임시 저장할 수 없다."""
    seed_review(fake, status=IN_REVIEW)
    with pytest.raises(PermissionDenied):
        db.save_draft(STU_B2, "CXR-007_sA", GOOD_DRAFT)


@pytest.mark.parametrize("bad, message", [
    ({"roi": {"x": 60, "y": 0, "w": 10, "h": 10}}, "ROI가 영상 범위를 벗어났습니다."),
    ({"processing": [{"algorithm": "sobel", "params": {}}]}, "지원하지 않는 처리 방법입니다."),
    ({"label": "maybe"}, "잘못된 판단 값"),
    ({"zones": ["XX"]}, "잘못된 구역 값"),
])
def test_save_draft_rejects_bad_values(fake, bad, message):
    """영상 밖 ROI·잘못된 처리 설정·판단·구역은 저장하지 않는다 (05 9장 문구)."""
    seed_review(fake, status=IN_REVIEW, draft={"memo": "그대로"})
    with pytest.raises(ValueError, match=message):
        db.save_draft(STU_A, "CXR-007_sA", {**GOOD_DRAFT, **bad})
    assert fake.store[db.ASSIGNMENTS]["CXR-007_sA"]["draft"] == {"memo": "그대로"}


def test_list_processing_logs_only_mine_newest_first(fake):
    """같은 케이스의 처리 이력 중 내가 저장한 것만 최신순으로 돌려준다 (03 7장)."""
    seed_review(fake, status=IN_REVIEW)
    put(fake, db.PROCESSING_LOGS, "p1", {"case_id": "CXR-007", "created_by": "sA", "created_at": at(1)})
    put(fake, db.PROCESSING_LOGS, "p2", {"case_id": "CXR-007", "created_by": "sB", "created_at": at(2)})
    put(fake, db.PROCESSING_LOGS, "p3", {"case_id": "CXR-007", "created_by": "sA", "created_at": at(3)})
    put(fake, db.PROCESSING_LOGS, "p4", {"case_id": "CXR-008", "created_by": "sA", "created_at": at(4)})
    assert [r["id"] for r in db.list_processing_logs(STU_A, "CXR-007_sA")] == ["p3", "p1"]
    # 지도자는 그 배정의 실습생 이력을 본다 (S-04 10.3)
    assert [r["id"] for r in db.list_processing_logs(TEACHER, "CXR-007_sA")] == ["p3", "p1"]


def test_list_processing_logs_rejects_other_student(fake):
    """다른 학생의 배정 ID로는 처리 이력을 볼 수 없다."""
    seed_review(fake, status=IN_REVIEW)
    with pytest.raises(PermissionDenied):
        db.list_processing_logs(STU_B2, "CXR-007_sA")


# ---------------------------------------------------------------------------
# === B 구역 === 판독 리포트
# ---------------------------------------------------------------------------
def seed_report(fake, status=GRADED, with_attempt=True):
    """리포트 테스트 데이터."""
    seed_people(fake)
    put(fake, db.CASES, "CXR-007", {"status": CASE_READY, "view_position": "PA"})
    put(fake, db.ASSIGNMENTS, "CXR-007_sA", {"case_id": "CXR-007", "student_uid": "sA", "status": status})
    put(fake, db.ANSWER_KEYS, "CXR-007", {"label": "pneumonia", "zones": ["RM"], "history": [{"label": "normal"}]})
    put(fake, db.AI_RESULTS, "CXR-007", {"ai_label": "pneumonia", "boxes": [], "history": [{"zones": []}]})
    put(fake, db.FEEDBACK, "CXR-007_sA", {"comment": "좋아요", "author": "t1", "history": [{"comment": "처음"}]})
    if with_attempt:
        put(fake, db.ATTEMPTS, "a1", {"assignment_id": "CXR-007_sA", "attempt_no": 1, "label": "pneumonia"})
        put(fake, db.ATTEMPTS, "a2", {"assignment_id": "CXR-007_sA", "attempt_no": 2, "label": "normal"})


def test_report_for_student_hides_history(fake):
    """실습생에게는 history가 빠진다."""
    seed_report(fake)
    report = db.get_report(STU_A, "CXR-007_sA")
    assert report["attempt"]["id"] == "a2"  # 가장 큰 제출 차수
    assert report["case"]["view_position"] == "PA"
    assert report["student_name"] == "실습생A"
    assert report["answer"]["zones"] == ["RM"]
    assert report["feedback_author"] == "지도자"
    for key in ("answer", "ai", "feedback"):
        assert "history" not in report[key]


def test_report_for_teacher_keeps_history(fake):
    seed_report(fake)
    report = db.get_report(TEACHER, "CXR-007_sA")
    assert report["feedback"]["history"] == [{"comment": "처음"}]
    assert report["answer"]["history"] == [{"label": "normal"}]


def test_report_other_student_is_rejected(fake):
    seed_report(fake)
    with pytest.raises(PermissionDenied) as e:
        db.get_report(STU_B, "CXR-007_sA")
    assert e.value.message == "이 작업을 할 권한이 없습니다."


def test_report_before_submit_is_rejected_for_student(fake):
    """제출 전에는 실습생이 못 본다."""
    seed_report(fake, status=IN_REVIEW, with_attempt=False)
    with pytest.raises(InvalidState) as e:
        db.get_report(STU_A, "CXR-007_sA")
    assert e.value.message == "현재 상태(판독 중)에서는 할 수 없는 작업입니다."


def test_report_not_found(fake):
    """없는 배정이나 제출 전 배정."""
    seed_report(fake, status=IN_REVIEW, with_attempt=False)
    for user, target in ((TEACHER, "CXR-007_sA"), (STU_A, "CXR-999_sA")):
        with pytest.raises(InvalidState) as e:
            db.get_report(user, target)
        assert e.value.message == "항목을 찾을 수 없습니다."


# --- D: 처리 결과 [저장] (05 16.2, R-10) ---
CLAHE_PARAMS = {"clip_limit": 2.0, "tile": 8}
ROI_A = {"x": 10, "y": 10, "w": 20, "h": 20}


@pytest.fixture
def data_dir(monkeypatch, tmp_path):
    """영상 폴더를 pytest 임시 폴더로 바꾼다."""
    monkeypatch.setattr(db.storage, "PACS_DATA_DIR", tmp_path)
    return tmp_path


def logs(fake):
    """저장된 처리 이력 문서를 돌려준다."""
    return fake.store.get(db.PROCESSING_LOGS, {})


def saved_files(data_dir):
    """results/ 폴더에 있는 파일 이름을 돌려준다."""
    folder = data_dir / "results"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def seed_last_log(fake, created_by="sA", params=CLAHE_PARAMS, roi=ROI_A):
    """같은 케이스의 마지막 처리 이력 하나를 넣는다."""
    put(fake, db.PROCESSING_LOGS, "old", {"case_id": "CXR-007", "created_by": created_by, "algorithm": "clahe",
                                           "params": params, "roi": roi, "created_at": at(1)})


def test_save_processing_result_writes_png_and_log(fake, data_dir):
    """결과 PNG가 results/ 에 새로 생기고 처리 이력에 R-10 필드가 모두 남는다. 보기용 영상은 바뀌지 않는다."""
    seed_review(fake, status=IN_REVIEW)
    image = np.random.default_rng(1).integers(0, 256, (64, 64), dtype=np.uint8)
    before = image.copy()
    log_id = db.save_processing_result(STU_A, "CXR-007_sA", image, "clahe", CLAHE_PARAMS, ROI_A)
    doc = logs(fake)[log_id]
    assert doc["result_path"] == f"results/CXR-007_{log_id}.png"
    assert saved_files(data_dir) == [f"CXR-007_{log_id}.png"]
    result = db.storage.load_gray_image(doc["result_path"])
    assert np.array_equal(result, db.apply_processing(image, "clahe", CLAHE_PARAMS))
    assert doc["roi_stats"] == db.roi_stats(result, ROI_A)  # 처리 결과에서 잰다 (05 9장)
    assert {k: doc[k] for k in ("case_id", "created_by", "algorithm", "version", "params", "roi")} == {
        "case_id": "CXR-007", "created_by": "sA", "algorithm": "clahe", "version": db.PROCESSING_VERSION,
        "params": CLAHE_PARAMS, "roi": ROI_A}
    assert doc["created_at"] is db.SERVER_TIME
    assert np.array_equal(image, before)


def test_save_processing_result_without_roi(fake, data_dir):
    """ROI를 그리지 않았으면 roi·roi_stats 가 빈 값이다."""
    seed_review(fake, status=IN_REVIEW)
    log_id = db.save_processing_result(STU_A, "CXR-007_sA", VIEW, "median", {"kernel": 3}, {})
    assert logs(fake)[log_id]["roi"] == {} and logs(fake)[log_id]["roi_stats"] == {}


def test_save_processing_result_same_as_last_saves_nothing(fake, data_dir):
    """05 17장: 마지막 이력 clahe {clip_limit: 2.0, tile: 8}, ROI 같음 -> 저장하지 않는다."""
    seed_review(fake, status=IN_REVIEW)
    seed_last_log(fake)
    assert db.save_processing_result(STU_A, "CXR-007_sA", VIEW, "clahe", {"clip_limit": 2.0, "tile": 8}, ROI_A) is None
    assert list(logs(fake)) == ["old"] and saved_files(data_dir) == []


@pytest.mark.parametrize("params, roi", [
    ({"clip_limit": 3.0, "tile": 8}, ROI_A),
    (CLAHE_PARAMS, {"x": 10, "y": 10, "w": 21, "h": 20}),
    (CLAHE_PARAMS, {}),
])
def test_save_processing_result_saves_when_anything_differs(fake, data_dir, params, roi):
    """파라미터나 ROI 중 하나라도 마지막 이력과 다르면 새로 저장한다."""
    seed_review(fake, status=IN_REVIEW)
    seed_last_log(fake)
    assert db.save_processing_result(STU_A, "CXR-007_sA", VIEW, "clahe", params, roi) is not None
    assert len(logs(fake)) == 2


def test_save_processing_result_ignores_other_students_log(fake, data_dir):
    """다른 학생의 마지막 이력이 같은 설정이어도 내 것은 저장된다."""
    seed_review(fake, status=IN_REVIEW)
    seed_last_log(fake, created_by="sB")
    assert db.save_processing_result(STU_A, "CXR-007_sA", VIEW, "clahe", CLAHE_PARAMS, ROI_A) is not None


@pytest.mark.parametrize("user, status, error", [
    (STU_A, ASSIGNED, InvalidState),
    (STU_A, GRADED, InvalidState),
    (STU_B2, IN_REVIEW, PermissionDenied),
    (TEACHER, IN_REVIEW, PermissionDenied),
])
def test_save_processing_result_rejected_saves_nothing(fake, data_dir, user, status, error):
    """판독 중이 아니거나, 다른 학생·지도자면 거절되고 파일·기록이 남지 않는다 (03 3장)."""
    seed_review(fake, status=status)
    with pytest.raises(error):
        db.save_processing_result(user, "CXR-007_sA", VIEW, "clahe", CLAHE_PARAMS, ROI_A)
    assert logs(fake) == {} and saved_files(data_dir) == []


@pytest.mark.parametrize("params, roi, message", [
    ({"clip_limit": 9.0, "tile": 8}, ROI_A, "허용 범위를 벗어난 설정값입니다: clip_limit"),
    (CLAHE_PARAMS, {"x": 60, "y": 0, "w": 10, "h": 10}, "ROI가 영상 범위를 벗어났습니다."),
])
def test_save_processing_result_bad_settings_saves_nothing(fake, data_dir, params, roi, message):
    """잘못된 설정이나 영상 밖 ROI는 05 9장 문구로 거절되고 아무것도 저장되지 않는다."""
    seed_review(fake, status=IN_REVIEW)
    with pytest.raises(ValueError, match=message):
        db.save_processing_result(STU_A, "CXR-007_sA", VIEW, "clahe", params, roi)
    assert logs(fake) == {} and saved_files(data_dir) == []


def test_save_processing_result_deletes_png_when_log_fails(fake, data_dir, monkeypatch):
    """처리 이력 저장이 실패하면 방금 저장한 결과 PNG를 지운다 (05 16.2 ③)."""
    seed_review(fake, status=IN_REVIEW)

    def broken(fn, *args, **kwargs):
        """트랜잭션이 Firestore 오류로 실패하는 상황."""
        assert len(saved_files(data_dir)) == 1  # PNG는 기록보다 먼저 저장된다
        raise RuntimeError("firestore down")

    monkeypatch.setattr(db, "run_transaction", broken)
    with pytest.raises(RuntimeError):
        db.save_processing_result(STU_A, "CXR-007_sA", VIEW, "clahe", CLAHE_PARAMS, ROI_A)
    assert logs(fake) == {} and saved_files(data_dir) == []


# --- D: 비교 실험 케이스 읽기 (05 7.3) ---
def test_get_experiment_case_returns_view_and_answer(fake):
    """지도자 스크립트는 보기용 영상 경로·크기와 정답 판단·박스를 받는다."""
    seed_review(fake)
    fake.store[db.ANSWER_KEYS]["CXR-007"]["boxes"] = [{"x": 1, "y": 2, "w": 3, "h": 4}]
    assert db.get_experiment_case(TEACHER, "CXR-007") == {
        "case_id": "CXR-007", "view_path": "views/CXR-007.png", "width": 64, "height": 64,
        "label": "pneumonia", "boxes": [{"x": 1, "y": 2, "w": 3, "h": 4}]}


def test_get_experiment_case_rejects_student_and_missing(fake):
    """실습생은 정답을 볼 수 없고, 정답이 없는 케이스는 "항목을 찾을 수 없습니다."."""
    seed_review(fake)
    with pytest.raises(PermissionDenied):
        db.get_experiment_case(STU_A, "CXR-007")
    del fake.store[db.ANSWER_KEYS]["CXR-007"]
    with pytest.raises(InvalidState) as e:
        db.get_experiment_case(TEACHER, "CXR-007")
    assert e.value.message == "항목을 찾을 수 없습니다."
