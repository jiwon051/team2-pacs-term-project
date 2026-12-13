# 시연 데이터 준비 스크립트 테스트 (R-26, 02 데이터 명세서 11장)
import random
from datetime import datetime, timezone

import numpy as np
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
    SEED_INSTRUCTOR,
    SEED_STUDENTS,
    ZONES,
)
from pacs.grading import boxes_zones
from pacs.status import InvalidState, PermissionDenied
from scripts import seed_demo as sd
from tests.test_db import FakeDB, fake_transactional

INSTRUCTOR = {"uid": "uid_inst1", "role": ROLE_INSTRUCTOR}
STUDENT = {"uid": "uid_stuA", "role": ROLE_STUDENT}
BOX = {"x": 180, "y": 420, "w": 200, "h": 260}


def make_truth(n_pneumonia=15, n_normal=15):
    """CSV 순서처럼 폐렴 의심·정상이 번갈아 나오는 {patientId: 박스 목록} 을 만든다."""
    truth = {}
    for i in range(max(n_pneumonia, n_normal)):
        if i < n_pneumonia:
            truth[f"p{i:02d}"] = [dict(BOX)]
        if i < n_normal:
            truth[f"n{i:02d}"] = []
    return truth


@pytest.fixture
def fake(monkeypatch):
    """가짜 Firestore를 연결한다."""
    f = FakeDB()
    monkeypatch.setattr(db, "_db", f)
    monkeypatch.setattr(db, "_transactional", fake_transactional)
    return f


# ---------------------------------------------------------------------------
# 케이스 나누기: 접수 26 · 정답 대기 2 · 시연 중 업로드 2
# ---------------------------------------------------------------------------
def test_split_cases_counts_and_labels():
    """정답 대기·업로드는 각각 폐렴 의심 1 · 정상 1이고 나머지 26개가 접수다."""
    truth = make_truth()
    groups = sd.split_cases(truth)
    assert len(groups[sd.READY]) == 26
    for key in (sd.PENDING, sd.UPLOAD):
        labels = sorted(bool(truth[pid]) for pid in groups[key])
        assert labels == [False, True]
    all_ids = groups[sd.READY] + groups[sd.PENDING] + groups[sd.UPLOAD]
    assert sorted(all_ids) == sorted(truth)


def test_split_cases_takes_last_of_each_label_for_upload():
    """판단마다 맨 뒤 케이스는 업로드, 그 바로 앞은 정답 대기, 접수는 CSV 순서를 지킨다."""
    groups = sd.split_cases(make_truth())
    assert groups[sd.UPLOAD] == ["p14", "n14"]
    assert groups[sd.PENDING] == ["p13", "n13"]
    assert groups[sd.READY][:2] == ["p00", "n00"]


def test_split_cases_rejects_wrong_count():
    """접수가 26개가 아니면 멈춘다."""
    with pytest.raises(ValueError):
        sd.split_cases(make_truth(14, 15))


# ---------------------------------------------------------------------------
# 학생별 배정 계획: 피드백 완료 10 · 채점 완료 10 · 배정 3 · 판독 중 1 · 배정 안 함 2
# ---------------------------------------------------------------------------
def test_plan_assignments_counts_per_student():
    """실습생마다 상태별 개수가 데이터 명세서 11장과 같고 케이스가 겹치지 않는다."""
    ready = sd.split_cases(make_truth())[sd.READY]
    plans = sd.plan_assignments(ready, 3)
    assert len(plans) == 3
    for plan in plans:
        counts = {k: len(v) for k, v in plan.items()}
        assert counts == {FEEDBACK_DONE: 10, GRADED: 10, ASSIGNED: 3, IN_REVIEW: 1, sd.UNASSIGNED: 2}
        ids = [pid for v in plan.values() for pid in v]
        assert sorted(ids) == sorted(ready)


def test_plan_assignments_total_mock_and_spread():
    """모의 판독 리포트는 모두 60개이고, 학생마다 고른 케이스가 다르다."""
    ready = sd.split_cases(make_truth())[sd.READY]
    plans = sd.plan_assignments(ready, 3)
    assert sum(len(p[FEEDBACK_DONE]) + len(p[GRADED]) for p in plans) == 60
    assert len({tuple(p[sd.UNASSIGNED]) for p in plans}) == 3


def test_plan_assignments_same_input_same_plan():
    """같은 입력이면 같은 계획이 나온다."""
    ready = sd.split_cases(make_truth())[sd.READY]
    assert sd.plan_assignments(ready, 3) == sd.plan_assignments(ready, 3)


# ---------------------------------------------------------------------------
# 모의 답안·피드백 코멘트
# ---------------------------------------------------------------------------
def test_mock_answer_always_correct_when_accuracy_one():
    """정답률 1이면 정답과 같은 판단·구역을 낸다."""
    rng = random.Random(1)
    answer = sd.mock_answer(rng, LABEL_PNEUMONIA, ["RM"], 1.0)
    assert answer == {"label": LABEL_PNEUMONIA, "zones": ["RM"], "memo": sd.MOCK_MEMOS[LABEL_PNEUMONIA]}


@pytest.mark.parametrize("truth_label, truth_zones", [(LABEL_PNEUMONIA, ["RM"]), (LABEL_NORMAL, [])])
def test_mock_answer_always_wrong_when_accuracy_zero(truth_label, truth_zones):
    """정답률 0이면 판단이나 구역 중 하나는 틀리고, 구역은 코드 값만 쓴다."""
    rng = random.Random(2)
    for _ in range(20):
        answer = sd.mock_answer(rng, truth_label, truth_zones, 0.0)
        assert (answer["label"], answer["zones"]) != (truth_label, truth_zones)
        assert set(answer["zones"]) <= set(ZONES)
        assert answer["memo"] == sd.MOCK_MEMOS[answer["label"]]
        if answer["label"] == LABEL_NORMAL:
            assert answer["zones"] == []


def test_mock_answer_same_seed_same_answers():
    """난수 시작값이 같으면 같은 답안이 나온다."""
    def run():
        """같은 시작값으로 답안 10개를 만든다."""
        rng = random.Random(7)
        return [sd.mock_answer(rng, LABEL_PNEUMONIA, ["RU", "RM"], 0.5) for _ in range(10)]
    assert run() == run()


def test_feedback_comment_by_correctness():
    """판단·구역이 모두 맞으면 칭찬 문구, 아니면 다시 보라는 문구를 고른다."""
    right = {"label": LABEL_PNEUMONIA, "zones": ["RM"]}
    wrong = {"label": LABEL_PNEUMONIA, "zones": ["LL"]}
    assert sd.feedback_comment(right, LABEL_PNEUMONIA, ["RM"]) == sd.FEEDBACK_CORRECT
    assert sd.feedback_comment(wrong, LABEL_PNEUMONIA, ["RM"]) == sd.FEEDBACK_WRONG


def test_find_dicom_searches_subfolders(tmp_path):
    """원본 폴더 아래 하위 폴더에 있는 {patientId}.dcm 도 찾고, 없으면 None."""
    sub = tmp_path / "selected_30_dcm"
    sub.mkdir()
    (sub / "p00.dcm").write_bytes(b"x")
    assert sd.find_dicom(tmp_path, "p00") == sub / "p00.dcm"
    assert sd.find_dicom(tmp_path, "nope") is None


# ---------------------------------------------------------------------------
# db A 구역: users 문서 쓰기, 모의 표시
# ---------------------------------------------------------------------------
def test_save_user_writes_users_doc(fake):
    """users/{uid} 에 name·email·role 을 쓴다."""
    db.save_user(INSTRUCTOR, "uid_stuA", "실습생A", "a@test.com", ROLE_STUDENT)
    assert fake.store[db.USERS]["uid_stuA"] == {"name": "실습생A", "email": "a@test.com", "role": ROLE_STUDENT}


def test_save_user_rejects_student_and_bad_role(fake):
    """실습생이 부르면 PermissionDenied, 역할 코드가 아니면 ValueError."""
    with pytest.raises(PermissionDenied):
        db.save_user(STUDENT, "uid_x", "x", "x@test.com", ROLE_STUDENT)
    with pytest.raises(ValueError):
        db.save_user(INSTRUCTOR, "uid_x", "x", "x@test.com", "admin")
    assert db.USERS not in fake.store


def test_mark_mock_attempt_sets_is_mock(fake):
    """제출된 판독 리포트의 is_mock 을 참으로 바꾸고 다른 필드는 그대로 둔다."""
    fake.store[db.ATTEMPTS] = {"att1": {"is_mock": False, "attempt_no": 1}}
    db.mark_mock_attempt(INSTRUCTOR, "att1")
    assert fake.store[db.ATTEMPTS]["att1"] == {"is_mock": True, "attempt_no": 1}


def test_mark_mock_attempt_missing_or_student(fake):
    """없는 판독 리포트는 InvalidState, 실습생이 부르면 PermissionDenied."""
    with pytest.raises(InvalidState):
        db.mark_mock_attempt(INSTRUCTOR, "nope")
    fake.store[db.ATTEMPTS] = {"att1": {"is_mock": False}}
    with pytest.raises(PermissionDenied):
        db.mark_mock_attempt(STUDENT, "att1")
    assert fake.store[db.ATTEMPTS]["att1"]["is_mock"] is False


# ---------------------------------------------------------------------------
# 계정 만들기
# ---------------------------------------------------------------------------
def test_create_accounts_makes_one_instructor_three_students(fake, monkeypatch):
    """지도자 1 · 실습생 3 계정의 users 문서가 역할과 함께 만들어진다 (R-26)."""
    monkeypatch.setattr(sd.auth, "create_account", lambda email, pw, name: f"uid_{email}")
    instructor, students = sd.create_accounts("pw1234")
    users = fake.store[db.USERS]
    assert len(users) == 4
    assert users[instructor["uid"]]["role"] == ROLE_INSTRUCTOR
    assert users[instructor["uid"]]["name"] == SEED_INSTRUCTOR["name"]
    assert [users[s["uid"]]["role"] for s in students] == [ROLE_STUDENT] * 3
    assert [s["name"] for s in students] == [s["name"] for s in SEED_STUDENTS]


def test_main_stops_without_password(monkeypatch, tmp_path):
    """TEST_PASSWORD 가 없으면 계정을 만들지 않고 1을 돌려준다."""
    monkeypatch.setattr(sd, "TEST_PASSWORD", "")
    called = []
    monkeypatch.setattr(sd, "create_accounts", lambda pw: called.append(pw))
    assert sd.main([str(tmp_path)]) == 1
    assert called == []


def test_mock_answer_all_zones_truth_does_not_crash():
    """정답 구역이 6칸 모두여도 틀린 답안을 만들 수 있다 (다른 구역이 없으면 판단을 틀린다)."""
    rng = random.Random(3)
    for _ in range(20):
        answer = sd.mock_answer(rng, LABEL_PNEUMONIA, list(ZONES), 0.0)
        assert answer["label"] == LABEL_NORMAL


def test_plan_assignments_rotates_even_with_many_students():
    """학생 수가 접수 케이스보다 많아도 시작 위치가 학생마다 옮겨진다."""
    ready = [f"c{i:02d}" for i in range(26)]
    plans = sd.plan_assignments(ready, 30)
    assert len({tuple(p[FEEDBACK_DONE]) for p in plans}) > 1


# ---------------------------------------------------------------------------
# 2단계: 케이스·정답·배정·모의 판독 리포트·피드백 (가짜 Firestore + 실제 데이터 함수)
# ---------------------------------------------------------------------------
VIEW = np.full((1024, 1024), 100, dtype=np.uint8)
SEED_STUDENT_USERS = [{"uid": f"uid_stu{c}", "role": ROLE_STUDENT, "name": f"실습생{c}"} for c in "ABC"]
SEED_INSTRUCTOR_USER = {"uid": "uid_inst1", "role": ROLE_INSTRUCTOR, "name": "지도자1"}


@pytest.fixture
def seeded(fake, monkeypatch, tmp_path):
    """케이스 등록·영상 읽기만 가짜로 바꾸고 2단계 전체를 실행한다. (가짜 DB, 케이스 표)"""
    monkeypatch.setattr(db, "SERVER_TIME", datetime(2026, 12, 13, tzinfo=timezone.utc))  # 가짜 DB는 서버 시각을 채우지 않는다
    for u in SEED_STUDENT_USERS:
        db.save_user(SEED_INSTRUCTOR_USER, u["uid"], u["name"], f"{u['uid']}@test", ROLE_STUDENT)

    def fake_register(user, source, *args, **kwargs):
        """케이스 문서만 정답 대기로 만든다 (파일·AI 없음)."""
        if any(c.get("source_path") == str(source) for c in fake.store.get(db.CASES, {}).values()):
            raise sd.DicomValidationError("dup", code=sd.DUPLICATE_CODE)
        case_id = f"CXR-{len(fake.store.get(db.CASES, {})) + 1:03d}"
        fake.store.setdefault(db.CASES, {})[case_id] = {
            "status": db.CASE_PENDING_ANSWER, "width": 1024, "height": 1024,
            "view_path": f"views/{case_id}.png", "source_path": str(source),
        }
        return {"case_id": case_id, "view_path": f"views/{case_id}.png"}

    monkeypatch.setattr(db, "register_case", fake_register)
    monkeypatch.setattr(sd.storage, "load_gray_image", lambda path, base_dir=None: VIEW)
    truth = make_truth()
    for pid in truth:
        (tmp_path / f"{pid}.dcm").write_bytes(b"x")
    groups = sd.split_cases(truth)
    cases = sd.register_cases(SEED_INSTRUCTOR_USER, tmp_path, groups, truth)
    plans = sd.plan_assignments(groups[sd.READY], len(SEED_STUDENT_USERS))
    rng = random.Random(0)
    for student, plan, accuracy in zip(SEED_STUDENT_USERS, plans, (0.85, 0.70, 0.55)):
        sd.seed_student(SEED_INSTRUCTOR_USER, student, plan, cases, rng, accuracy)
    marked = sd.mark_all_mock(SEED_INSTRUCTOR_USER, SEED_STUDENT_USERS)
    return {"fake": fake, "cases": cases, "groups": groups, "truth": truth, "tmp": tmp_path, "marked": marked}


def test_register_cases_ready_with_answer_and_pending_without(seeded):
    """접수 26은 RSNA 박스로 정답(ai_draft_used 거짓), 정답 대기 2는 정답 없음, 업로드 2는 등록 안 함."""
    store, groups = seeded["fake"].store, seeded["groups"]
    statuses = [c["status"] for c in store[db.CASES].values()]
    assert statuses.count(db.CASE_READY) == 26 and statuses.count(db.CASE_PENDING_ANSWER) == 2
    assert len(store[db.ANSWER_KEYS]) == 26
    assert all(a["ai_draft_used"] is False for a in store[db.ANSWER_KEYS].values())
    pending_ids = {seeded["cases"][p]["case_id"] for p in groups[sd.PENDING]}
    assert not pending_ids & set(store[db.ANSWER_KEYS])
    assert not set(groups[sd.UPLOAD]) & set(seeded["cases"])
    assert [c["case_id"] for c in seeded["cases"].values()] == [f"CXR-{i:03d}" for i in range(1, 29)]  # CSV 순서


def test_register_cases_zones_from_answer_boxes(seeded):
    """모의 답안에 쓰는 정답 구역은 정답 문서의 구역(박스로 계산)과 같고, 정상은 빈 목록이다."""
    cases, store = seeded["cases"], seeded["fake"].store
    expected = boxes_zones([BOX], 1024, 1024)
    for pid in seeded["groups"][sd.READY]:
        case = cases[pid]
        assert case["zones"] == store[db.ANSWER_KEYS][case["case_id"]]["zones"]
        assert case["zones"] == (expected if case["label"] == LABEL_PNEUMONIA else [])


def test_seed_student_status_counts(seeded):
    """실습생마다 피드백 완료 10 · 채점 완료 10 · 배정 3 · 판독 중 1, 배정 안 함 2는 문서가 없다."""
    assignments = seeded["fake"].store[db.ASSIGNMENTS].values()
    for student in SEED_STUDENT_USERS:
        mine = [a["status"] for a in assignments if a["student_uid"] == student["uid"]]
        assert len(mine) == 24
        assert {s: mine.count(s) for s in set(mine)} == {FEEDBACK_DONE: 10, GRADED: 10, ASSIGNED: 3, IN_REVIEW: 1}


def test_mock_attempts_marked_and_answers_locked(seeded):
    """모의 판독 리포트 60개가 모두 is_mock 참·attempt_no 1이고, 리포트가 있는 케이스는 정답이 잠긴다."""
    store = seeded["fake"].store
    attempts = list(store[db.ATTEMPTS].values())
    assert len(attempts) == 60 and seeded["marked"] == 60
    assert all(a["is_mock"] is True and a["attempt_no"] == 1 for a in attempts)
    for case_id in {a["case_id"] for a in attempts}:
        assert store[db.ANSWER_KEYS][case_id]["locked"] is True


def test_feedback_comments_and_in_review_draft(seeded):
    """피드백 30개는 모의 코멘트 두 문구 중 하나, 판독 중 임시 저장은 메모만 있고 판단은 비어 있다."""
    store = seeded["fake"].store
    assert len(store[db.FEEDBACK]) == 30
    assert {f["comment"] for f in store[db.FEEDBACK].values()} <= {sd.FEEDBACK_CORRECT, sd.FEEDBACK_WRONG}
    drafts = [a["draft"] for a in store[db.ASSIGNMENTS].values() if a["status"] == IN_REVIEW]
    assert len(drafts) == 3
    assert all(d["memo"] == sd.IN_REVIEW_MEMO and d["label"] is None for d in drafts)


def test_mark_all_mock_marks_only_missing(seeded):
    """is_mock 이 빠진 리포트만 다시 표시하고 개수를 돌려준다."""
    store = seeded["fake"].store
    some = list(store[db.ATTEMPTS])[:2]
    for attempt_id in some:
        store[db.ATTEMPTS][attempt_id]["is_mock"] = False
    assert sd.mark_all_mock(SEED_INSTRUCTOR_USER, SEED_STUDENT_USERS) == 2
    assert all(a["is_mock"] is True for a in store[db.ATTEMPTS].values())


def test_register_cases_again_stops_with_notice(seeded):
    """초기화 없이 다시 등록하면 AlreadySeeded(안내 문구)로 멈추고 케이스가 늘지 않는다."""
    store = seeded["fake"].store
    with pytest.raises(sd.AlreadySeeded, match="이미 시드한 데이터가 있습니다"):
        sd.register_cases(SEED_INSTRUCTOR_USER, seeded["tmp"], seeded["groups"], seeded["truth"])
    assert len(store[db.CASES]) == 28


def test_main_prints_notice_when_already_seeded(monkeypatch, tmp_path, capsys):
    """main 은 이미 시드한 데이터가 있으면 안내 한 줄을 출력하고 1을 돌려준다."""
    monkeypatch.setattr(sd, "TEST_PASSWORD", "pw1234")
    truth = make_truth()
    monkeypatch.setattr(sd, "load_truth", lambda path: truth)
    monkeypatch.setattr(sd, "find_dicom", lambda demo_dir, pid: tmp_path / f"{pid}.dcm")
    monkeypatch.setattr(sd, "create_accounts", lambda pw: (SEED_INSTRUCTOR_USER, SEED_STUDENT_USERS))

    def already(*args):
        """초기화하지 않은 상태처럼 멈춘다."""
        raise sd.AlreadySeeded(sd.MSG_ALREADY_SEEDED)

    monkeypatch.setattr(sd, "register_cases", already)
    assert sd.main([str(tmp_path)]) == 1
    assert capsys.readouterr().out.strip().endswith(sd.MSG_ALREADY_SEEDED)
