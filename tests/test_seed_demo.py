# 시연 데이터 준비 스크립트 테스트 (R-26, 02 데이터 명세서 11장)
import random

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
