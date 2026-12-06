import pytest

import pacs.status as r
from pacs.config import (
    ASSIGNED,
    CANCELLED,
    CASE_PENDING_ANSWER,
    CASE_READY,
    FEEDBACK_DONE,
    GRADED,
    IN_REVIEW,
)
from pacs.status import InvalidState, PermissionDenied

TEACHER = {"uid": "t1", "name": "지도자", "role": "instructor"}
STU_A = {"uid": "sA", "name": "실습생A", "role": "student"}
STU_B = {"uid": "sB", "name": "실습생B", "role": "student"}


def asg(status, student=STU_A):
    return {"case_id": "CXR-007", "student_uid": student["uid"], "status": status}


# 권한
def test_not_logged_in():
    with pytest.raises(PermissionDenied) as e:
        r.check_open(None, asg(ASSIGNED))
    assert e.value.message == "로그인이 필요합니다."


def test_student_cannot_register_or_assign():
    with pytest.raises(PermissionDenied):
        r.check_register_case(STU_A)
    with pytest.raises(PermissionDenied):
        r.check_assign(STU_A, CASE_READY, None)


def test_wrong_role_value_is_rejected():
    with pytest.raises(PermissionDenied):
        r.check_open({"uid": "x", "role": "admin"}, asg(ASSIGNED))


def test_student_opens_other_students_assignment():
    with pytest.raises(PermissionDenied) as e:
        r.check_open(STU_A, asg(ASSIGNED, STU_B))
    assert e.value.message == "이 작업을 할 권한이 없습니다."


def test_cancelled_assignment_is_hidden_from_student():
    with pytest.raises(PermissionDenied):
        r.check_open(STU_A, asg(CANCELLED))


def test_instructor_cannot_submit_for_student():
    with pytest.raises(PermissionDenied):
        r.check_submit(TEACHER, asg(IN_REVIEW), "normal")


# 공개 시점
def test_answer_hidden_before_submit():
    with pytest.raises(InvalidState) as e:
        r.check_view_answer(STU_A, asg(IN_REVIEW))
    assert e.value.message == "현재 상태(판독 중)에서는 할 수 없는 작업입니다."


def test_answer_visible_after_submit():
    r.check_view_answer(STU_A, asg(GRADED))
    r.check_view_answer(STU_A, asg(FEEDBACK_DONE))
    r.check_view_answer(TEACHER, asg(IN_REVIEW))


# 배정·재배정·취소
def test_assign_pending_answer_case():
    with pytest.raises(InvalidState) as e:
        r.check_assign(TEACHER, CASE_PENDING_ANSWER, None)
    assert e.value.message == "현재 상태(정답 대기)에서는 할 수 없는 작업입니다."


def test_assign_new():
    assert r.check_assign(TEACHER, CASE_READY, None).name == "배정"


def test_assign_duplicate():
    with pytest.raises(InvalidState) as e:
        r.check_assign(TEACHER, CASE_READY, asg(IN_REVIEW), "실습생A")
    assert e.value.message == "이미 이 케이스를 배정받은 학생입니다: 실습생A"


def test_reassign_cancelled():
    assert r.check_assign(TEACHER, CASE_READY, asg(CANCELLED)).name == "재배정"


def test_cancel_before_open():
    assert r.check_cancel(TEACHER, asg(ASSIGNED)).name == "배정 취소"


def test_cancel_in_review_rejected():
    with pytest.raises(InvalidState):
        r.check_cancel(TEACHER, asg(IN_REVIEW))


# 열기·제출
def test_first_open_moves_to_in_review_with_one_history():
    a = asg(ASSIGNED)
    t = r.check_open(STU_A, a)
    assert t.name == "처음 열람"
    history = [r.make_history("CXR-007_sA", a["status"], IN_REVIEW, STU_A["uid"])]
    assert len(history) == 1
    assert history[0]["from_status"] == ASSIGNED and history[0]["to_status"] == IN_REVIEW
    assert r.check_open(STU_A, asg(IN_REVIEW)) is None


def test_submit_ok():
    assert r.check_submit(STU_A, asg(IN_REVIEW), "normal").name == "제출"


def test_submit_twice():
    with pytest.raises(InvalidState) as e:
        r.check_submit(STU_A, asg(GRADED), "normal")
    assert e.value.message == "이미 제출된 과제입니다."


def test_submit_without_label():
    with pytest.raises(ValueError) as e:
        r.check_submit(STU_A, asg(IN_REVIEW), None)
    assert str(e.value) == "판단(정상 / 폐렴 의심)을 골라 주세요."


def test_draft_only_in_review():
    r.check_save_draft(STU_A, asg(IN_REVIEW))
    with pytest.raises(InvalidState):
        r.check_save_draft(STU_A, asg(GRADED))


# 정답
def test_confirm_answer():
    assert r.check_confirm_answer(TEACHER, CASE_PENDING_ANSWER, "normal", []).name == "정답 확정"
    with pytest.raises(ValueError) as e:
        r.check_confirm_answer(TEACHER, CASE_PENDING_ANSWER, "pneumonia", [])
    assert str(e.value) == "폐렴 의심이면 박스를 1개 이상 입력해 주세요."


def test_edit_answer_lock():
    r.check_edit_answer(TEACHER, CASE_PENDING_ANSWER, False)
    r.check_edit_answer(TEACHER, CASE_READY, False)
    with pytest.raises(InvalidState) as e:
        r.check_edit_answer(TEACHER, CASE_READY, True)
    assert e.value.message == "제출된 답안이 있어 정답을 고칠 수 없습니다."


# 피드백
def test_feedback_write_and_edit():
    assert r.check_feedback(TEACHER, asg(GRADED), "좋아요").name == "코멘트 저장"
    assert r.check_feedback(TEACHER, asg(FEEDBACK_DONE), "수정") is None
    with pytest.raises(ValueError) as e:
        r.check_feedback(TEACHER, asg(GRADED), "   ")
    assert str(e.value) == "코멘트를 입력하세요."
    with pytest.raises(InvalidState):
        r.check_feedback(TEACHER, asg(IN_REVIEW), "x")


# 표에 없는 전환
@pytest.mark.parametrize("frm,to", [
    (IN_REVIEW, CANCELLED),
    (GRADED, IN_REVIEW),
    (CANCELLED, IN_REVIEW),
    (ASSIGNED, GRADED),
    (GRADED, GRADED),
])
def test_transition_not_in_table(frm, to):
    with pytest.raises(InvalidState):
        r.check_transition(STU_A, frm, to)
