# 실행: python -m pytest -v
import pytest

import rules as r
from rules import RuleError

TEACHER = {"uid": "t1", "email": "teacher1@test.com", "name": "지도자", "role": "instructor"}
STU_A = {"uid": "sA", "email": "student1@test.com", "name": "실습생 1", "role": "student"}
STU_B = {"uid": "sB", "email": "student2@test.com", "name": "실습생 2", "role": "student"}


def asg(status, student=STU_A):
    return {"case_id": "CXR-007", "student_uid": student["uid"], "status": status}


def code_of(fn, *args, **kwargs):
    with pytest.raises(RuleError) as e:
        fn(*args, **kwargs)
    return e.value.code


# P1~P14
def test_p1_not_logged_in_list():
    assert code_of(r.check_list_cases, None) == "NOT_LOGGED_IN"


def test_p2_student_register_or_assign():
    assert code_of(r.check_register_case, STU_A) == "FORBIDDEN_ROLE"
    assert code_of(r.check_assign, STU_A, r.READY, False) == "FORBIDDEN_ROLE"


def test_p3_student_opens_other_students_assignment():
    assert code_of(r.check_open, STU_A, asg(r.ASSIGNED, STU_B)) == "NOT_ASSIGNED"


def test_p4_answer_hidden_in_review():
    assert code_of(r.check_view_answer, STU_A, asg(r.IN_REVIEW)) == "ANSWER_HIDDEN"


def test_p5_answer_visible_after_graded():
    r.check_view_answer(STU_A, asg(r.GRADED))
    r.check_view_answer(STU_A, asg(r.FEEDBACK_DONE))


def test_p6_assign_pending_answer_case():
    assert code_of(r.check_assign, TEACHER, r.PENDING_ANSWER, False) == "INVALID_STATE"


def test_p7_duplicate_assign():
    assert code_of(r.check_assign, TEACHER, r.READY, True) == "ALREADY_ASSIGNED"


def test_p8_first_open_moves_to_in_review_with_one_history():
    a = asg(r.ASSIGNED)
    t = r.check_open(STU_A, a)
    assert t.no == "T4"
    history = [r.make_history("CXR-007_sA", a["status"], r.IN_REVIEW, STU_A["uid"], f"{t.no} 첫 열람")]
    assert len(history) == 1
    assert history[0]["from_status"] == "assigned" and history[0]["to_status"] == "in_review"
    # 두 번째 열기
    assert r.check_open(STU_A, asg(r.IN_REVIEW)) is None


def test_p9_submit_twice():
    assert r.check_submit(STU_A, asg(r.IN_REVIEW), "normal").no == "T5"
    assert code_of(r.check_submit, STU_A, asg(r.GRADED), "normal") == "INVALID_TRANSITION"


def test_p10_submit_without_label():
    assert code_of(r.check_submit, STU_A, asg(r.IN_REVIEW), None) == "MISSING_LABEL"


def test_p11_cancel_in_review():
    assert code_of(r.check_cancel, TEACHER, asg(r.IN_REVIEW)) == "INVALID_STATE"


def test_p12_edit_answer_after_submission():
    assert code_of(r.check_edit_answer, TEACHER, r.READY, 1) == "ANSWER_LOCKED"


def test_p13_instructor_submits_for_student():
    assert code_of(r.check_submit, TEACHER, asg(r.IN_REVIEW), "normal") == "FORBIDDEN_ROLE"


def test_p14_transition_not_in_table():
    assert code_of(r.check_transition, STU_A, r.ASSIGNED, r.GRADED) == "INVALID_TRANSITION"


# 추가 확인
def test_cancel_before_open_ok():
    assert r.check_cancel(TEACHER, asg(r.ASSIGNED)).no == "T7"


def test_student_cannot_open_cancelled():
    assert code_of(r.check_open, STU_A, asg(r.CANCELLED)) == "INVALID_STATE"


def test_confirm_answer_pneumonia_needs_box():
    assert code_of(r.check_confirm_answer, TEACHER, r.PENDING_ANSWER, "pneumonia", []) == "MISSING_LABEL"
    assert r.check_confirm_answer(TEACHER, r.PENDING_ANSWER, "pneumonia", [(10, 10, 50, 50)]).no == "T2"
    assert r.check_confirm_answer(TEACHER, r.PENDING_ANSWER, "normal", []).no == "T2"


def test_edit_answer_rules():
    r.check_edit_answer(TEACHER, r.PENDING_ANSWER, 0)
    r.check_edit_answer(TEACHER, r.READY, 0)


def test_feedback_write_and_edit():
    assert r.check_feedback(TEACHER, asg(r.GRADED), "좋아요").no == "T6"
    assert r.check_feedback(TEACHER, asg(r.FEEDBACK_DONE), "수정") is None
    assert code_of(r.check_feedback, TEACHER, asg(r.GRADED), "  ") == "EMPTY_COMMENT"
    assert code_of(r.check_feedback, TEACHER, asg(r.IN_REVIEW), "x") == "INVALID_STATE"


def test_draft_only_in_review():
    r.check_save_draft(STU_A, asg(r.IN_REVIEW))
    assert code_of(r.check_save_draft, STU_A, asg(r.ASSIGNED)) == "INVALID_STATE"


def test_retry_t8_disabled_by_default():
    assert code_of(r.check_transition, STU_A, r.GRADED, r.IN_REVIEW) == "INVALID_TRANSITION"
    assert r.check_transition(STU_A, r.GRADED, r.IN_REVIEW, enable_retry=True).no == "T8"


def test_instructor_sees_everything():
    assert r.check_list_cases(TEACHER) == "all"
    assert r.check_list_cases(STU_A) == "mine"
    r.check_view_answer(TEACHER, asg(r.IN_REVIEW))


def test_error_has_korean_message():
    with pytest.raises(RuleError) as e:
        r.check_list_cases(None)
    assert e.value.message == "로그인이 필요합니다"
