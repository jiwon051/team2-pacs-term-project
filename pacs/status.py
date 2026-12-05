# 상태·권한 규칙 검사 (DB 접근 없음)
# 검사 순서: 로그인 -> 역할/본인 배정 -> 상태
# 규칙 위반 시 RuleError 발생
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# 코드 값 (용어 사전)
STUDENT = "student"
INSTRUCTOR = "instructor"

PENDING_ANSWER = "pending_answer"
READY = "ready"
ASSIGNED = "assigned"
IN_REVIEW = "in_review"
GRADED = "graded"
FEEDBACK_DONE = "feedback_done"
CANCELLED = "cancelled"

STATUS_LABEL_KO = {
    PENDING_ANSWER: "정답 대기",
    READY: "접수",
    ASSIGNED: "배정",
    IN_REVIEW: "판독 중",
    GRADED: "채점 완료",
    FEEDBACK_DONE: "피드백 완료",
    CANCELLED: "취소됨",
}

LABELS = {"normal": "정상", "pneumonia": "폐렴 의심"}
ZONES = ("RU", "RM", "RL", "LU", "LM", "LL")

# 거절 코드
ERROR_TEXT = {
    "NOT_LOGGED_IN": "로그인이 필요합니다",
    "FORBIDDEN_ROLE": "이 작업을 할 권한이 없습니다",
    "NOT_ASSIGNED": "배정된 케이스가 아닙니다",
    "INVALID_STATE": "지금 단계에서는 할 수 없습니다",
    "INVALID_TRANSITION": "이미 처리된 작업입니다",
    "ALREADY_ASSIGNED": "이미 배정된 실습생입니다",
    "ANSWER_HIDDEN": "제출 후에 확인할 수 있습니다",
    "ANSWER_LOCKED": "제출된 답안이 있어 정답을 고칠 수 없습니다",
    "MISSING_LABEL": "판단을 선택하세요",
    # 문서에 없음, 팀 확인 필요
    "EMPTY_COMMENT": "코멘트를 입력하세요",
}


class RuleError(Exception):
    def __init__(self, code: str):
        self.code = code
        self.message = ERROR_TEXT.get(code, code)
        super().__init__(f"{code}: {self.message}")


# 상태 전이표 T1~T8
@dataclass(frozen=True)
class Transition:
    no: str
    unit: str
    role: str


TRANSITIONS = {
    (None, PENDING_ANSWER): Transition("T1", "case", INSTRUCTOR),
    (PENDING_ANSWER, READY): Transition("T2", "case", INSTRUCTOR),
    (None, ASSIGNED): Transition("T3", "assignment", INSTRUCTOR),
    (ASSIGNED, IN_REVIEW): Transition("T4", "assignment", STUDENT),
    (IN_REVIEW, GRADED): Transition("T5", "assignment", STUDENT),
    (GRADED, FEEDBACK_DONE): Transition("T6", "assignment", INSTRUCTOR),
    (ASSIGNED, CANCELLED): Transition("T7", "assignment", INSTRUCTOR),
    # T8 재풀이는 확장 기능이라 기본은 막음
    (GRADED, IN_REVIEW): Transition("T8", "assignment", STUDENT),
    (FEEDBACK_DONE, IN_REVIEW): Transition("T8", "assignment", STUDENT),
}


# 기본 검문소 3개
def check_login(user: Optional[dict]) -> dict:
    if not user or not user.get("uid"):
        raise RuleError("NOT_LOGGED_IN")
    return user


def check_role(user: Optional[dict], *roles: str) -> dict:
    check_login(user)
    if user.get("role") not in roles:
        raise RuleError("FORBIDDEN_ROLE")
    return user


def check_owner(user: dict, assignment: dict) -> None:
    # 학생은 본인 배정만
    if user["role"] == STUDENT and assignment.get("student_uid") != user["uid"]:
        raise RuleError("NOT_ASSIGNED")


def check_transition(user: Optional[dict], from_status: Optional[str], to_status: str,
                     *, enable_retry: bool = False) -> Transition:
    check_login(user)
    t = TRANSITIONS.get((from_status, to_status))
    if t is None:  # 표에 없는 전환
        raise RuleError("INVALID_TRANSITION")
    if user["role"] != t.role:
        raise RuleError("FORBIDDEN_ROLE")
    if t.no == "T8" and not enable_retry:
        raise RuleError("INVALID_TRANSITION")
    return t


def make_history(target_id: str, from_status: Optional[str], to_status: str,
                 by: str, reason: str, at=None) -> dict:
    # at은 저장할 때 서버 시간으로
    return {"target_id": target_id, "from_status": from_status,
            "to_status": to_status, "by": by, "at": at, "reason": reason}


def assignment_id(case_id: str, student_uid: str) -> str:
    return f"{case_id}_{student_uid}"


# 동작별 규칙
def check_list_cases(user: Optional[dict]) -> str:
    check_role(user, STUDENT, INSTRUCTOR)
    return "all" if user["role"] == INSTRUCTOR else "mine"


def check_register_case(user: Optional[dict]) -> Transition:
    # T1
    return check_transition(user, None, PENDING_ANSWER)


def check_confirm_answer(user: Optional[dict], case_status: str,
                         label: Optional[str], boxes: Optional[list]) -> Transition:
    # T2, 폐렴이면 박스 필요
    check_role(user, INSTRUCTOR)
    if case_status != PENDING_ANSWER:
        raise RuleError("INVALID_STATE")
    if label not in LABELS or (label == "pneumonia" and not boxes):
        raise RuleError("MISSING_LABEL")
    return check_transition(user, PENDING_ANSWER, READY)


def check_edit_answer(user: Optional[dict], case_status: str, submitted_count: int) -> None:
    # ready 이후에는 제출 답안 없을 때만 수정 가능
    check_role(user, INSTRUCTOR)
    if case_status != PENDING_ANSWER and submitted_count > 0:
        raise RuleError("ANSWER_LOCKED")


def check_assign(user: Optional[dict], case_status: str, already_assigned: bool) -> Transition:
    # T3
    check_role(user, INSTRUCTOR)
    if case_status != READY:
        raise RuleError("INVALID_STATE")
    if already_assigned:
        raise RuleError("ALREADY_ASSIGNED")
    return check_transition(user, None, ASSIGNED)


def check_cancel(user: Optional[dict], assignment: dict) -> Transition:
    # T7, 학생이 열기 전에만
    check_role(user, INSTRUCTOR)
    if assignment["status"] != ASSIGNED:
        raise RuleError("INVALID_STATE")
    return check_transition(user, ASSIGNED, CANCELLED)


def check_open(user: Optional[dict], assignment: dict) -> Optional[Transition]:
    # 처음 열면 T4, 이미 열었으면 None
    check_role(user, STUDENT, INSTRUCTOR)
    check_owner(user, assignment)
    status = assignment["status"]
    if user["role"] == STUDENT:
        if status == CANCELLED:
            raise RuleError("INVALID_STATE")
        if status == ASSIGNED:
            return check_transition(user, ASSIGNED, IN_REVIEW)
    return None


def check_save_draft(user: Optional[dict], assignment: dict) -> None:
    check_role(user, STUDENT)
    check_owner(user, assignment)
    if assignment["status"] != IN_REVIEW:
        raise RuleError("INVALID_STATE")


def check_submit(user: Optional[dict], assignment: dict, label: Optional[str]) -> Transition:
    # T5 (DB에서는 트랜잭션 안에서 호출)
    check_login(user)
    if user["role"] == STUDENT:
        check_owner(user, assignment)
    t = check_transition(user, assignment["status"], GRADED)
    if label not in LABELS:
        raise RuleError("MISSING_LABEL")
    return t


def check_view_answer(user: Optional[dict], assignment: Optional[dict] = None) -> None:
    check_role(user, STUDENT, INSTRUCTOR)
    if user["role"] == INSTRUCTOR:
        return
    if assignment is None:
        raise RuleError("NOT_ASSIGNED")
    check_owner(user, assignment)
    if assignment["status"] not in (GRADED, FEEDBACK_DONE):
        raise RuleError("ANSWER_HIDDEN")


def check_feedback(user: Optional[dict], assignment: dict, comment: str) -> Optional[Transition]:
    # graded면 T6, feedback_done이면 수정만
    check_role(user, INSTRUCTOR)
    if assignment["status"] not in (GRADED, FEEDBACK_DONE):
        raise RuleError("INVALID_STATE")
    if not comment or not comment.strip():
        raise RuleError("EMPTY_COMMENT")
    if assignment["status"] == GRADED:
        return check_transition(user, GRADED, FEEDBACK_DONE)
    return None
