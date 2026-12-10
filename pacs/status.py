# 상태 전이 규칙과 권한·상태 검사 (03 상태·권한 규칙)
# 검사 순서: 역할 -> 담당 범위 -> 상태. 통과하지 못하면 예외를 던진다.
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from pacs.config import (
    ASSIGNED,
    CANCELLED,
    CASE_PENDING_ANSWER,
    CASE_READY,
    FEEDBACK_DONE,
    GRADED,
    IN_REVIEW,
    LABEL_PNEUMONIA,
    LABELS,
    ROLE_INSTRUCTOR,
    ROLE_STUDENT,
    ROLES,
    STATUS_NAMES,
)

# 화면 문구 (03 9.1, 06 4.8)
MSG_NOT_LOGGED_IN = "로그인이 필요합니다."
MSG_PERMISSION = "이 작업을 할 권한이 없습니다."
MSG_ALREADY_SUBMITTED = "이미 제출된 과제입니다."
MSG_ALREADY_ASSIGNED = "이미 이 케이스를 배정받은 학생입니다: {name}"
MSG_ANSWER_LOCKED = "제출된 답안이 있어 정답을 고칠 수 없습니다."
MSG_MISSING_LABEL = "판단(정상 / 폐렴 의심)을 골라 주세요."
MSG_MISSING_BOX = "폐렴 의심이면 박스를 1개 이상 입력해 주세요."
MSG_EMPTY_COMMENT = "코멘트를 입력하세요."
MSG_NOT_FOUND = "항목을 찾을 수 없습니다."
# Firestore 읽기 실패. 오류 내용 대신 이 문구만 보여 준다 (01 11.1)
MSG_LOAD_FAILED = "데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요."


class PermissionDenied(Exception):
    # 로그인 안 함, 역할이 다름, 본인 배정이 아님
    def __init__(self, message: str = MSG_PERMISSION):
        self.message = message
        super().__init__(message)


class InvalidState(Exception):
    # 현재 상태에서 불가, 표에 없는 전환, 이미 배정됨, 정답 잠김, 이미 제출됨
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def state_message(status: str) -> str:
    return f"현재 상태({STATUS_NAMES.get(status, status)})에서는 할 수 없는 작업입니다."


# 상태 전환표 (03 3장). 여기에 없는 전환은 모두 거절한다.
@dataclass(frozen=True)
class Transition:
    name: str
    role: str


TRANSITIONS = {
    (None, CASE_PENDING_ANSWER): Transition("케이스 등록", ROLE_INSTRUCTOR),
    (CASE_PENDING_ANSWER, CASE_READY): Transition("정답 확정", ROLE_INSTRUCTOR),
    (None, ASSIGNED): Transition("배정", ROLE_INSTRUCTOR),
    (ASSIGNED, IN_REVIEW): Transition("처음 열람", ROLE_STUDENT),
    (IN_REVIEW, GRADED): Transition("제출", ROLE_STUDENT),
    (GRADED, FEEDBACK_DONE): Transition("코멘트 저장", ROLE_INSTRUCTOR),
    (ASSIGNED, CANCELLED): Transition("배정 취소", ROLE_INSTRUCTOR),
    (CANCELLED, ASSIGNED): Transition("재배정", ROLE_INSTRUCTOR),
}


def check_role(user: Optional[dict], *roles: str) -> dict:
    # 로그인과 역할 확인
    if not user or not user.get("uid"):
        raise PermissionDenied(MSG_NOT_LOGGED_IN)
    if user.get("role") not in ROLES or user["role"] not in roles:
        raise PermissionDenied()
    return user


def check_owner(user: dict, assignment: dict) -> None:
    # 실습생은 본인 배정만, 취소된 배정은 담당 범위 밖 (03 6장)
    if user["role"] != ROLE_STUDENT:
        return
    if assignment.get("student_uid") != user["uid"] or assignment.get("status") == CANCELLED:
        raise PermissionDenied()


def check_transition(user: Optional[dict], from_status: Optional[str], to_status: str) -> Transition:
    # 상태를 바꾸는 모든 코드는 이 함수를 거친다
    check_role(user, *ROLES)
    t = TRANSITIONS.get((from_status, to_status))
    if t is None:
        raise InvalidState(state_message(from_status))
    if user["role"] != t.role:
        raise PermissionDenied()
    return t


def make_history(target_id: str, from_status: Optional[str], to_status: str, by: str, at=None) -> dict:
    # status_history 문서 1건 (03 12장). at은 저장할 때 서버 시각으로 채운다
    return {
        "target_id": target_id,
        "from_status": from_status,
        "to_status": to_status,
        "by": by,
        "at": at,
    }


def assignment_id(case_id: str, student_uid: str) -> str:
    return f"{case_id}_{student_uid}"


# 케이스·정답
def check_register_case(user: Optional[dict]) -> Transition:
    return check_transition(user, None, CASE_PENDING_ANSWER)


def check_answer_input(label: Optional[str], boxes: Optional[list]) -> None:
    # 정답 확정·수정 입력 검사 (05 13.3)
    if label not in LABELS:
        raise ValueError(MSG_MISSING_LABEL)
    if label == LABEL_PNEUMONIA and not boxes:
        raise ValueError(MSG_MISSING_BOX)


def check_confirm_answer(user: Optional[dict], case_status: str, label: Optional[str], boxes: Optional[list]) -> Transition:
    check_role(user, ROLE_INSTRUCTOR)
    if case_status != CASE_PENDING_ANSWER:
        raise InvalidState(state_message(case_status))
    check_answer_input(label, boxes)
    return check_transition(user, CASE_PENDING_ANSWER, CASE_READY)


def check_edit_answer(user: Optional[dict], case_status: str, locked: bool) -> None:
    # 정답 대기는 자유, 접수는 answer_keys.locked 가 거짓일 때만 (03 14장)
    check_role(user, ROLE_INSTRUCTOR)
    if case_status == CASE_READY and locked:
        raise InvalidState(MSG_ANSWER_LOCKED)


# 배정
def check_assign(user: Optional[dict], case_status: str, existing: Optional[dict], student_name: str = "") -> Transition:
    # existing: 같은 ID의 배정 문서 (없으면 None). 취소됨이면 재배정 (03 11.4)
    check_role(user, ROLE_INSTRUCTOR)
    if case_status != CASE_READY:
        raise InvalidState(state_message(case_status))
    if existing is None:
        return check_transition(user, None, ASSIGNED)
    if existing["status"] == CANCELLED:
        return check_transition(user, CANCELLED, ASSIGNED)
    raise InvalidState(MSG_ALREADY_ASSIGNED.format(name=student_name))


def check_cancel(user: Optional[dict], assignment: dict) -> Transition:
    check_role(user, ROLE_INSTRUCTOR)
    if assignment["status"] != ASSIGNED:
        raise InvalidState(state_message(assignment["status"]))
    return check_transition(user, ASSIGNED, CANCELLED)


# 판독·제출
def check_open(user: Optional[dict], assignment: dict) -> Optional[Transition]:
    # 실습생이 처음 열면 배정 -> 판독 중. 이미 열었으면 None (상태 변화 없음)
    check_role(user, *ROLES)
    check_owner(user, assignment)
    if user["role"] == ROLE_STUDENT and assignment["status"] == ASSIGNED:
        return check_transition(user, ASSIGNED, IN_REVIEW)
    return None


def check_save_draft(user: Optional[dict], assignment: dict) -> None:
    check_role(user, ROLE_STUDENT)
    check_owner(user, assignment)
    if assignment["status"] != IN_REVIEW:
        raise InvalidState(state_message(assignment["status"]))


def check_submit(user: Optional[dict], assignment: dict, label: Optional[str]) -> Transition:
    # DB 쪽에서는 트랜잭션 안에서 상태를 다시 읽어 이 함수에 넘긴다 (03 11.1)
    check_role(user, ROLE_STUDENT)
    check_owner(user, assignment)
    status = assignment["status"]
    if status in (GRADED, FEEDBACK_DONE):
        raise InvalidState(MSG_ALREADY_SUBMITTED)
    if status != IN_REVIEW:
        raise InvalidState(state_message(status))
    if label not in LABELS:
        raise ValueError(MSG_MISSING_LABEL)
    return check_transition(user, IN_REVIEW, GRADED)


def check_view_answer(user: Optional[dict], assignment: Optional[dict] = None) -> None:
    # 정답·AI 결과는 지도자는 항상, 실습생은 본인 배정이 채점 완료·피드백 완료일 때만 (03 7장)
    check_role(user, *ROLES)
    if user["role"] == ROLE_INSTRUCTOR:
        return
    if assignment is None:
        raise PermissionDenied()
    check_owner(user, assignment)
    if assignment["status"] not in (GRADED, FEEDBACK_DONE):
        raise InvalidState(state_message(assignment["status"]))


# 피드백
def check_feedback(user: Optional[dict], assignment: dict, comment: str) -> Optional[Transition]:
    # 채점 완료면 코멘트 저장(상태 변경), 피드백 완료면 수정만
    check_role(user, ROLE_INSTRUCTOR)
    status = assignment["status"]
    if status not in (GRADED, FEEDBACK_DONE):
        raise InvalidState(state_message(status))
    if not comment or not comment.strip():
        raise ValueError(MSG_EMPTY_COMMENT)
    if status == GRADED:
        return check_transition(user, GRADED, FEEDBACK_DONE)
    return None
