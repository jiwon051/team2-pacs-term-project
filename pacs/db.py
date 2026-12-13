# DB 접근 공통 모듈 (01 프로젝트 규칙서 9·10장, 03 상태·권한 규칙 8·9·11장)
#
# 모든 Firestore 읽기·쓰기는 이 파일을 거친다. 화면은 Firestore를 직접 다루지 않는다.
#
# 데이터 함수를 쓰는 규칙
# 1. 공개 함수(화면이 부르는 함수)는 첫 인자로 요청 사용자 user({uid, role, ...})를 받고
#    @db_function 을 붙인다. 두 번째 인자는 대상 ID(케이스 ID·배정 ID 등)로 둔다 (거절 기록에 쓰임).
#    예외: 로그인할 때의 users/{uid} 조회는 user 없이 로그인한 본인 uid의 문서만 읽는다 (03 8장, A 구역).
# 2. 검사는 역할 -> 담당 범위 -> 상태 순서로 pacs/status.py 의 check_* 함수로 한다.
#    통과하지 못하면 PermissionDenied / InvalidState 를 그대로 던진다.
# 3. 상태를 바꾸는 작업은 run_transaction 안에서 _get_in_tx 로 현재 상태를 다시 읽고,
#    _set_status 로 상태와 상태 변경 이력을 함께 쓴다 (함께 저장하거나 함께 실패).
# 4. 조회는 _query 로 조건 하나로만 한다. 정렬·나머지 걸러내기는 Python에서 한다 (복합 인덱스 금지).
# 5. 밑줄(_)로 시작하는 함수는 이 파일 안에서만 쓴다. 권한 검사를 하지 않으므로 화면에서 부르지 않는다.
# 6. 각자 자기 기능의 데이터 함수는 아래 자기 구역에만 쓴다.


from __future__ import annotations

import functools
import logging
from typing import Callable, Optional

import cv2
import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter

from pacs.ai_model import apply_threshold, run_inference
from pacs.config import (
    AI_DONE,
    ANSWER_FILTER_NONE,
    ASSIGNED,
    CANCELLED,
    CASE_PENDING_ANSWER,
    CASE_READY,
    FEEDBACK_DONE,
    FIREBASE_CREDENTIALS,
    GRADED,
    IN_REVIEW,
    KST,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    LABELS,
    PROCESSING_VERSION,
    ROLE_INSTRUCTOR,
    ROLE_STUDENT,
    ROLES,
    STUDENT_TABS,
    TAB_FEEDBACK,
    TAB_GRADED,
    TAB_UNREAD,
    ZONE_NAMES,
    ZONES,
)
from pacs.dicom_io import DicomValidationError, read_dicom
from pacs.grading import boxes_zones, sort_zones
from pacs.processing import apply_processing, check_settings
from pacs.report import make_attempt, make_roi_stats
from pacs.roi import check_roi, roi_stats, round_half_up
from pacs.status import (
    MSG_ALREADY_ASSIGNED,
    MSG_ANSWER_LOCKED,
    MSG_EMPTY_COMMENT,
    MSG_MISSING_BOX,
    MSG_MISSING_LABEL,
    MSG_NOT_FOUND,
    InvalidState,
    PermissionDenied,
    assignment_id as make_assignment_id,
    check_answer_input,
    check_assign,
    check_cancel,
    check_confirm_answer,
    check_edit_answer,
    check_feedback,
    check_open,
    check_owner,
    check_role,
    check_save_draft,
    check_submit,
    check_transition,
    check_view_answer,
    make_history,
    state_message,
)
from pacs import storage
from pacs.storage import delete_case_files, save_case_files

logger = logging.getLogger("pacs.db")

# 컬렉션 이름 (02 데이터 명세서 1.1)
USERS = "users"
CASES = "cases"
ANSWER_KEYS = "answer_keys"
ASSIGNMENTS = "assignments"
ATTEMPTS = "attempts"
FEEDBACK = "feedback"
PROCESSING_LOGS = "processing_logs"
AI_RESULTS = "ai_results"
STATUS_HISTORY = "status_history"
META = "meta"

# 저장할 때 서버 시각을 넣는다 (01 규칙서 12장: Firestore 타임스탬프로 저장)
SERVER_TIME = firestore.SERVER_TIMESTAMP

# 테스트에서 가짜 DB로 바꿔 끼울 수 있게 모듈 변수로 둔다
_db = None
_transactional = firestore.transactional


# ===========================================================================
# 연결
# ===========================================================================
def get_db():
    """Firestore 클라이언트를 돌려주고, 처음 부를 때 한 번만 Firebase에 접속한다."""
    global _db
    if _db is None:
        try:
            firebase_admin.get_app()
        except ValueError:
            firebase_admin.initialize_app(credentials.Certificate(FIREBASE_CREDENTIALS))
        _db = firestore.client()
    return _db


# ===========================================================================
# 거절 기록 (03 9.2)
# ===========================================================================
def db_function(fn: Callable) -> Callable:
    """공개 데이터 함수에 붙여, 거절되면 서버 콘솔에 기록하고 예외를 그대로 다시 던진다."""
    # 기록 예: WARNING db.submit_attempt uid=stuA target=CXR-007_stuA InvalidState(이미 제출된 과제입니다.)
    @functools.wraps(fn)
    def wrapper(user, *args, **kwargs):
        """원래 함수를 실행하고, PermissionDenied·InvalidState 는 기록한 뒤 다시 던진다."""
        try:
            return fn(user, *args, **kwargs)
        except (PermissionDenied, InvalidState) as e:
            uid = user.get("uid") if isinstance(user, dict) else None
            target = args[0] if args else None
            logger.warning(
                "db.%s uid=%s target=%s %s(%s)",
                fn.__name__, uid, target, type(e).__name__, e.message,
            )
            raise

    return wrapper


# ===========================================================================
# 읽기 도우미 (권한 검사 없음. 공개 함수 안에서만 쓴다)
# ===========================================================================
def _to_dict(snap) -> Optional[dict]:
    """문서 스냅샷을 dict로 바꾸고 문서 ID를 "id" 키로 넣는다. 문서가 없으면 None."""
    if snap is None or not snap.exists:
        return None
    data = snap.to_dict() or {}
    data["id"] = snap.id
    return data


def _ref(collection: str, doc_id: Optional[str] = None):
    """문서 참조를 돌려준다. doc_id 가 없으면 자동 ID로 새 참조를 만든다."""
    col = get_db().collection(collection)
    return col.document(doc_id) if doc_id else col.document()


def _get(collection: str, doc_id: str) -> Optional[dict]:
    """문서 하나를 읽는다. 없으면 None (화면은 "항목을 찾을 수 없습니다." 표시, 03 9.1)."""
    if not doc_id:
        return None
    return _to_dict(_ref(collection, doc_id).get())


def _query(collection: str, field: str, value) -> list[dict]:
    """조건 하나(field == value)로만 조회한다. 정렬·추가 거르기는 부른 쪽에서 Python으로 한다."""
    docs = get_db().collection(collection).where(filter=FieldFilter(field, "==", value)).stream()
    return [_to_dict(d) for d in docs]


def _all(collection: str) -> list[dict]:
    """컬렉션 전체 문서를 읽는다 (지도자 전체 조회용)."""
    return [_to_dict(d) for d in get_db().collection(collection).stream()]


# ===========================================================================
# 트랜잭션 도우미 (03 11장, 05 16장)
# ===========================================================================
def run_transaction(fn: Callable, *args, **kwargs):
    """fn(tx, *args, **kwargs) 를 하나의 트랜잭션으로 실행한다."""
    # fn 안에서는 읽기를 모두 먼저 하고 쓰기를 나중에 한다 (Firestore 규칙).
    # 예외가 나면 아무것도 저장되지 않는다. 충돌하면 Firestore가 fn 을 다시 실행한다.
    tx = get_db().transaction()
    return _transactional(fn)(tx, *args, **kwargs)


def _get_in_tx(tx, ref) -> Optional[dict]:
    """트랜잭션 안에서 문서를 다시 읽는다. 상태 검사는 반드시 이 값으로 한다."""
    return _to_dict(ref.get(transaction=tx))


def _set_status(tx, user: dict, ref, current: Optional[dict], to_status: str, fields: Optional[dict] = None) -> None:
    """상태 변경과 상태 변경 이력(status_history)을 같은 트랜잭션에 쓴다 (03 11.2·12장)."""
    # current: _get_in_tx 로 읽은 현재 문서 (새로 만들면 None). 전환표에 없으면 여기서도 거절한다.
    from_status = current.get("status") if current else None
    check_transition(user, from_status, to_status)
    data = dict(fields or {})
    data["status"] = to_status
    if current is None:
        tx.set(ref, data)
    else:
        tx.update(ref, data)
    history = make_history(ref.id, from_status, to_status, user["uid"], SERVER_TIME)
    tx.set(_ref(STATUS_HISTORY), history)


# ===========================================================================
# 데이터 함수. 각자 자기 구역에만 쓴다
# ===========================================================================

# === A 구역 === 로그인·사용자(users), 내 과제, 정답률·결과 표 조회, AI 결과(ai_results), 시연 데이터
def get_user(uid: str) -> Optional[dict]:
    """로그인할 때 본인 uid의 users 문서를 읽는다. 없으면 None (요청 사용자 검사 없음, 03 8장)."""
    return _get(USERS, uid)


@db_function
def save_user(user, uid: str, name: str, email: str, role: str) -> None:
    """시드에서 계정의 users/{uid} 문서(name·email·role)를 쓴다. 앱 화면에서는 부르지 않는다 (R-26)."""
    check_role(user, ROLE_INSTRUCTOR)
    if role not in ROLES:
        raise ValueError(f"역할 코드가 아닙니다: {role}")
    run_transaction(lambda tx: tx.set(_ref(USERS, uid), {"name": name, "email": email, "role": role}))


@db_function
def mark_mock_attempt(user, attempt_id: str) -> None:
    """시드가 제출한 판독 리포트를 모의 데이터(is_mock = 참)로 표시한다 (02 11장)."""
    check_role(user, ROLE_INSTRUCTOR)

    def work(tx):
        """판독 리포트가 있는지 다시 확인하고 is_mock 만 바꾼다."""
        ref = _ref(ATTEMPTS, attempt_id)
        if _get_in_tx(tx, ref) is None:
            raise InvalidState(MSG_NOT_FOUND)
        tx.update(ref, {"is_mock": True})

    run_transaction(work)


# ai_results 문서에 저장하는 필드 (02 데이터 명세서 1.10, history 제외)
_AI_RESULT_FIELDS = (
    "model", "version", "source", "input_size", "threshold", "boxes", "zones",
    "ai_label", "status", "error", "inference_ms", "run_at",
)


@db_function
def save_ai_result(user, case_id: str, result: dict) -> None:
    """AI 실행 결과를 ai_results/{케이스ID}에 저장한다. 이미 있으면 이전 결과를 history 에 쌓는다 (05 14장)."""
    check_role(user, ROLE_INSTRUCTOR)

    def work(tx):
        """케이스가 정답 대기인지 다시 확인하고 결과를 바꿔 쓴다."""
        case = _get_in_tx(tx, _ref(CASES, case_id))
        if case is None:
            raise InvalidState(MSG_NOT_FOUND)
        if case.get("status") != CASE_PENDING_ANSWER:
            raise InvalidState(state_message(case.get("status")))
        ref = _ref(AI_RESULTS, case_id)
        old = _get_in_tx(tx, ref)

        data = {k: result.get(k) for k in _AI_RESULT_FIELDS}
        data["run_at"] = SERVER_TIME
        history = list(old.get("history", [])) if old else []
        if old:
            history.append({k: v for k, v in old.items() if k not in ("history", "id")})
        data["history"] = history
        # AI 다시 실행은 상태 변경이 아니므로 status_history 에 쓰지 않는다 (03 12장)
        tx.set(ref, data)

    run_transaction(work)


@db_function
def get_ai_result(user, case_id: str, assignment_id: Optional[str] = None) -> Optional[dict]:
    """AI 결과를 읽는다. 지도자는 항상, 실습생은 본인 배정이 채점 완료·피드백 완료일 때 최신 결과만 받는다."""
    check_role(user, ROLE_INSTRUCTOR, ROLE_STUDENT)
    if user["role"] == ROLE_STUDENT:
        assignment = _get(ASSIGNMENTS, assignment_id) if assignment_id else None
        if assignment is None or assignment.get("case_id") != case_id:
            raise PermissionDenied()
        check_view_answer(user, assignment)
    result = _get(AI_RESULTS, case_id)
    if result is not None and user["role"] == ROLE_STUDENT:
        result.pop("history", None)
    return result


@db_function
def list_ai_results_for_experiment(user) -> list[dict]:
    """임계값 실험용으로 ai_results 마다 케이스의 source_id·width·height 를 붙여 케이스 ID순으로 돌려준다."""
    check_role(user, ROLE_INSTRUCTOR)
    cases = {c["id"]: c for c in _all(CASES)}
    rows = []
    for r in _all(AI_RESULTS):
        case = cases.get(r["id"])
        if case is None:
            continue
        rows.append({
            "case_id": r["id"],
            "source_id": case.get("source_id"),
            "width": case.get("width"),
            "height": case.get("height"),
            "status": r.get("status"),
            "boxes": r.get("boxes", []),
        })
    return sorted(rows, key=lambda row: row["case_id"])


@db_function
def recalc_ai_threshold(user, threshold: float) -> int:
    """저장된 박스로 성공한 ai_results 의 zones·ai_label·threshold 를 다시 계산하고 고친 수를 돌려준다 (05 12장)."""
    check_role(user, ROLE_INSTRUCTOR)
    cases = {c["id"]: c for c in _all(CASES)}
    case_ids = [r["id"] for r in _all(AI_RESULTS) if r["id"] in cases]

    def work(tx):
        """결과를 다시 읽어 성공한 것만 고친다. 추론은 다시 하지 않는다."""
        refs = {cid: _ref(AI_RESULTS, cid) for cid in case_ids}
        current = {cid: _get_in_tx(tx, ref) for cid, ref in refs.items()}
        count = 0
        for cid, doc in current.items():
            if doc is None or doc.get("status") != AI_DONE:
                continue
            case = cases[cid]
            tx.update(refs[cid], apply_threshold(doc.get("boxes", []), case["width"], case["height"], threshold))
            count += 1
        return count

    return run_transaction(work)


# 내 과제 탭별 정렬 기준 시각 (화면 명세서 7.2): 미판독 = 배정 시각, 판독 완료 = 제출 시각, 피드백 완료 = 코멘트 시각
_WORKLIST_SORT_KEYS = {
    TAB_UNREAD: "assigned_at",
    TAB_GRADED: "submitted_at",
    TAB_FEEDBACK: "commented_at",
}


def _latest_attempts(attempts: list[dict]) -> dict:
    """배정 ID마다 제출 차수가 가장 큰 판독 리포트 하나를 고른다."""
    latest = {}
    for attempt in attempts:
        key = attempt.get("assignment_id")
        if key not in latest or attempt.get("attempt_no", 0) > latest[key].get("attempt_no", 0):
            latest[key] = attempt
    return latest


def _get_many(collection: str, doc_ids) -> dict[str, dict]:
    """문서 여러 개를 한 번에 읽어 {문서 ID: 내용}으로 돌려준다. 없는 문서는 빠진다."""
    ids = list(dict.fromkeys(i for i in doc_ids if i))
    if not ids:
        return {}
    docs = (_to_dict(s) for s in get_db().get_all([_ref(collection, i) for i in ids]))
    return {d["id"]: d for d in docs if d}


def _sort_newest(rows: list[dict], key: str) -> list[dict]:
    """시각이 최신인 줄부터 놓는다. 시각이 없는 줄은 맨 뒤로 보낸다."""
    with_time = sorted((r for r in rows if r.get(key) is not None), key=lambda r: r[key], reverse=True)
    return with_time + [r for r in rows if r.get(key) is None]


@db_function
def list_my_worklist(user) -> dict[str, list[dict]]:
    """실습생 본인 배정을 내 과제 탭(미판독·판독 완료·피드백 완료)으로 나눠 최신순으로 돌려준다 (R-14)."""
    check_role(user, ROLE_STUDENT)
    uid = user["uid"]
    # 취소된 배정은 실습생에게 보이지 않는다 (03 13장)
    assignments = [a for a in _query(ASSIGNMENTS, "student_uid", uid) if a.get("status") != CANCELLED]
    attempts = _latest_attempts(_query(ATTEMPTS, "student_uid", uid))
    # 케이스·피드백 코멘트는 한 건씩 읽지 않고 한 번에 묶어 읽는다 (다시 그릴 때마다 왕복이 늘지 않게)
    cases = _get_many(CASES, (a.get("case_id") for a in assignments))
    feedbacks = _get_many(FEEDBACK, (a["id"] for a in assignments if a.get("status") == FEEDBACK_DONE))
    tabs = {tab: [] for tab in STUDENT_TABS}
    for a in assignments:
        tab = next((t for t, statuses in STUDENT_TABS.items() if a.get("status") in statuses), None)
        if tab is None:
            continue
        case_id = a.get("case_id")
        attempt = attempts.get(a["id"], {})
        feedback = feedbacks.get(a["id"])
        tabs[tab].append({
            "assignment_id": a["id"],
            "case_id": case_id,
            "view_position": cases.get(case_id, {}).get("view_position"),
            "status": a.get("status"),
            "assigned_at": a.get("created_at"),
            "submitted_at": attempt.get("submitted_at"),
            "is_mock": bool(attempt.get("is_mock", False)),
            "commented_at": (feedback or {}).get("created_at"),
        })
    return {tab: _sort_newest(rows, _WORKLIST_SORT_KEYS[tab]) for tab, rows in tabs.items()}


# 결과 표(S-11) 계산에 쓰는 필드만 남긴다 (캐시에 해설·ROI 같은 큰 값을 담지 않게)
_RESULTS_FIELDS = {
    "students": ("id", "name"),
    "assignments": ("id", "case_id", "student_uid", "status"),
    "attempts": ("id", "assignment_id", "case_id", "student_uid", "attempt_no", "score", "is_mock"),
    "answers": ("id", "label"),
}


@db_function
def load_results(user) -> dict[str, list[dict]]:
    """결과 표용으로 실습생·배정·판독 리포트·정답을 읽어 돌려준다. 지도자만 볼 수 있다 (R-23, 03 7장)."""
    check_role(user, ROLE_INSTRUCTOR)
    data = {
        "students": _query(USERS, "role", ROLE_STUDENT),
        "assignments": _all(ASSIGNMENTS),
        "attempts": _all(ATTEMPTS),
        "answers": _all(ANSWER_KEYS),
    }
    return {name: [{k: d.get(k) for k in _RESULTS_FIELDS[name]} for d in docs] for name, docs in data.items()}


# 내 판독 기록(S-05) 한 줄에 쓰는 판독 리포트 필드
_HISTORY_FIELDS = ("id", "assignment_id", "case_id", "attempt_no", "label", "score", "submitted_at", "is_mock")


@db_function
def list_my_attempts(user) -> list[dict]:
    """실습생 본인이 제출한 판독 리포트를 배정 상태와 함께 제출 시각 최신순으로 돌려준다 (R-16, S-05). 다른 학생 것은 읽지 않는다."""
    check_role(user, ROLE_STUDENT)
    uid = user["uid"]
    statuses = {a["id"]: a.get("status") for a in _query(ASSIGNMENTS, "student_uid", uid)}
    rows = []
    for t in _query(ATTEMPTS, "student_uid", uid):
        status = statuses.get(t.get("assignment_id"))
        # 배정이 없거나 취소된 리포트는 빼서 결과 표(S-11)와 같은 기준으로 센다 (03 13장, 05 6.1)
        if status is None or status == CANCELLED:
            continue
        row = {k: t.get(k) for k in _HISTORY_FIELDS}
        row["status"] = status
        rows.append(row)
    return _sort_newest(rows, "submitted_at")  # 화면 명세서 7.5: 제출 시각 최신순


# === B 구역 === 케이스 목록·배정·배정 취소·재배정, 제출 트랜잭션(submit_attempt)·정답 잠금, 판독 리포트 조회

def _active(assignment: dict) -> bool:
    """취소되지 않은 배정이면 True."""
    return assignment.get("status") != CANCELLED


def _kst_date(value):
    """저장된 시각을 한국 날짜로 바꾼다."""
    return value.astimezone(KST).date() if value else None


def _case_row(case: dict, answer: Optional[dict], assignments: list[dict]) -> dict:
    """케이스 목록에 보여 줄 한 줄을 만든다."""
    active = [a for a in assignments if _active(a)]
    return {
        "id": case["id"],
        "registered_at": case.get("registered_at"),
        "view_position": case.get("view_position"),
        "view_path": case.get("view_path"),
        "status": case.get("status"),
        "label": answer.get("label") if answer else None,
        "zones": answer.get("zones", []) if answer else [],
        "assigned_count": len(active),
        "student_uids": sorted(a["student_uid"] for a in active),
    }


def _match_case(row: dict, keyword: str, date_from, date_to, label, status, student_uid) -> bool:
    """검색 조건에 모두 맞으면 True. 비어 있는 조건은 건너뛴다."""
    if keyword and keyword.strip().upper() not in row["id"].upper():
        return False
    day = _kst_date(row["registered_at"])
    if date_from and (day is None or day < date_from):
        return False
    if date_to and (day is None or day > date_to):
        return False
    if label == ANSWER_FILTER_NONE and row["label"] is not None:
        return False
    if label and label != ANSWER_FILTER_NONE and row["label"] != label:
        return False
    if status and row["status"] != status:
        return False
    if student_uid and student_uid not in row["student_uids"]:
        return False
    return True


@db_function
def list_cases(user, keyword: str = "", date_from=None, date_to=None, label=None, status=None,
               student_uid=None) -> dict:
    """케이스 목록을 검색해 최신 등록순으로 돌려준다. 전체 중 정답 대기 수도 함께 센다."""
    check_role(user, ROLE_INSTRUCTOR)
    answers = {a["id"]: a for a in _all(ANSWER_KEYS)}
    by_case: dict[str, list[dict]] = {}
    for a in _all(ASSIGNMENTS):
        by_case.setdefault(a.get("case_id"), []).append(a)
    rows = [_case_row(c, answers.get(c["id"]), by_case.get(c["id"], [])) for c in _all(CASES)]
    pending = sum(r["status"] == CASE_PENDING_ANSWER for r in rows)
    rows = [r for r in rows if _match_case(r, keyword, date_from, date_to, label, status, student_uid)]
    rows.sort(key=lambda r: (r["registered_at"] is not None, r["registered_at"] or 0), reverse=True)
    return {"rows": rows, "pending_count": pending}


@db_function
def list_students(user) -> list[dict]:
    """실습생 목록을 이름순으로 돌려준다."""
    check_role(user, ROLE_INSTRUCTOR)
    students = [{"uid": s["id"], "name": s.get("name", ""), "email": s.get("email", "")}
                for s in _query(USERS, "role", ROLE_STUDENT)]
    return sorted(students, key=lambda s: s["name"])


@db_function
def list_case_assignments(user, case_id: str) -> list[dict]:
    """케이스를 받은 학생들의 배정 현황을 돌려준다. 취소된 것도 보여 준다."""
    check_role(user, ROLE_INSTRUCTOR)
    names = {s["id"]: s.get("name", "") for s in _query(USERS, "role", ROLE_STUDENT)}
    first_attempts = {}
    for t in _query(ATTEMPTS, "case_id", case_id):
        if t.get("attempt_no") == 1:
            first_attempts[t.get("assignment_id")] = t
    rows = []
    for a in _query(ASSIGNMENTS, "case_id", case_id):
        attempt = first_attempts.get(a["id"])
        rows.append({
            "id": a["id"],
            "student_uid": a.get("student_uid"),
            "student_name": names.get(a.get("student_uid"), ""),
            "status": a.get("status"),
            "created_at": a.get("created_at"),
            "submitted_at": attempt.get("submitted_at") if attempt else None,
            "is_mock": bool(attempt and attempt.get("is_mock")),
        })
    rows.sort(key=lambda r: (r["created_at"] is not None, r["created_at"] or 0), reverse=True)
    return rows


@db_function
def assign_case(user, case_id: str, student_uids: list[str]) -> dict:
    """케이스를 학생들에게 배정한다. 이미 받은 학생은 건너뛰고 취소됐던 학생은 다시 배정한다 (03 13장)."""
    check_role(user, ROLE_INSTRUCTOR)
    uids = list(dict.fromkeys(student_uids or []))

    def work(tx):
        """케이스와 배정을 다시 읽고 배정할 수 있는 학생만 저장한다."""
        case = _get_in_tx(tx, _ref(CASES, case_id))
        if case is None:
            raise InvalidState(MSG_NOT_FOUND)
        students = {uid: _get_in_tx(tx, _ref(USERS, uid)) for uid in uids}
        refs = {uid: _ref(ASSIGNMENTS, make_assignment_id(case_id, uid)) for uid in uids}
        existing = {uid: _get_in_tx(tx, refs[uid]) for uid in uids}

        todo, assigned, skipped = [], [], []
        for uid in uids:
            student = students[uid]
            if student is None or student.get("role") != ROLE_STUDENT:
                raise PermissionDenied()
            current = existing[uid]
            if current is not None and _active(current):
                skipped.append(student.get("name", uid))
                continue
            check_assign(user, case.get("status"), current, student.get("name", ""))
            todo.append(uid)
            assigned.append(student.get("name", uid))

        if uids and not todo:
            raise InvalidState(MSG_ALREADY_ASSIGNED.format(name=", ".join(skipped)))
        for uid in todo:
            fields = {"assigned_by": user["uid"], "created_at": SERVER_TIME, "updated_at": SERVER_TIME}
            if existing[uid] is None:
                fields.update({"case_id": case_id, "student_uid": uid, "draft": {}})
            _set_status(tx, user, refs[uid], existing[uid], ASSIGNED, fields)
        return {"case_id": case_id, "assigned": assigned, "skipped": skipped}

    return run_transaction(work)


@db_function
def cancel_assignment(user, assignment_id: str) -> None:
    """학생이 아직 열지 않은 배정을 취소한다."""
    check_role(user, ROLE_INSTRUCTOR)

    def work(tx):
        """배정을 다시 읽어서 취소할 수 있을 때만 바꾼다."""
        ref = _ref(ASSIGNMENTS, assignment_id)
        current = _get_in_tx(tx, ref)
        if current is None:
            raise InvalidState(MSG_NOT_FOUND)
        check_cancel(user, current)
        _set_status(tx, user, ref, current, CANCELLED, {"updated_at": SERVER_TIME})

    run_transaction(work)


@db_function
def submit_attempt(user, assignment_id: str, view_image) -> str:
    """판독을 제출하고 판독 리포트 ID를 돌려준다. 채점 완료 전환, draft 비우기, 정답 잠금도 같이 한다."""
    # view_image: 화면에 띄운 보기용 영상. ROI 통계를 여기서 다시 잰다
    check_role(user, ROLE_STUDENT)

    def work(tx):
        """배정과 정답을 다시 읽고, 판독 중일 때만 제출한다."""
        ref = _ref(ASSIGNMENTS, assignment_id)
        assignment = _get_in_tx(tx, ref)
        if assignment is None:
            raise InvalidState(MSG_NOT_FOUND)
        draft = assignment.get("draft") or {}
        check_submit(user, assignment, draft.get("label"))
        answer_ref = _ref(ANSWER_KEYS, assignment["case_id"])
        answer = _get_in_tx(tx, answer_ref)
        if answer is None:
            raise InvalidState(MSG_NOT_FOUND)

        attempt = make_attempt(assignment, draft, answer, make_roi_stats(view_image, draft))
        attempt["submitted_at"] = SERVER_TIME
        attempt_ref = _ref(ATTEMPTS)
        tx.set(attempt_ref, attempt)
        _set_status(tx, user, ref, assignment, GRADED, {"draft": {}, "updated_at": SERVER_TIME})
        tx.update(answer_ref, {"locked": True})
        return attempt_ref.id

    return run_transaction(work)


def _without_history(doc: Optional[dict]) -> Optional[dict]:
    """history를 뺀 사본."""
    if doc is None:
        return None
    return {k: v for k, v in doc.items() if k != "history"}


@db_function
def get_report(user, assignment_id: str) -> dict:
    """판독 리포트에 필요한 문서를 읽는다."""
    check_role(user, ROLE_INSTRUCTOR, ROLE_STUDENT)
    assignment = _get(ASSIGNMENTS, assignment_id)
    if assignment is None:
        raise InvalidState(MSG_NOT_FOUND)
    check_view_answer(user, assignment)
    attempts = _query(ATTEMPTS, "assignment_id", assignment_id)
    if not attempts:
        raise InvalidState(MSG_NOT_FOUND)
    attempt = max(attempts, key=lambda a: a.get("attempt_no", 0))

    case_id = assignment["case_id"]
    student = _get(USERS, assignment.get("student_uid")) or {}
    answer = _get(ANSWER_KEYS, case_id)
    ai = _get(AI_RESULTS, case_id)
    feedback = _get(FEEDBACK, assignment_id)
    author = _get(USERS, feedback.get("author")) if feedback else None
    if user["role"] == ROLE_STUDENT:
        answer, ai, feedback = _without_history(answer), _without_history(ai), _without_history(feedback)
    return {
        "assignment": assignment,
        "attempt": attempt,
        "case": _get(CASES, case_id) or {"id": case_id},
        "student_name": student.get("name", ""),
        "answer": answer,
        "ai": ai,
        "feedback": feedback,
        "feedback_author": (author or {}).get("name", ""),
    }


# === C 구역 === 케이스 등록·번호표(meta/counters), 정답 확정·수정(answer_keys), 피드백 코멘트(feedback), 피드백 대기·완료 업무
MSG_DUPLICATE_CASE = "이미 등록된 영상입니다: {case_id}"


def _allocate_case_id() -> str:
    """트랜잭션으로 meta/counters.case_seq 를 1 올리고 새 케이스 ID(CXR-001 형식)를 발급한다 (05 16.3장)."""

    def work(tx):
        counter_ref = _ref(META, "counters")
        counter_doc = _get_in_tx(tx, counter_ref)
        current_seq = int(counter_doc.get("case_seq", 0)) if counter_doc else 0
        next_seq = current_seq + 1
        if counter_doc is None:
            tx.set(counter_ref, {"case_seq": next_seq})
        else:
            tx.update(counter_ref, {"case_seq": next_seq})
        return f"CXR-{next_seq:03d}"

    return run_transaction(work)


@db_function
def register_case(
    user,
    source,
    filename: Optional[str] = None,
    base_dir=None,
    run_ai: bool = True,
) -> dict:
    """DICOM 파일을 검사·저장하고 케이스(정답 대기)와 AI 초안 결과를 생성한다 (05 16.2장, R-03, R-04, R-22)."""
    check_role(user, ROLE_INSTRUCTOR)

    parsed = read_dicom(source, filename=filename)
    file_sha256 = parsed["file_sha256"]

    duplicates = _query(CASES, "file_sha256", file_sha256)
    if duplicates:
        existing_id = duplicates[0]["id"]
        raise DicomValidationError(
            MSG_DUPLICATE_CASE.format(case_id=existing_id),
            code="duplicate_file",
        )

    case_id = _allocate_case_id()

    paths = save_case_files(
        case_id,
        parsed["raw_bytes"],
        parsed["view_png_bytes"],
        base_dir=base_dir,
    )

    meta = parsed["metadata"]
    case_fields = {
        "source_id": meta["source_id"],
        "view_position": meta["view_position"],
        "age": meta["age"],
        "sex": meta["sex"],
        "width": meta["width"],
        "height": meta["height"],
        "original_path": paths["original_path"],
        "view_path": paths["view_path"],
        "file_sha256": file_sha256,
        "registered_by": user["uid"],
        "registered_at": SERVER_TIME,
    }

    def save_case_tx(tx):
        case_ref = _ref(CASES, case_id)
        if _get_in_tx(tx, case_ref) is not None:
            raise InvalidState(f"이미 존재하는 케이스 ID입니다: {case_id}")
        _set_status(tx, user, case_ref, None, CASE_PENDING_ANSWER, case_fields)

    try:
        run_transaction(save_case_tx)
    except Exception:
        delete_case_files(case_id, base_dir=base_dir)
        raise

    ai_result = None
    if run_ai:
        ai_result = run_inference(parsed["image_uint8"], case_id)
        try:
            save_ai_result(user, case_id, ai_result)
        except Exception as exc:
            logger.warning("db.register_case save_ai_result failed case=%s err=%s", case_id, exc)
            if ai_result.get("status") != "failed":
                ai_result = {
                    **ai_result,
                    "status": "failed",
                    "boxes": [],
                    "zones": [],
                    "error": "AI 결과 저장 중 오류가 발생했습니다.",
                }

    return {
        "case_id": case_id,
        "status": CASE_PENDING_ANSWER,
        "metadata": meta,
        "original_path": paths["original_path"],
        "view_path": paths["view_path"],
        "view_png_bytes": parsed["view_png_bytes"],
        "ai_result": ai_result,
    }


def make_answer_explanation(label: str, zones: Optional[list[str]] = None) -> str:
    """정해진 RSNA 기준 해설 문장을 만든다 (05 계산·처리 규칙 13.3장)."""
    if label == LABEL_NORMAL:
        return "정답: 정상 (RSNA 판독자 라벨 기준)"
    ordered = sort_zones(zones or [])
    zone_text = ", ".join(ZONE_NAMES[z] for z in ordered)
    return f"정답: 폐렴 의심 · 음영 위치: {zone_text} 구역 (RSNA 판독자 라벨 기준)"


def _normalize_answer_boxes(
    label: str,
    boxes: Optional[list[dict]],
    width: Optional[int],
    height: Optional[int],
) -> list[dict]:
    """정답 판단과 박스 좌표를 검사하고 0.5 올림 정수로 정리한다 (05 3.2·13.2·13.3장)."""
    raw_boxes = list(boxes or []) if label == LABEL_PNEUMONIA else []
    check_answer_input(label, raw_boxes)
    if label == LABEL_NORMAL:
        return []

    clean_boxes: list[dict] = []
    for box in raw_boxes:
        x = round_half_up(float(box["x"]))
        y = round_half_up(float(box["y"]))
        w = round_half_up(float(box["w"]))
        h = round_half_up(float(box["h"]))
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            raise ValueError("박스 좌표와 크기는 0 이상의 정수여야 합니다.")
        if width is not None and height is not None:
            if x + w > int(width) or y + h > int(height):
                raise ValueError("박스가 영상 범위를 벗어났습니다.")
        clean_boxes.append({"x": x, "y": y, "w": w, "h": h})
    return clean_boxes


@db_function
def get_case(user, case_id: str) -> Optional[dict]:
    """지도자 화면(S-08 등)에서 케이스 단건 정보를 읽는다."""
    check_role(user, ROLE_INSTRUCTOR)
    return _get(CASES, case_id)


@db_function
def get_answer_key(user, case_id: str, assignment_id: Optional[str] = None) -> Optional[dict]:
    """정답을 읽는다. 지도자는 이력 포함 전체, 실습생은 채점·피드백 완료 배정일 때 이력 제외하고 읽는다."""
    check_role(user, ROLE_INSTRUCTOR, ROLE_STUDENT)
    if user["role"] == ROLE_STUDENT:
        assignment = _get(ASSIGNMENTS, assignment_id) if assignment_id else None
        if assignment is None or assignment.get("case_id") != case_id:
            raise PermissionDenied()
        check_view_answer(user, assignment)

    doc = _get(ANSWER_KEYS, case_id)
    if doc is not None and user["role"] == ROLE_STUDENT:
        doc.pop("history", None)
    return doc


@db_function
def confirm_answer_key(
    user: dict,
    case_id: str,
    label: str,
    boxes: Optional[list[dict]] = None,
    ai_draft_used: bool = False,
    ai_boxes_edited: int = 0,
) -> dict:
    """정답 대기 케이스의 정답을 확정하고 상태를 접수로 전환한다 (05 13장, 03 3·11.2장)."""
    check_role(user, ROLE_INSTRUCTOR)
    raw_boxes = list(boxes or []) if label == LABEL_PNEUMONIA else []
    check_answer_input(label, raw_boxes)

    def work(tx):
        """트랜잭션 안에서 정답을 저장하고 케이스 상태를 접수로 전환한다."""
        case_ref = _ref(CASES, case_id)
        case = _get_in_tx(tx, case_ref)
        if case is None:
            raise InvalidState(MSG_NOT_FOUND)
        check_confirm_answer(user, case.get("status"), label, raw_boxes)

        width = int(case.get("width", 0))
        height = int(case.get("height", 0))
        clean_boxes = _normalize_answer_boxes(
            label, raw_boxes, case.get("width"), case.get("height")
        )
        zones = boxes_zones(clean_boxes, width, height) if clean_boxes else []
        explanation = make_answer_explanation(label, zones)
        edited = int(ai_boxes_edited) if ai_draft_used else 0

        answer_doc = {
            "label": label,
            "boxes": clean_boxes,
            "zones": zones,
            "explanation": explanation,
            "ai_draft_used": bool(ai_draft_used),
            "ai_boxes_edited": edited,
            "locked": False,
            "confirmed_by": user["uid"],
            "confirmed_at": SERVER_TIME,
            "updated_by": user["uid"],
            "updated_at": SERVER_TIME,
            "history": [],
        }
        tx.set(_ref(ANSWER_KEYS, case_id), answer_doc)
        _set_status(tx, user, case_ref, case, CASE_READY)
        return {"id": case_id, **answer_doc}

    return run_transaction(work)


@db_function
def update_answer_key(
    user: dict,
    case_id: str,
    label: str,
    boxes: Optional[list[dict]] = None,
) -> dict:
    """접수 상태이고 잠기지 않은 케이스의 정답을 수정하고 이전 내용을 history에 백업한다 (05 15장, R-27)."""
    check_role(user, ROLE_INSTRUCTOR)
    raw_boxes = list(boxes or []) if label == LABEL_PNEUMONIA else []
    check_answer_input(label, raw_boxes)

    def work(tx):
        """트랜잭션 안에서 잠금 여부를 확인하고 정답 수정과 이력 백업을 저장한다."""
        case_ref = _ref(CASES, case_id)
        case = _get_in_tx(tx, case_ref)
        if case is None:
            raise InvalidState(MSG_NOT_FOUND)

        answer_ref = _ref(ANSWER_KEYS, case_id)
        current = _get_in_tx(tx, answer_ref)
        if current is None:
            raise InvalidState(MSG_NOT_FOUND)

        check_edit_answer(user, case.get("status"), bool(current.get("locked")))
        check_answer_input(label, raw_boxes)

        width = int(case.get("width", 0))
        height = int(case.get("height", 0))
        clean_boxes = _normalize_answer_boxes(
            label, raw_boxes, case.get("width"), case.get("height")
        )
        zones = boxes_zones(clean_boxes, width, height) if clean_boxes else []
        explanation = make_answer_explanation(label, zones)

        prev_snapshot = {
            "label": current.get("label"),
            "boxes": list(current.get("boxes") or []),
            "zones": list(current.get("zones") or []),
            "explanation": current.get("explanation", ""),
            "updated_by": current.get("updated_by"),
            "updated_at": current.get("updated_at"),
        }
        history = list(current.get("history") or [])
        history.append(prev_snapshot)

        updated_doc = {
            **current,
            "label": label,
            "boxes": clean_boxes,
            "zones": zones,
            "explanation": explanation,
            "updated_by": user["uid"],
            "updated_at": SERVER_TIME,
            "history": history,
        }
        tx.set(answer_ref, updated_doc)
        return {"id": case_id, **updated_doc}

    return run_transaction(work)


@db_function
def save_feedback(user: dict, assignment_id: str, comment: str) -> dict:
    """피드백 코멘트를 저장하거나 수정한다. 채점 완료면 피드백 완료로 전환하고, 이미 완료면 수정 이력을 남긴다 (03 12장, 05 10.4장)."""
    check_role(user, ROLE_INSTRUCTOR)
    clean_comment = (comment or "").strip()

    def work(tx):
        """트랜잭션 안에서 배정 상태를 확인하고 피드백 저장·수정과 상태 전환을 함께 기록한다."""
        assignment_ref = _ref(ASSIGNMENTS, assignment_id)
        assignment = _get_in_tx(tx, assignment_ref)
        if assignment is None:
            raise InvalidState(MSG_NOT_FOUND)

        transition = check_feedback(user, assignment, comment)
        feedback_ref = _ref(FEEDBACK, assignment_id)
        current = _get_in_tx(tx, feedback_ref)

        if transition is not None:
            feedback_doc = {
                "comment": clean_comment,
                "author": user["uid"],
                "created_at": SERVER_TIME,
                "history": [],
            }
            tx.set(feedback_ref, feedback_doc)
            _set_status(tx, user, assignment_ref, assignment, FEEDBACK_DONE, {"updated_at": SERVER_TIME})
            return {"id": assignment_id, **feedback_doc}

        history = list(current.get("history") or []) if current else []
        if current is not None:
            history.append({
                "comment": current.get("comment", ""),
                "at": current.get("created_at"),
            })

        updated_doc = {
            "comment": clean_comment,
            "author": user["uid"],
            "created_at": SERVER_TIME,
            "history": history,
        }
        tx.set(feedback_ref, updated_doc)
        tx.update(assignment_ref, {"updated_at": SERVER_TIME})
        return {"id": assignment_id, **updated_doc}

    return run_transaction(work)


@db_function
def get_feedback(user: dict, assignment_id: str) -> Optional[dict]:
    """피드백 코멘트를 읽는다. 실습생에게는 수정 이력(history)을 제외하고 돌려준다 (03 7장)."""
    check_role(user, ROLE_INSTRUCTOR, ROLE_STUDENT)
    assignment = _get(ASSIGNMENTS, assignment_id)
    if assignment is None:
        raise InvalidState(MSG_NOT_FOUND)
    if user["role"] == ROLE_STUDENT:
        check_owner(user, assignment)
        if assignment.get("status") != FEEDBACK_DONE:
            return None

    doc = _get(FEEDBACK, assignment_id)
    if doc is not None and user["role"] == ROLE_STUDENT:
        doc.pop("history", None)
    return doc


def _latest_attempts_by_assignment() -> dict[str, dict]:
    """배정 ID별 최신 판독 리포트(attempts) 맵을 만든다."""
    latest: dict[str, dict] = {}
    for item in _all(ATTEMPTS):
        aid = item.get("assignment_id")
        if not aid:
            continue
        prev = latest.get(aid)
        if prev is None or item.get("attempt_no", 0) >= prev.get("attempt_no", 0):
            latest[aid] = item
    return latest


@db_function
def list_feedback_pending(user: dict) -> list[dict]:
    """S-09 피드백 대기 목록(채점 완료 배정)을 제출 시각 최신순으로 돌려준다 (06 7.9장)."""
    check_role(user, ROLE_INSTRUCTOR)
    students = {u["id"]: u.get("name", "") for u in _query(USERS, "role", ROLE_STUDENT)}
    attempts = _latest_attempts_by_assignment()

    rows: list[dict] = []
    for a in _query(ASSIGNMENTS, "status", GRADED):
        attempt = attempts.get(a["id"])
        if attempt is None:
            continue
        score = attempt.get("score") or {}
        rows.append({
            "assignment_id": a["id"],
            "case_id": a.get("case_id", ""),
            "student_uid": a.get("student_uid", ""),
            "student_name": students.get(a.get("student_uid"), ""),
            "submitted_at": attempt.get("submitted_at"),
            "label_ok": bool(score.get("label_ok")),
            "perfect": bool(score.get("perfect")),
            "is_mock": bool(attempt.get("is_mock")),
        })

    rows.sort(key=lambda r: (r["submitted_at"] is not None, r["submitted_at"] or 0), reverse=True)
    return rows


@db_function
def list_feedback_done(user: dict) -> list[dict]:
    """S-10 완료 업무 목록(피드백 완료 배정)을 코멘트 시각 최신순으로 돌려준다 (06 7.10장)."""
    check_role(user, ROLE_INSTRUCTOR)
    students = {u["id"]: u.get("name", "") for u in _query(USERS, "role", ROLE_STUDENT)}
    attempts = _latest_attempts_by_assignment()
    feedbacks = {f["id"]: f for f in _all(FEEDBACK)}

    rows: list[dict] = []
    for a in _query(ASSIGNMENTS, "status", FEEDBACK_DONE):
        attempt = attempts.get(a["id"])
        if attempt is None:
            continue
        fb = feedbacks.get(a["id"]) or {}
        score = attempt.get("score") or {}
        rows.append({
            "assignment_id": a["id"],
            "case_id": a.get("case_id", ""),
            "student_uid": a.get("student_uid", ""),
            "student_name": students.get(a.get("student_uid"), ""),
            "submitted_at": attempt.get("submitted_at"),
            "commented_at": fb.get("created_at"),
            "perfect": bool(score.get("perfect")),
            "is_mock": bool(attempt.get("is_mock")),
        })

    rows.sort(key=lambda r: (r["commented_at"] is not None, r["commented_at"] or 0), reverse=True)
    return rows


@db_function
def get_case_done_detail(user: dict, case_id: str) -> dict:
    """S-10 완료 업무의 케이스별 전체 학생 판독 리포트(채점 완료·피드백 완료)와 처리 이력을 돌려준다 (R-25, 03 7장, 06 7.10장)."""
    check_role(user, ROLE_INSTRUCTOR)
    case = _get(CASES, case_id)
    if case is None:
        raise InvalidState(MSG_NOT_FOUND)

    students = {u["id"]: u.get("name", "") for u in _query(USERS, "role", ROLE_STUDENT)}
    attempts = _latest_attempts_by_assignment()
    target_assignments = [
        a for a in _query(ASSIGNMENTS, "case_id", case_id)
        if a.get("status") in (GRADED, FEEDBACK_DONE)
    ]
    feedbacks = _get_many(FEEDBACK, (a["id"] for a in target_assignments))

    reports: list[dict] = []
    for a in target_assignments:
        attempt = attempts.get(a["id"])
        if attempt is None:
            continue
        score = attempt.get("score") or {}
        fb = feedbacks.get(a["id"]) or {}
        reports.append({
            "assignment_id": a["id"],
            "case_id": case_id,
            "student_uid": a.get("student_uid", ""),
            "student_name": students.get(a.get("student_uid"), ""),
            "status": a.get("status", ""),
            "label": attempt.get("label"),
            "label_ok": bool(score.get("label_ok")),
            "perfect": bool(score.get("perfect")),
            "submitted_at": attempt.get("submitted_at"),
            "commented_at": fb.get("created_at"),
            "is_mock": bool(attempt.get("is_mock")),
        })
    reports = _sort_newest(reports, "submitted_at")

    raw_logs = _query(PROCESSING_LOGS, "case_id", case_id)
    logs = [
        {
            **log,
            "student_name": students.get(log.get("created_by"), ""),
        }
        for log in raw_logs
    ]
    logs = _sort_newest(logs, "created_at")

    return {
        "case": case,
        "reports": reports,
        "processing_logs": logs,
    }
    
    
# === D 구역 === 과제 열기(배정 -> 판독 중), 임시 저장(draft), 처리 이력(processing_logs)·처리 결과 저장, 비교 실험 케이스 읽기
# 판독 화면에 돌려주는 케이스 필드. 정답·AI 결과는 넣지 않는다 (03 7장, R-18)
_REVIEW_CASE_FIELDS = ("view_path", "view_position", "width", "height")


@db_function
def open_assignment(user, assignment_id: str) -> dict:
    """실습생이 과제를 연다. 배정이면 판독 중으로 바꾸고 케이스·임시 저장 내용을 돌려준다 (06 8.2)."""
    # 채점 완료·피드백 완료면 상태만 돌려주고, 화면이 "이미 제출된 과제입니다." 를 보여 준다
    check_role(user, ROLE_STUDENT)

    def work(tx):
        """배정과 케이스를 다시 읽고, 처음 여는 것이면 판독 중으로 바꾼다."""
        ref = _ref(ASSIGNMENTS, assignment_id)
        assignment = _get_in_tx(tx, ref)
        if assignment is None:
            raise InvalidState(MSG_NOT_FOUND)
        case = _get_in_tx(tx, _ref(CASES, assignment["case_id"]))
        if case is None:
            raise InvalidState(MSG_NOT_FOUND)
        status = assignment["status"]
        if check_open(user, assignment):
            _set_status(tx, user, ref, assignment, IN_REVIEW, {"updated_at": SERVER_TIME})
            status = IN_REVIEW
        return {
            "assignment_id": assignment_id,
            "status": status,
            "case": {"id": case["id"], **{k: case.get(k) for k in _REVIEW_CASE_FIELDS}},
            "draft": assignment.get("draft") or {},
        }

    return run_transaction(work)


def _clean_draft(draft: dict, case: dict) -> dict:
    """임시 저장할 값을 02 5장 필드만 남겨 검사하고 정리한다. 틀리면 ValueError."""
    label = draft.get("label")
    if label is not None and label not in LABELS:
        raise ValueError(f"잘못된 판단 값: {label!r}")
    zones = list(draft.get("zones") or [])
    if any(z not in ZONES for z in zones):
        raise ValueError(f"잘못된 구역 값: {zones!r}")
    processing = []
    for item in draft.get("processing") or []:
        check_settings(item["algorithm"], item["params"])
        processing.append({"algorithm": item["algorithm"], "params": dict(item["params"])})
    roi = draft.get("roi") or {}
    roi_source = {}
    if roi:
        check_roi(roi, case["width"], case["height"])  # 05 9.1 문구로 거절
        roi = {k: int(roi[k]) for k in ("x", "y", "w", "h")}  # numpy 정수는 Firestore에 저장되지 않는다
        source = draft.get("roi_source") or {}
        if source:
            check_settings(source["algorithm"], source["params"])
            roi_source = {"algorithm": source["algorithm"], "params": dict(source["params"])}
    return {
        "label": label,
        "zones": sort_zones(zones),
        "memo": str(draft.get("memo") or ""),
        "processing": processing,
        "roi": roi,
        "roi_source": roi_source,
        "saved_at": SERVER_TIME,
    }


@db_function
def save_draft(user, assignment_id: str, draft: dict) -> None:
    """판단·구역·메모·사용한 처리·ROI·ROI 기준 처리를 임시 저장한다 (덮어씀, 05 10.1)."""
    check_role(user, ROLE_STUDENT)

    def work(tx):
        """배정을 다시 읽어서 판독 중일 때만 draft 를 덮어쓴다."""
        ref = _ref(ASSIGNMENTS, assignment_id)
        assignment = _get_in_tx(tx, ref)
        if assignment is None:
            raise InvalidState(MSG_NOT_FOUND)
        check_save_draft(user, assignment)
        case = _get_in_tx(tx, _ref(CASES, assignment["case_id"]))
        if case is None:
            raise InvalidState(MSG_NOT_FOUND)
        tx.update(ref, {"draft": _clean_draft(draft, case), "updated_at": SERVER_TIME})

    run_transaction(work)


@db_function
def list_processing_logs(user, assignment_id: str) -> list[dict]:
    """배정의 실습생이 그 케이스에서 저장한 처리 이력을 최신순으로 돌려준다 (03 7장: 실습생은 본인 것, 지도자는 전체)."""
    check_role(user, ROLE_STUDENT, ROLE_INSTRUCTOR)
    assignment = _get(ASSIGNMENTS, assignment_id)
    if assignment is None:
        raise InvalidState(MSG_NOT_FOUND)
    if user["role"] == ROLE_STUDENT:
        check_owner(user, assignment)
    logs = _query(PROCESSING_LOGS, "case_id", assignment["case_id"])
    return _sort_newest([r for r in logs if r.get("created_by") == assignment["student_uid"]], "created_at")


@db_function
def save_processing_result(user, assignment_id: str, view_image, algorithm: str, params: dict, roi: dict) -> Optional[str]:
    """처리 결과 PNG와 처리 이력을 저장하고 이력 ID를 돌려준다. 마지막 저장과 설정이 같으면 None (05 16.2)."""
    # None 이면 화면이 "같은 설정의 처리 결과가 이미 저장되어 있습니다." 안내를 보여 준다
    check_role(user, ROLE_STUDENT)
    assignment = _get(ASSIGNMENTS, assignment_id)
    if assignment is None:
        raise InvalidState(MSG_NOT_FOUND)
    check_save_draft(user, assignment)  # 처리 결과 [저장]도 본인 과제·판독 중일 때만 (03 3장)
    roi = {k: int(roi[k]) for k in ("x", "y", "w", "h")} if roi else {}
    if roi:
        check_roi(roi, view_image.shape[1], view_image.shape[0])
    result = apply_processing(view_image, algorithm, params)

    logs = list_processing_logs(user, assignment_id)
    if logs and tuple(logs[0].get(k) for k in ("algorithm", "params", "roi")) == (algorithm, params, roi):
        return None

    ref = _ref(PROCESSING_LOGS)
    case_id = assignment["case_id"]
    ok, png = cv2.imencode(".png", result)
    if not ok:
        raise RuntimeError(f"처리 결과를 PNG로 바꾸지 못했습니다: {case_id}")
    path = storage.save_result_bytes(f"{case_id}_{ref.id}.png", png.tobytes())

    def work(tx):
        """배정을 다시 읽어 아직 판독 중일 때만 처리 이력을 쓴다."""
        check_save_draft(user, _get_in_tx(tx, _ref(ASSIGNMENTS, assignment_id)))
        tx.set(ref, {
            "case_id": case_id,
            "created_by": user["uid"],
            "algorithm": algorithm,
            "version": PROCESSING_VERSION,
            "params": dict(params),
            "roi": roi,
            "roi_stats": roi_stats(result, roi) if roi else {},
            "result_path": path,
            "created_at": SERVER_TIME,
        })

    try:
        run_transaction(work)
    except Exception:
        storage.delete_result_file(path)  # 기록이 실패하면 방금 저장한 PNG를 지운다 (05 16.1)
        raise
    return ref.id


@db_function
def get_experiment_case(user, case_id: str) -> dict:
    """비교 실험용으로 케이스의 보기용 영상 경로·크기와 정답 판단·박스를 돌려준다 (05 7.3, 지도자만)."""
    check_role(user, ROLE_INSTRUCTOR)
    case, answer = _get(CASES, case_id), _get(ANSWER_KEYS, case_id)
    if case is None or answer is None:
        raise InvalidState(MSG_NOT_FOUND)
    return {
        "case_id": case_id,
        **{k: case.get(k) for k in ("view_path", "width", "height")},
        "label": answer["label"],
        "boxes": answer.get("boxes") or [],
    }
