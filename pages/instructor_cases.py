"""S-06 케이스 목록: 지도자가 케이스를 찾고 배정·배정 취소를 한다 (R-06, R-12, R-14)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from pacs import db, storage
from pacs.config import (
    ANSWER_FILTER_NONE,
    ANSWER_PAGE,
    ASSIGNED,
    CASE_PENDING_ANSWER,
    CASE_READY,
    FEEDBACK_DONE,
    GRADED,
    LABEL_NAMES,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    REPORT_PAGE,
    ROLE_INSTRUCTOR,
    STATUS_NAMES,
)
from pacs.status import MSG_LOAD_FAILED, InvalidState, PermissionDenied
from ui.common import format_time, require_login, status_cell_style, status_label

APP_DIR = Path(__file__).resolve().parent.parent

# 화면 문구 (06 4.5, 4.8, 7.6)
TITLE = "케이스 목록"
PENDING_NOTICE = "정답 대기 케이스 {n}건"
MSG_EMPTY = "조건에 맞는 케이스가 없습니다."
MSG_ASSIGNED = "{case_id}: {n}명에게 배정했습니다."
MSG_SKIPPED = " 이미 이 케이스를 배정받은 학생: {names}"
MSG_PENDING_EXCLUDED = "정답 대기 케이스는 배정할 수 없습니다: {ids}"
MSG_CANCELLED = "배정을 취소했습니다."
CONFIRM_CANCEL = ("{name}의 {case_id} 배정을 취소합니다. 취소한 배정은 실습생에게 보이지 않으며, "
    "나중에 다시 배정할 수 있습니다. 취소할까요?")
MOCK_LABEL = "모의 데이터"
PREVIEW_WIDTH = 220  # 케이스 상세 영상 미리보기 폭(px, 06 7.6 "작게")
CANCEL_LABEL = "배정 취소"

# 검색 칸의 선택지. None 은 "전체"
LABEL_OPTIONS = [None, LABEL_NORMAL, LABEL_PNEUMONIA, ANSWER_FILTER_NONE]
LABEL_OPTION_NAMES = {None: "전체", **LABEL_NAMES, ANSWER_FILTER_NONE: "정답 없음"}
STATUS_OPTIONS = [None, CASE_PENDING_ANSWER, CASE_READY]

# 세션 키: 결과 문구, 처리할 배정, 검색 조건과 표 번호, 배정 현황에 보였던 배정 ID
_FLASH_KEY = "s06_flash"
_ASSIGN_KEY = "s06_assigning"
_FILTERS_KEY = "s06_filters"
_TABLE_NO_KEY = "s06_table_no"
_SHOWN_IDS_KEY = "s06_shown_{case_id}"

logger = logging.getLogger(__name__)


def flash(kind: str, text: str) -> None:
    """다음 실행에서 보여 줄 문구를 쌓아 둔다. kind 는 success / error."""
    st.session_state.setdefault(_FLASH_KEY, []).append((kind, text))


def show_flash() -> None:
    """쌓아 둔 결과 문구를 보여 주고 지운다."""
    for kind, text in st.session_state.pop(_FLASH_KEY, []):
        (st.success if kind == "success" else st.error)(text)


def assign_message(result: dict) -> str:
    """배정 결과로 성공 문구를 만든다. 이미 받은 학생이 있으면 이름을 덧붙인다."""
    text = MSG_ASSIGNED.format(case_id=result["case_id"], n=len(result["assigned"]))
    if result["skipped"]:
        text += MSG_SKIPPED.format(names=", ".join(result["skipped"]))
    return text


def open_page(path: str, **params) -> None:
    """화면 파일이 있으면 그 화면으로 간다. 아직 없으면 가지 않는다."""
    if (APP_DIR / path).exists():
        st.switch_page(path, query_params=params)


def case_table(rows: list[dict]) -> pd.DataFrame:
    """케이스 목록 표를 만든다."""
    return pd.DataFrame([{
        "케이스 ID": r["id"],
        "등록일": format_time(r["registered_at"]),
        "촬영 방향": r["view_position"] or "",
        "정답 판단": LABEL_NAMES.get(r["label"], "—"),
        "상태": status_label(r["status"]),
        "배정 인원": r["assigned_count"],
    } for r in rows])


def assignment_table(rows: list[dict]) -> pd.DataFrame:
    """배정 현황 표를 만든다. 배정 상태 줄에만 [배정 취소]가 있다."""
    return pd.DataFrame([{
        "실습생": r["student_name"],
        "상태": status_label(r["status"]),
        "배정 시각": format_time(r["created_at"]),
        "제출 시각": format_time(r["submitted_at"]),
        MOCK_LABEL: MOCK_LABEL if r["is_mock"] else "",
        CANCEL_LABEL: CANCEL_LABEL if r["status"] == ASSIGNED else None,
    } for r in rows])


def run_assign(user: dict, case_ids: list[str], student_uids: list[str]) -> None:
    """고른 케이스마다 배정하고 케이스마다 결과를 한 줄씩 남긴다."""
    for case_id in case_ids:
        try:
            flash("success", assign_message(db.assign_case(user, case_id, student_uids)))
        except (PermissionDenied, InvalidState) as e:
            flash("error", f"{case_id}: {e.message}")


@st.dialog(CANCEL_LABEL)
def confirm_cancel(user: dict, row: dict) -> None:
    """배정 취소를 한 번 더 묻는다."""
    st.write(CONFIRM_CANCEL.format(name=row["student_name"], case_id=row["id"].split("_")[0]))
    with st.container(horizontal=True):
        if st.button("닫기"):
            st.rerun()
        if st.button(CANCEL_LABEL, key="cancel_confirm"):
            try:
                db.cancel_assignment(user, row["id"])
            except (PermissionDenied, InvalidState) as e:
                st.error(e.message)
                return
            flash("success", MSG_CANCELLED)
            st.rerun()


def show_filters(students: list[dict]) -> dict:
    """검색 칸을 그리고 검색 조건을 돌려준다."""
    names = {s["uid"]: s["name"] for s in students}
    with st.container(horizontal=True, vertical_alignment="bottom"):
        keyword = st.text_input("케이스 ID", key="f_keyword")
        date_from = st.date_input("등록일 시작", value=None, key="f_from")
        date_to = st.date_input("등록일 끝", value=None, key="f_to")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        label = st.selectbox("정답 판단", LABEL_OPTIONS, format_func=LABEL_OPTION_NAMES.get, key="f_label")
        status = st.selectbox("케이스 상태", STATUS_OPTIONS,
                        format_func=lambda s: STATUS_NAMES[s] if s else "전체", key="f_status")
        student_uid = st.selectbox("담당 학생", [None, *names],
                        format_func=lambda u: names[u] if u else "전체", key="f_student")
    return {"keyword": keyword, "date_from": date_from, "date_to": date_to,
            "label": label, "status": status, "student_uid": student_uid}


def cases_table_key(filters: dict) -> str:
    """검색 조건이 바뀌면 표 key를 바꿔 이전 선택을 비운다."""
    if st.session_state.get(_FILTERS_KEY) != filters:
        st.session_state[_FILTERS_KEY] = filters
        st.session_state[_TABLE_NO_KEY] = st.session_state.get(_TABLE_NO_KEY, 0) + 1
    return f"cases_table_{st.session_state[_TABLE_NO_KEY]}"


def show_preview(case: dict) -> None:
    """보기용 영상 미리보기. 못 읽으면 건너뛴다."""
    if not case.get("view_path"):
        return
    try:
        st.image(storage.read_file_bytes(case["view_path"]), width=PREVIEW_WIDTH, alt=f"{case['id']} 영상 미리보기")
    except Exception as e:  # 오류 내용은 로그에만
        logger.error("instructor_cases.preview case=%s %s(%s)", case["id"], type(e).__name__, e)


def show_detail(user: dict, case: dict) -> None:
    """고른 케이스 하나의 정보와 배정 현황을 보여 준다."""
    with st.container(border=True):
        st.subheader(case["id"])
        zones = ", ".join(case["zones"]) or "없음"
        answer = f"{LABEL_NAMES[case['label']]} · 구역 {zones}" if case["label"] else "—"
        with st.container(horizontal=True):
            show_preview(case)
            st.table({"촬영 방향": case["view_position"] or "", "등록일": format_time(case["registered_at"]),
                    "상태": status_label(case["status"]), "정답": answer},
                    border="horizontal", width="content", alt="케이스 정보와 정답 요약")
        button = "정답 입력" if case["status"] == CASE_PENDING_ANSWER else "정답 보기·수정"
        if st.button(button, key="open_answer"):
            open_page(ANSWER_PAGE, case=case["id"])

        rows = db.list_case_assignments(user, case["id"])
        if not rows:
            return
        # 클릭·선택은 줄 번호로 오므로, 그 표에 보였던 배정 ID로 바꿔 찾는다
        ids_key = _SHOWN_IDS_KEY.format(case_id=case["id"])
        shown = st.session_state.get(ids_key, [])
        st.session_state[ids_key] = [r["id"] for r in rows]
        by_id = {r["id"]: r for r in rows}

        def row_at(i: int) -> dict | None:
            """보였던 표의 i번째 줄에 해당하는 배정."""
            return by_id.get(shown[i]) if i < len(shown) else None

        st.markdown("**배정 현황**")
        click_key = f"cancel_click_{case['id']}"
        click = st.session_state.get(click_key)
        event = st.dataframe(
            assignment_table(rows).style.map(status_cell_style, subset=["상태"]),
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"assignment_table_{case['id']}",
            alt="이 케이스의 학생별 배정 현황",
            column_config={CANCEL_LABEL: st.column_config.ButtonColumn(" ", key=click_key)},
        )
        target = row_at(click["row"]) if click is not None else None
        if target and target["status"] == ASSIGNED:
            confirm_cancel(user, target)
        selected = row_at(event.selection.rows[0]) if event.selection.rows else None
        if selected and selected["status"] in (GRADED, FEEDBACK_DONE):
            open_page(REPORT_PAGE, assignment=selected["id"])


def show_pending_notice(count: int) -> None:
    """정답 대기 케이스 수와 [정답 대기만 보기]. 걸러진 상태면 [전체 보기]."""
    if count == 0:
        return
    with st.container(horizontal=True, vertical_alignment="center"):
        st.info(PENDING_NOTICE.format(n=count))
        if st.session_state.get("f_status") == CASE_PENDING_ANSWER:
            st.button("전체 보기", key="show_all", on_click=lambda: st.session_state.update(f_status=None))
        else:
            st.button("정답 대기만 보기", key="only_pending",
                    on_click=lambda: st.session_state.update(f_status=CASE_PENDING_ANSWER))


def show_assign(user: dict, students: list[dict], picked: list[dict], job: tuple | None) -> None:
    """고른 케이스의 배정 칸. 정답 대기는 빼고, 처리 중에는 [배정]을 끈다."""
    pending = [c["id"] for c in picked if c["status"] == CASE_PENDING_ANSWER]
    if pending:
        st.caption(MSG_PENDING_EXCLUDED.format(ids=", ".join(pending)))
    case_ids = [c["id"] for c in picked if c["status"] != CASE_PENDING_ANSWER]
    if not case_ids:
        return
    names = {s["uid"]: s["name"] for s in students}
    with st.container(horizontal=True, vertical_alignment="bottom"):
        uids = st.multiselect("실습생", list(names), format_func=names.get, key="assign_students")
        st.button("배정", key="assign", disabled=not uids or job is not None,
                  on_click=lambda: st.session_state.update({_ASSIGN_KEY: (case_ids, uids)}))
    if job is not None:
        run_assign(user, *job)
        st.rerun()


def main() -> None:
    """케이스 목록 화면을 그린다."""
    user = require_login(ROLE_INSTRUCTOR)
    st.title(TITLE)
    show_flash()
    # [배정]을 누른 다음 실행에서 꺼낸다. 배정 칸까지 못 가면(읽기 실패·결과 없음) 그냥 버려진다
    job = st.session_state.pop(_ASSIGN_KEY, None)
    try:
        students = db.list_students(user)
        notice = st.container()  # 정답 대기 안내는 검색 칸 위에 둔다
        filters = show_filters(students)
        result = db.list_cases(user, **filters)
        with notice:
            show_pending_notice(result["pending_count"])
        rows = result["rows"]
        if not rows:
            st.info(MSG_EMPTY)
            return
        event = st.dataframe(
            case_table(rows).style.map(status_cell_style, subset=["상태"]),
            hide_index=True,
            on_select="rerun",
            selection_mode="multi-row",
            key=cases_table_key(filters),
            alt="검색 조건에 맞는 케이스 목록",
        )
        picked = [rows[i] for i in event.selection.rows if i < len(rows)]
        show_assign(user, students, picked, job)
        if len(picked) == 1:
            show_detail(user, picked[0])
    except (PermissionDenied, InvalidState) as e:
        st.error(e.message)
    except Exception as e:  # 오류 내용은 로그에만
        logger.error("instructor_cases.main uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)


main()
