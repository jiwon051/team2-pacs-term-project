"""S-10 완료 업무 화면."""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
import streamlit as st

from pacs import config, db, storage
from pacs.config import (
    ALGORITHM_NAMES,
    LABEL_NAMES,
    PROCESSING_PARAMS,
    ROLE_INSTRUCTOR,
    STATUS_NAMES,
)
from pacs.report import NO_VALUE
from pacs.status import InvalidState, MSG_LOAD_FAILED, PermissionDenied
from ui.common import format_time, require_login

TITLE = "완료 업무"
MSG_NO_DONE = "피드백을 끝낸 판독 리포트가 없습니다."
MSG_NO_CASES = "등록된 케이스가 없습니다."
MSG_NO_CASE_REPORTS = "이 케이스에 제출된 판독 리포트가 없습니다."
MSG_NO_PROCESSING_LOGS = "이 케이스에 저장된 처리 이력이 없습니다."
REPORT_PAGE = config.REPORT_PAGE

logger = logging.getLogger(__name__)


def _format_params(params: Optional[dict], algorithm: str = "") -> str:
    """영상처리 파라미터 딕셔너리를 05 7.2 표 순서대로 읽기 쉬운 문자열로 바꾼다."""
    if not params:
        return NO_VALUE
    order = list(PROCESSING_PARAMS.get(algorithm, {}))
    keys = sorted(params, key=lambda k: order.index(k) if k in order else len(order))
    return ", ".join(f"{k}={params[k]}" for k in keys)


def _format_roi(roi: Optional[dict], roi_stats: Optional[dict]) -> str:
    """ROI 좌표·크기와 통계 요약을 한 줄 문자열로 만든다."""
    if not roi:
        return "없음"
    base = f"x={roi['x']}, y={roi['y']}, w={roi['w']}, h={roi['h']}"
    if roi_stats and "mean" in roi_stats and "std" in roi_stats:
        return f"{base} (평균 {roi_stats['mean']}, 표준편차 {roi_stats['std']})"
    return base


def _render_done_list(done_rows: list[dict]) -> None:
    """상단 피드백 완료 목록 표를 그리고 줄 선택 시 S-04로 이동한다."""
    st.subheader("피드백 완료 목록")
    if not done_rows:
        st.info(MSG_NO_DONE)
        return

    table_rows = [
        {
            "케이스 ID": r["case_id"],
            "실습생": r["student_name"],
            "제출 시각": format_time(r["submitted_at"]),
            "코멘트 시각": format_time(r["commented_at"]),
            "완전 정답": "○" if r["perfect"] else "×",
            "구분": "모의 데이터" if r["is_mock"] else "",
        }
        for r in done_rows
    ]

    event = st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="s10_done_list",
    )
    selected = event.selection.rows if event and event.selection else []
    if selected:
        chosen = done_rows[selected[0]]
        st.switch_page(REPORT_PAGE, query_params={"assignment": chosen["assignment_id"]})


def _render_log_preview(log: dict) -> None:
    """선택한 처리 이력의 설정 요약과 처리 결과 PNG 영상을 표시한다."""
    algo_name = ALGORITHM_NAMES.get(log.get("algorithm"), log.get("algorithm") or NO_VALUE)
    params_text = _format_params(log.get("params"), log.get("algorithm") or "")
    roi_text = _format_roi(log.get("roi"), log.get("roi_stats"))
    saved_text = format_time(log.get("created_at"))
    student_name = log.get("student_name") or NO_VALUE

    with st.container(border=True):
        st.markdown(f"**처리 결과 영상 · {student_name} · {algo_name}**")
        st.caption(f"파라미터: {params_text} | ROI: {roi_text} | 저장 시각: {saved_text}")
        result_path = log.get("result_path")
        if not result_path:
            st.error(MSG_LOAD_FAILED)
            return
        try:
            image_bytes = storage.read_file_bytes(result_path)
            st.image(
                image_bytes,
                caption=f"{log.get('case_id', '')} · {algo_name} ({params_text})",
                width="content",
            )
        except Exception as e:
            logger.error(
                "instructor_done.preview path=%s %s(%s)",
                result_path,
                type(e).__name__,
                e,
            )
            st.error(MSG_LOAD_FAILED)


def _render_case_section(user: dict, done_rows: list[dict]) -> None:
    """하단 케이스 선택 및 케이스별 전체 학생 판독 리포트·처리 이력을 표시한다."""
    st.divider()
    st.subheader("케이스별 리포트 · 처리 이력")

    try:
        cases_res = db.list_cases(user)
    except PermissionDenied as e:
        st.error(e.message)
        return
    except Exception as e:
        logger.error("instructor_done.cases uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
        return

    cases = cases_res.get("rows", []) if isinstance(cases_res, dict) else list(cases_res or [])
    if not cases:
        st.info(MSG_NO_CASES)
        return

    case_ids = [c["id"] for c in cases]
    case_labels = {
        c["id"]: (
            f"{c['id']} · {c.get('view_position') or '-'} · "
            f"{STATUS_NAMES.get(c.get('status'), c.get('status', ''))}"
        )
        for c in cases
    }

    default_index = 0
    if done_rows and done_rows[0].get("case_id") in case_ids:
        default_index = case_ids.index(done_rows[0]["case_id"])

    selected_case_id = st.selectbox(
        "케이스 선택",
        options=case_ids,
        index=default_index,
        format_func=lambda cid: case_labels.get(cid, cid),
        key="s10_case_select",
    )

    try:
        detail = db.get_case_done_detail(user, selected_case_id)
    except (PermissionDenied, InvalidState) as e:
        st.error(e.message)
        return
    except Exception as e:
        logger.error(
            "instructor_done.detail uid=%s case=%s %s(%s)",
            user.get("uid"),
            selected_case_id,
            type(e).__name__,
            e,
        )
        st.error(MSG_LOAD_FAILED)
        return

    reports = detail.get("reports") or []
    st.markdown("**학생별 판독 리포트 (채점 완료 · 피드백 완료)**")
    if not reports:
        st.info(MSG_NO_CASE_REPORTS)
    else:
        report_table = [
            {
                "실습생": r["student_name"],
                "상태": STATUS_NAMES.get(r["status"], r["status"]),
                "내 판단": LABEL_NAMES.get(r["label"], NO_VALUE),
                "판단 정답": "○" if r["label_ok"] else "×",
                "완전 정답": "○" if r["perfect"] else "×",
                "제출 시각": format_time(r["submitted_at"]),
                "코멘트 시각": format_time(r["commented_at"]) if r.get("commented_at") else NO_VALUE,
                "구분": "모의 데이터" if r["is_mock"] else "",
            }
            for r in reports
        ]
        rep_event = st.dataframe(
            pd.DataFrame(report_table),
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"s10_case_reports_{selected_case_id}",
        )
        rep_selected = rep_event.selection.rows if rep_event and rep_event.selection else []
        if rep_selected:
            chosen_rep = reports[rep_selected[0]]
            st.switch_page(REPORT_PAGE, query_params={"assignment": chosen_rep["assignment_id"]})

    logs = detail.get("processing_logs") or []
    st.markdown("**학생별 처리 이력**")
    if not logs:
        st.info(MSG_NO_PROCESSING_LOGS)
        return

    student_names = sorted({log.get("student_name") or NO_VALUE for log in logs})
    filtered_logs = logs
    if len(student_names) > 1:
        chosen_student = st.selectbox(
            "실습생 필터",
            options=["전체", *student_names],
            key=f"s10_log_student_{selected_case_id}",
        )
        if chosen_student != "전체":
            filtered_logs = [
                log for log in logs if (log.get("student_name") or NO_VALUE) == chosen_student
            ]

    log_table = [
        {
            "실습생": log.get("student_name") or NO_VALUE,
            "알고리즘": ALGORITHM_NAMES.get(log.get("algorithm"), log.get("algorithm") or NO_VALUE),
            "파라미터": _format_params(log.get("params"), log.get("algorithm") or ""),
            "ROI": _format_roi(log.get("roi"), log.get("roi_stats")),
            "저장 시각": format_time(log.get("created_at")),
        }
        for log in filtered_logs
    ]
    log_event = st.dataframe(
        pd.DataFrame(log_table),
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"s10_case_logs_{selected_case_id}",
    )
    log_selected = log_event.selection.rows if log_event and log_event.selection else []
    if log_selected:
        _render_log_preview(filtered_logs[log_selected[0]])


def main() -> None:
    """S-10 완료 업무 화면을 그린다."""
    user = require_login(ROLE_INSTRUCTOR)
    st.title(TITLE)

    try:
        done_rows = db.list_feedback_done(user)
    except PermissionDenied as e:
        st.error(e.message)
        return
    except Exception as e:
        logger.error("instructor_done.main uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
        return

    _render_done_list(done_rows)
    _render_case_section(user, done_rows)


main()