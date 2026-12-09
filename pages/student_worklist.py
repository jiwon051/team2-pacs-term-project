"""S-02 내 과제: 실습생이 배정받은 과제를 상태별 탭으로 보고 연다 (R-14, 화면 명세서 7.2)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from pacs import db
from pacs.config import (
    REPORT_PAGE,
    REVIEW_PAGE,
    ROLE_STUDENT,
    STUDENT_TABS,
    TAB_FEEDBACK,
    TAB_GRADED,
    TAB_UNREAD,
)
from pacs.status import PermissionDenied
from ui.common import format_time, require_login, status_cell_style, status_label

APP_DIR = Path(__file__).resolve().parent.parent

# 화면 문구 (화면 명세서 4.8, 4.6)
TITLE = "내 과제"
EMPTY_MESSAGES = {
    TAB_UNREAD: "배정된 과제가 없습니다.",
    TAB_GRADED: "제출한 과제가 없습니다.",
    TAB_FEEDBACK: "피드백을 받은 과제가 없습니다.",
}
MOCK_LABEL = "모의 데이터"


def table_for(tab: str, rows: list[dict]) -> pd.DataFrame:
    """탭에 맞는 열로 워크리스트 표를 만든다 (화면 명세서 7.2)."""
    records = []
    for r in rows:
        record = {
            "케이스 ID": r["case_id"],
            "촬영 방향": r["view_position"] or "",
            "배정 시각": format_time(r["assigned_at"]),
            "상태": status_label(r["status"]),
        }
        if tab in (TAB_GRADED, TAB_FEEDBACK):
            record["제출 시각"] = format_time(r["submitted_at"])
        if tab == TAB_FEEDBACK:
            record["코멘트 시각"] = format_time(r["commented_at"])
        if tab in (TAB_GRADED, TAB_FEEDBACK):
            record[MOCK_LABEL] = MOCK_LABEL if r["is_mock"] else ""
        records.append(record)
    return pd.DataFrame(records)


def open_row(tab: str, row: dict) -> None:
    """고른 줄을 연다: 미판독은 S-03, 나머지는 S-04. 그 화면 파일이 아직 없으면 열지 않는다."""
    target = REVIEW_PAGE if tab == TAB_UNREAD else REPORT_PAGE
    if (APP_DIR / target).exists():
        st.switch_page(target, query_params={"assignment": row["assignment_id"]})


def show_tab(tab: str, rows: list[dict]) -> None:
    """탭 하나의 워크리스트를 보여 주고, 줄을 고르면 해당 화면을 연다."""
    if not rows:
        st.info(EMPTY_MESSAGES[tab])
        return
    table = table_for(tab, rows)
    event = st.dataframe(
        table.style.map(status_cell_style, subset=["상태"]),
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"worklist_{tab}",
    )
    selected = event.selection.rows
    if selected:
        open_row(tab, rows[selected[0]])


def main() -> None:
    """내 과제 화면을 그린다."""
    user = require_login(ROLE_STUDENT)
    st.title(TITLE)
    try:
        worklist = db.list_my_worklist(user)
    except PermissionDenied as e:
        st.error(e.message)
        st.stop()
    tabs = st.tabs([f"{tab} ({len(worklist[tab])})" for tab in STUDENT_TABS])
    for area, tab in zip(tabs, STUDENT_TABS):
        with area:
            show_tab(tab, worklist[tab])


main()
