"""S-05 내 판독 기록: 실습생이 제출한 판독 리포트를 다시 보고 내 정답률을 본다 (R-16, 화면 명세서 7.5)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from pacs import db, stats
from pacs.config import LABEL_NAMES, REPORT_PAGE, ROLE_STUDENT
from pacs.status import MSG_LOAD_FAILED, PermissionDenied
from ui.common import format_time, require_login, status_cell_style, status_label

APP_DIR = Path(__file__).resolve().parent.parent

# 화면 문구 (화면 명세서 7.5, 4.6, 4.8)
TITLE = "내 판독 기록"
LABEL_RATE = "판단 정답률"
ZONE_RATE = "구역 적중률"
FILTER_ALL = "전체"
FILTER_WRONG = "틀린 것"
MSG_EMPTY = "제출한 판독이 없습니다."
MOCK_LABEL = "모의 데이터"
MARK_OK, MARK_NG = "○", "×"


def _score(row: dict) -> dict:
    """판독 리포트의 채점 결과를 돌려준다. 없으면 빈 dict."""
    return row.get("score") or {}


def my_rates(rows: list[dict]) -> tuple[str, str]:
    """내 판단 정답률·구역 적중률을 첫 제출만으로 계산해 표시 글자로 돌려준다 (계산·처리 규칙 6장)."""
    assignments = [{"id": r["assignment_id"], "status": r["status"]} for r in rows]
    counted = stats.counted_attempts(rows, assignments)
    return stats.format_rate(*stats.label_counts(counted)), stats.format_rate(*stats.zone_counts(counted))


def filter_rows(rows: list[dict], choice: str) -> list[dict]:
    """[틀린 것]이면 완전 정답이 아닌(score.perfect 가 거짓) 리포트만 남긴다."""
    if choice == FILTER_WRONG:
        return [r for r in rows if not _score(r).get("perfect")]
    return list(rows)


def sort_newest(rows: list[dict]) -> list[dict]:
    """제출 시각 최신순으로 놓는다. 시각이 없는 줄은 맨 뒤로 보낸다."""
    with_time = sorted((r for r in rows if r.get("submitted_at") is not None),
                       key=lambda r: r["submitted_at"], reverse=True)
    return with_time + [r for r in rows if r.get("submitted_at") is None]


def mark(value) -> str:
    """참·거짓을 ○/× 로 쓴다."""
    return MARK_OK if value else MARK_NG


def history_table(rows: list[dict]) -> pd.DataFrame:
    """내 판독 기록 표를 만든다 (화면 명세서 7.5 열)."""
    records = []
    for r in rows:
        score = _score(r)
        records.append({
            "케이스 ID": r["case_id"],
            "제출 시각": format_time(r["submitted_at"]),
            "내 판단": LABEL_NAMES.get(r["label"], r["label"] or ""),
            "판단 정답": mark(score.get("label_ok")),
            "적중": len(score.get("hit") or []),
            "누락": len(score.get("miss") or []),
            "과잉": len(score.get("over") or []),
            "완전 정답": mark(score.get("perfect")),
            "상태": status_label(r["status"]),
            MOCK_LABEL: MOCK_LABEL if r.get("is_mock") else "",
        })
    columns = ["케이스 ID", "제출 시각", "내 판단", "판단 정답", "적중", "누락", "과잉", "완전 정답", "상태", MOCK_LABEL]
    return pd.DataFrame(records, columns=columns)


def open_report(row: dict) -> None:
    """고른 줄의 판독 리포트(S-04)를 연다. 그 화면 파일이 아직 없으면 열지 않는다."""
    if (APP_DIR / REPORT_PAGE).exists():
        st.switch_page(REPORT_PAGE, query_params={"assignment": row["assignment_id"]})


def main() -> None:
    """내 판독 기록 화면을 그린다."""
    user = require_login(ROLE_STUDENT)
    st.title(TITLE)
    try:
        rows = db.list_my_attempts(user)
    except PermissionDenied as e:
        st.error(e.message)
        st.stop()
    except Exception as e:  # Firestore 연결·인증 실패 등: 화면에는 안내 문구만, 내용은 서버 콘솔에 (01 규칙서 11.1)
        logging.getLogger(__name__).error("student_history.main uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
        st.stop()

    label_rate, zone_rate = my_rates(rows)
    col_label, col_zone = st.columns(2)
    col_label.metric(LABEL_RATE, label_rate)
    col_zone.metric(ZONE_RATE, zone_rate)

    if not rows:
        st.info(MSG_EMPTY)
        return
    choice = st.radio("거르기", [FILTER_ALL, FILTER_WRONG], horizontal=True, label_visibility="collapsed",
                      key="history_filter")
    shown = sort_newest(filter_rows(rows, choice))
    event = st.dataframe(
        history_table(shown).style.map(status_cell_style, subset=["상태"]),
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"history_{choice}",  # 거르기를 바꾸면 이전 선택이 다른 줄로 옮겨 가지 않게 표를 새로 만든다
    )
    selected = [i for i in event.selection.rows if i < len(shown)]
    if selected:
        open_report(shown[selected[0]])


main()
