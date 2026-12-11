"""S-11 결과 표: 지도자가 학생별·케이스별 정답률을 본다 (R-23, 화면 명세서 7.11)."""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from pacs import db, stats
from pacs.config import RESULTS_CACHE_TTL, ROLE_INSTRUCTOR
from pacs.status import MSG_LOAD_FAILED, PermissionDenied
from ui.common import require_login

# 화면 문구 (화면 명세서 7.11, 4.6)
TITLE = "결과 표"
STUDENT_TABLE = "학생별 표"
CASE_TABLE = "케이스별 표"
MOCK_NOTE = "모의 판독 리포트 {n}개 포함"
STUDENT_COLUMNS = {"student": "실습생", "progress": "진행", "label_rate": "판단 정답률", "zone_rate": "구역 적중률"}
CASE_COLUMNS = {"case_id": "케이스 ID", "answer_label": "정답 판단", "case_rate": "케이스별 정답률"}


@st.cache_data(ttl=RESULTS_CACHE_TTL, show_spinner=False)
def load_tables(uid: str, role: str) -> tuple[list[dict], list[dict], int]:
    """결과 표 데이터를 읽어 학생별 줄·케이스별 줄·모의 리포트 수를 만든다. 짧게 캐시한다 (N-08)."""
    data = db.load_results({"uid": uid, "role": role})
    counted = stats.counted_attempts(data["attempts"], data["assignments"])
    return (
        stats.student_rows(data["students"], data["assignments"], data["attempts"]),
        stats.case_rows(data["answers"], data["assignments"], data["attempts"]),
        stats.count_mock(counted),
    )


def table(rows: list[dict], columns: dict[str, str]) -> pd.DataFrame:
    """줄 목록을 화면 열 이름으로 바꾼 표로 만든다. 줄이 없어도 열 이름은 보인다."""
    return pd.DataFrame(rows, columns=list(columns)).rename(columns=columns)


def main() -> None:
    """결과 표 화면을 그린다."""
    user = require_login(ROLE_INSTRUCTOR)
    st.title(TITLE)
    try:
        students, cases, mock = load_tables(user["uid"], user["role"])
    except PermissionDenied as e:
        st.error(e.message)
        st.stop()
    except Exception as e:  # Firestore 연결·인증 실패 등: 화면에는 안내 문구만, 내용은 서버 콘솔에 (01 규칙서 11.1)
        logging.getLogger(__name__).error("instructor_results.main uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
        st.stop()
    st.subheader(STUDENT_TABLE)
    st.dataframe(table(students, STUDENT_COLUMNS), hide_index=True)
    st.subheader(CASE_TABLE)
    st.dataframe(table(cases, CASE_COLUMNS), hide_index=True)
    st.caption(MOCK_NOTE.format(n=mock))


main()
