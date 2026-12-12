"""S-09 피드백 대기 화면."""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from pacs import config, db
from pacs.config import ROLE_INSTRUCTOR
from pacs.status import MSG_LOAD_FAILED, PermissionDenied
from ui.common import format_time, require_login

TITLE = "피드백 대기"
MSG_NO_PENDING = "피드백을 기다리는 판독 리포트가 없습니다."
REPORT_PAGE = getattr(config, "REPORT_PAGE", "pages/report.py")

logger = logging.getLogger(__name__)


def main() -> None:
    """채점이 끝나고 코멘트를 아직 달지 않은 판독 리포트 목록을 보여 준다."""
    user = require_login(ROLE_INSTRUCTOR)
    st.title(TITLE)

    try:
        rows = db.list_feedback_pending(user)
    except PermissionDenied as e:
        st.error(e.message)
        return
    except Exception as e:
        logger.error("instructor_feedback.main uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
        return

    if not rows:
        st.info(MSG_NO_PENDING)
        return

    table_rows = [
        {
            "케이스 ID": r["case_id"],
            "실습생": r["student_name"],
            "제출 시각": format_time(r["submitted_at"]),
            "판단 정답": "○" if r["label_ok"] else "×",
            "완전 정답": "○" if r["perfect"] else "×",
            "구분": "모의 데이터" if r["is_mock"] else "",
        }
        for r in rows
    ]

    event = st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    selected = event.selection.rows if event and event.selection else []
    if selected:
        chosen = rows[selected[0]]
        st.switch_page(REPORT_PAGE, query_params={"assignment": chosen["assignment_id"]})


main()