"""여러 페이지가 함께 쓰는 화면 코드 """

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import streamlit as st

from pacs import auth
from pacs.config import KST, STATUS_NAMES, STATUS_TEXT_COLORS, TIME_FORMAT
from pacs.status import MSG_NOT_LOGGED_IN, MSG_PERMISSION

# 로그인 화면에 "로그인이 필요합니다."를 띄우라는 표시 (세션 키)
_LOGIN_NOTICE_KEY = "login_notice"


def request_login_notice() -> None:
    """다음 로그인 화면에 "로그인이 필요합니다."를 보여 주도록 표시해 둔다."""
    st.session_state[_LOGIN_NOTICE_KEY] = True


def take_login_notice() -> Optional[str]:
    """표시해 둔 로그인 안내 문구를 꺼내고 표시를 지운다. 없으면 None."""
    if st.session_state.pop(_LOGIN_NOTICE_KEY, False):
        return MSG_NOT_LOGGED_IN
    return None


def require_login(*roles: str) -> dict:
    """페이지 첫 줄에서 로그인·역할을 확인하고 로그인 사용자를 돌려준다 (상태·권한 규칙 10장)."""
    user = auth.current_user(st.session_state)
    if user is None:
        request_login_notice()
        st.rerun()
    if roles and user["role"] not in roles:
        st.error(MSG_PERMISSION)
        st.stop()
    return user


def format_time(value: Optional[datetime]) -> str:
    """저장된 시각을 한국 시간 "YYYY-MM-DD HH:mm" 으로 바꾼다. 없으면 빈 글자 (N-10, 화면 명세서 4.2)."""
    if value is None:
        return ""
    if value.tzinfo is None:  # 시간대가 없으면 UTC로 본다 (Firestore는 UTC로 저장)
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(KST).strftime(TIME_FORMAT)


def status_label(status: Optional[str]) -> str:
    """상태 코드를 화면 이름으로 바꾼다 (화면 명세서 4.3)."""
    return STATUS_NAMES.get(status, status or "")


def status_cell_style(label: str) -> str:
    """표의 상태 칸 글자를 상태 색(어두운 바탕에서 보이는 밝은 색)으로 칠하는 CSS를 돌려준다 (화면 명세서 4.3)."""
    for code, name in STATUS_NAMES.items():
        if name == label:
            return f"color: {STATUS_TEXT_COLORS[code]}; font-weight: 600"
    return ""
