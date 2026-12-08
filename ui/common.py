"""여러 페이지가 함께 쓰는 화면 코드 """

from __future__ import annotations

from typing import Optional

import streamlit as st

from pacs import auth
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
