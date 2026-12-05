"""모든 페이지 첫 줄에서 부르는 로그인·역할 확인.

    from guard import require_login
    user = require_login()                      # 로그인만 확인
    user = require_login(roles=["instructor"])  # 지도자만

주의: 이것은 '화면' 단계의 검사다. 데이터를 읽고 쓰는 함수 안에서도
반드시 user['uid'], user['role']로 다시 검사해야 한다 (안내문 3쪽).
"""
import streamlit as st


def require_login(roles=None) -> dict:
    user = st.session_state.get("user")
    if not user:
        st.warning("로그인이 필요합니다.")
        st.page_link("app.py", label="로그인 화면으로 가기")
        st.stop()
    if roles and user["role"] not in roles:
        st.error("이 화면에 접근할 권한이 없습니다.")
        st.stop()
    with st.sidebar:
        role_name = "지도자" if user["role"] == "instructor" else "실습생"
        st.caption(f"{user['name']} · {role_name}")
        if st.button("로그아웃"):
            st.session_state.pop("user", None)
            st.rerun()
    return user
