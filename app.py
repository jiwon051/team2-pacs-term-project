"""로그인 화면 (실행: streamlit run app.py)"""
import streamlit as st

from firebase_client import LoginError, sign_in
from guard import require_login

st.set_page_config(page_title="흉부 X-ray 판독 연습 PACS")

ERROR_TEXT = {
    "INVALID_LOGIN_CREDENTIALS": "이메일 또는 비밀번호가 틀렸습니다.",
    "INVALID_PASSWORD": "이메일 또는 비밀번호가 틀렸습니다.",
    "EMAIL_NOT_FOUND": "이메일 또는 비밀번호가 틀렸습니다.",
    "INVALID_EMAIL": "이메일 형식이 올바르지 않습니다.",
    "USER_DISABLED": "사용이 중지된 계정입니다.",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "시도가 너무 많습니다. 잠시 후 다시 시도하세요.",
    "NO_ROLE": "역할이 지정되지 않은 계정입니다. 관리자에게 문의하세요.",
}

if "user" not in st.session_state:
    st.title("로그인")
    st.caption("공개 데이터 기반 모의 케이스 · 교육용")
    with st.form("login"):
        email = st.text_input("이메일")
        password = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("로그인")
    if submitted:
        try:
            st.session_state["user"] = sign_in(email.strip(), password)
            st.rerun()
        except LoginError as e:
            st.error(ERROR_TEXT.get(str(e), f"로그인에 실패했습니다. ({e})"))
else:
    user = require_login()
    st.title("흉부 X-ray 판독 연습 PACS")
    st.success(f"{user['name']}님, 로그인되었습니다.")
