import streamlit as st
from guard import require_login

user = require_login(roles=["instructor"])
st.title("지도자 테스트 페이지")
st.write(f"{user['name']}님은 지도자 권한으로 이 화면을 볼 수 있어요.")
