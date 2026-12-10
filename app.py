"""진입점: 로그인 화면(S-01), 사이드바, 페이지 등록."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import streamlit as st

from pacs import ai_model, auth, db
from pacs.config import ROLE_INSTRUCTOR, ROLE_NAMES, ROLE_STUDENT
from pacs.status import MSG_NOT_LOGGED_IN
from ui.common import take_login_notice

APP_DIR = Path(__file__).resolve().parent

# 화면 문구
SERVICE_NAME = "교육용 흉부 X-ray 판독 연습 PACS"
EDU_NOTICE = "공개 데이터 기반 모의 케이스 · 교육용 · 실제 진단 아님"
MODEL_PREPARING = "AI 모델을 준비하는 중입니다. 잠시만 기다려 주세요."

# 로그아웃 직후 표시 (세션 키). 로그아웃 뒤 로그인 화면에서는 "로그인이 필요합니다."를 띄우지 않는다.
_LOGGED_OUT_KEY = "just_logged_out"
# 로그인 직후 표시 (세션 키). 어느 주소로 들어왔든 역할별 첫 화면으로 보낸다.
_GO_HOME_KEY = "go_home"

# 페이지 목록: (파일, 제목, 쓸 수 있는 역할, 사이드바 메뉴에 보임). 메뉴 순서는 이 순서를 따른다.
PAGES = [
    ("pages/student_worklist.py", "내 과제", (ROLE_STUDENT,), True),
    ("pages/student_history.py", "내 판독 기록", (ROLE_STUDENT,), True),
    ("pages/student_review.py", "판독", (ROLE_STUDENT,), False),
    ("pages/instructor_cases.py", "케이스 목록", (ROLE_INSTRUCTOR,), True),
    ("pages/instructor_upload.py", "케이스 등록", (ROLE_INSTRUCTOR,), True),
    ("pages/instructor_answer.py", "정답 입력", (ROLE_INSTRUCTOR,), True),
    ("pages/instructor_feedback.py", "피드백 대기", (ROLE_INSTRUCTOR,), True),
    ("pages/instructor_done.py", "완료 업무", (ROLE_INSTRUCTOR,), True),
    ("pages/instructor_results.py", "결과 표", (ROLE_INSTRUCTOR,), True),
    ("pages/report.py", "판독 리포트", (ROLE_STUDENT, ROLE_INSTRUCTOR), False),
]

# 로그인 뒤 첫 화면
HOME_PAGES = {
    ROLE_STUDENT: "pages/student_worklist.py",
    ROLE_INSTRUCTOR: "pages/instructor_cases.py",
}


def setup_logging() -> None:
    """서버 콘솔 기록 형식을 "2026-12-09 14:05 WARNING ..." 모양으로 맞춘다."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M",
    )


@st.cache_resource
def app_version() -> Optional[str]:
    """앱이 켜질 때 한 번 커밋 7자리를 읽는다. 읽지 못하면 None."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=APP_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as e:
        logging.getLogger(__name__).warning("app.app_version 버전 읽기 실패: %s", type(e).__name__)
        return None
    return out.stdout.strip() or None


def show_footer(area) -> None:
    """교육용 고지와 배포 버전을 작은 글씨로 보여 준다."""
    area.caption(EDU_NOTICE)
    version = app_version()
    if version:
        area.caption(f"버전 {version}")


def opened_other_page() -> bool:
    """주소가 첫 화면이 아닌 다른 페이지를 가리키는지 확인한다."""
    try:
        path = urlparse(st.context.url or "").path
    except ValueError as e:
        logging.getLogger(__name__).warning("app.opened_other_page 주소 읽기 실패: %s", type(e).__name__)
        return False
    return path.strip("/") != ""


def login_page() -> None:
    """S-01 로그인 화면: 이메일·비밀번호로 로그인하고 역할별 첫 화면으로 보낸다."""
    st.title(SERVICE_NAME)

    notice_area = st.empty()  # 안내 자리. 폼을 제출했는지 안 뒤에 채운다.
    notice = take_login_notice()
    just_logged_out = st.session_state.pop(_LOGGED_OUT_KEY, False)
    if notice is None and not just_logged_out and opened_other_page():
        notice = MSG_NOT_LOGGED_IN

    with st.form("login"):
        email = st.text_input("이메일")
        password = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("로그인")

    # 제출한 실행에서는 로그인 결과 문구만 보여 준다 (빨간 상자가 두 개 뜨지 않게).
    if notice and not submitted:
        notice_area.error(notice)

    if submitted:
        try:
            user = auth.login(email, password, db.get_user)
        except auth.LoginFailed as e:
            st.error(e.message)
        else:
            auth.save_login(st.session_state, user)
            st.session_state[_GO_HOME_KEY] = True
            st.rerun()

    show_footer(st)


def home_page_fallback() -> None:
    """첫 화면 페이지 파일이 아직 없을 때 이름·역할만 보여 준다."""
    user = auth.current_user(st.session_state)
    st.title(SERVICE_NAME)
    st.write(f"{user['name']} · {ROLE_NAMES[user['role']]}")


def user_pages(role: str) -> tuple[list[tuple[st.Page, bool]], st.Page]:
    """역할에 맞고 파일이 있는 페이지를 (페이지, 메뉴에 보임) 목록과 첫 화면 페이지로 만든다."""
    home_path = HOME_PAGES[role]
    pages = []
    home_page = None
    for path, title, roles, in_menu in PAGES:
        if role not in roles or not (APP_DIR / path).exists():
            continue
        page = st.Page(path, title=title, default=(path == home_path))
        if path == home_path:
            home_page = page
        pages.append((page, in_menu))
    if home_page is None:
        home_page = st.Page(home_page_fallback, title=SERVICE_NAME, default=True)
        pages.insert(0, (home_page, False))
    return pages, home_page


def show_sidebar(user: dict, pages: list[tuple[st.Page, bool]]) -> None:
    """사이드바: 이름·역할 → 역할별 메뉴 → [로그아웃] → 교육용 고지 → 버전."""
    with st.sidebar:
        st.write(f"**{user['name']}** · {ROLE_NAMES[user['role']]}")
        for page, in_menu in pages:
            if in_menu:
                st.page_link(page)
        if st.button("로그아웃"):
            auth.logout(st.session_state)  # 세션 전체를 비운다
            st.session_state[_LOGGED_OUT_KEY] = True
            st.rerun()
        show_footer(st.sidebar)


def main() -> None:
    """로그인 여부에 따라 페이지를 등록하고 실행한다."""
    st.set_page_config(layout="wide")
    setup_logging()
    # 앱이 켜진 뒤 첫 접속에서만 실제로 내려받고 불러온다. 그 뒤로는 캐시라 문구가 보이지 않는다 (0.5초 뒤에 보임).
    with st.spinner(MODEL_PREPARING):
        ai_model.warm_up_model()

    user = auth.current_user(st.session_state)
    if user is None:
        # 페이지 주소로 들어와도 "Page not found" 창 없이 로그인 화면을 보여 주려고 모든 주소를 로그인 화면으로 받는다.
        login = st.Page(login_page, title="로그인", default=True)
        aliases = [st.Page(login_page, title="로그인", url_path=Path(path).stem) for path, _, _, _ in PAGES]
        st.navigation([login, *aliases], position="hidden").run()
        return

    pages, home_page = user_pages(user["role"])
    nav = st.navigation([page for page, _ in pages], position="hidden")
    if st.session_state.pop(_GO_HOME_KEY, False):
        st.switch_page(home_page)
    show_sidebar(user, pages)
    nav.run()


main()
