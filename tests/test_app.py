"""app.py 화면 테스트: 로그인 화면(S-01)·사이드바·로그아웃 흐름 (실제 Firebase 연결 없음)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from pacs import auth
from pacs.config import ROLE_NAMES, ROLE_STUDENT
from pacs.status import MSG_NOT_LOGGED_IN
from ui.common import _LOGIN_NOTICE_KEY

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
GOOD_PASSWORD = "good-password"
STUDENT = {"uid": "stuA", "name": "실습생A", "email": "a@test.com", "role": ROLE_STUDENT}


def _fake_login(email, password, get_user):
    """비밀번호가 맞으면 실습생을 돌려주고, 아니면 LoginFailed를 던지는 가짜 로그인."""
    if password != GOOD_PASSWORD:
        raise auth.LoginFailed(auth.MSG_WRONG_PASSWORD)
    return dict(STUDENT)


@pytest.fixture
def app(monkeypatch):
    """가짜 로그인을 넣고 앱을 한 번 실행한 AppTest."""
    monkeypatch.setattr(auth, "login", _fake_login)
    return AppTest.from_file(APP_FILE, default_timeout=30).run()


def _submit(at, password):
    """로그인 폼에 이메일·비밀번호를 넣고 [로그인]을 누른다."""
    at.text_input[0].input(STUDENT["email"])
    at.text_input[1].input(password)
    at.button[0].click()
    return at.run()


def test_login_page_shows_form(app):
    assert not app.exception
    assert [t.value for t in app.title] == ["교육용 흉부 X-ray 판독 연습 PACS"]
    assert [t.label for t in app.text_input] == ["이메일", "비밀번호"]
    assert [b.label for b in app.button] == ["로그인"]
    assert "공개 데이터 기반 모의 케이스 · 교육용 · 실제 진단 아님" in [c.value for c in app.caption]
    assert len(app.error) == 0


def test_wrong_password_shows_message(app):
    _submit(app, "wrong")
    assert [e.value for e in app.error] == [auth.MSG_WRONG_PASSWORD]
    assert auth.current_user(app.session_state) is None


def test_notice_hidden_on_submit(app):
    app.session_state[_LOGIN_NOTICE_KEY] = True
    app.run()
    assert [e.value for e in app.error] == [MSG_NOT_LOGGED_IN]

    app.session_state[_LOGIN_NOTICE_KEY] = True
    _submit(app, "wrong")
    assert [e.value for e in app.error] == [auth.MSG_WRONG_PASSWORD]


def test_login_shows_sidebar(app):
    _submit(app, GOOD_PASSWORD)
    assert not app.exception
    role_name = ROLE_NAMES[ROLE_STUDENT]
    assert f"**{STUDENT['name']}** · {role_name}" in [m.value for m in app.sidebar.markdown]
    assert [b.label for b in app.sidebar.button] == ["로그아웃"]
    # 첫 화면 파일(S-02)이 아직 없어서 대체 화면이 나온다. S-02를 만들면 이 줄을 바꾼다.
    assert f"{STUDENT['name']} · {role_name}" in [m.value for m in app.main.markdown]


def test_logout_returns_to_login(app):
    _submit(app, GOOD_PASSWORD)
    app.sidebar.button[0].click()
    app.run()
    assert not app.exception
    assert auth.current_user(app.session_state) is None
    assert [t.label for t in app.text_input] == ["이메일", "비밀번호"]
    assert len(app.error) == 0


def test_failed_login_after_logout_shows_one_message(app):
    _submit(app, GOOD_PASSWORD)
    app.sidebar.button[0].click()
    app.run()
    _submit(app, "wrong")
    assert [e.value for e in app.error] == [auth.MSG_WRONG_PASSWORD]
