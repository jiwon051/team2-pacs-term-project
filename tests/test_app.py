"""app.py 화면 테스트: 로그인 화면(S-01)·사이드바·로그아웃 흐름 (실제 Firebase 연결 없음)."""

from pathlib import Path

import pytest
from streamlit.runtime.pages_manager import PagesManager
from streamlit.testing.v1 import AppTest

from pacs import ai_model, auth, db
from pacs.config import ROLE_NAMES, ROLE_STUDENT, STUDENT_TABS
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


def _no_model():
    """실제 모델을 내려받지 않게, 모델 준비가 실패한 것처럼 만든다."""
    raise ai_model.ModelError(ai_model.ERR_NO_MODEL)


@pytest.fixture
def model_cache():
    """앱 시작 준비 캐시를 앞뒤로 비운다."""
    ai_model.warm_up_model.clear()
    yield
    ai_model.warm_up_model.clear()


def _no_pages_directory(monkeypatch) -> None:
    """AppTest도 브라우저처럼 예전 pages 폴더 방식을 끄고 st.navigation 방식으로만 돌게 한다."""
    # 브라우저에서는 st.navigation 이 처음 실행될 때 uses_pages_directory 를 False로 바꾸고 계속 유지한다.
    # AppTest는 실행마다 이 값을 None으로 되돌려 pages/ 폴더가 있으면 예전 방식으로 돌고, 그러면
    # 로그인 뒤 페이지 파일에서 사이드바 [로그아웃] 클릭이 무시된다. 그래서 매번 False로 고정한다.
    original_init = PagesManager.__init__

    def init(self, *args, **kwargs):
        """원래 준비를 한 뒤 예전 pages 폴더 방식을 끈다."""
        original_init(self, *args, **kwargs)
        PagesManager.uses_pages_directory = False

    monkeypatch.setattr(PagesManager, "__init__", init)


@pytest.fixture
def app(monkeypatch, model_cache):
    """가짜 로그인을 넣고, 모델 준비는 실패하게 해 둔 채 앱을 한 번 실행한 AppTest."""
    _no_pages_directory(monkeypatch)
    monkeypatch.setattr(auth, "login", _fake_login)
    monkeypatch.setattr(ai_model, "load_model", _no_model)
    # 로그인 뒤 첫 화면(S-02)이 Firestore를 읽지 않게 빈 내 과제를 넣는다
    monkeypatch.setattr(db, "list_my_worklist", lambda user: {tab: [] for tab in STUDENT_TABS})
    return AppTest.from_file(APP_FILE, default_timeout=30).run()


def test_app_prepares_model_once_on_start(monkeypatch, model_cache):
    """앱이 켜진 뒤 첫 실행에서 모델을 한 번 준비하고, 다시 실행해도 또 불러오지 않는다."""
    calls = []
    monkeypatch.setattr(ai_model, "load_model", lambda: calls.append(1) or object())
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.run()
    assert not at.exception
    assert len(calls) == 1


def _submit(at, password):
    """로그인 폼에 이메일·비밀번호를 넣고 [로그인]을 누른다."""
    at.text_input[0].input(STUDENT["email"])
    at.text_input[1].input(password)
    at.button[0].click()
    return at.run()


def test_login_page_shows_form(app):
    # 모델 준비가 실패해도 로그인 화면은 그대로 열린다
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
    # 실습생의 첫 화면은 S-02 내 과제
    assert [t.value for t in app.title] == ["내 과제"]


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
