"""pacs/auth.py 테스트: 역할 확인·잘못된 계정 거절·연결 실패 (실제 네트워크 없이 가짜 응답 사용)."""

import pytest
import requests
from firebase_admin import auth as fb_auth

import pacs.auth as auth
from pacs.auth import (
    MSG_BAD_ACCOUNT,
    MSG_CONNECTION,
    MSG_WRONG_PASSWORD,
    LoginFailed,
)
from pacs.config import ROLE_INSTRUCTOR, ROLE_STUDENT

USERS = {
    "stuA": {"name": "실습생A", "email": "a@test.com", "role": ROLE_STUDENT},
    "t1": {"name": "지도자", "email": "t@test.com", "role": ROLE_INSTRUCTOR},
    "bad": {"name": "이상한계정", "email": "x@test.com", "role": "admin"},
    "norole": {"name": "역할없음", "email": "n@test.com"},
}


class FakeResponse:
    """requests.post 가 돌려주는 응답을 흉내 낸다."""

    def __init__(self, status_code, body=None, bad_json=False):
        """상태 코드와 JSON 본문을 정한다."""
        self.status_code = status_code
        self._body = body or {}
        self._bad_json = bad_json

    def json(self):
        """JSON 본문을 돌려주고, bad_json이면 파싱 실패를 낸다."""
        if self._bad_json:
            raise ValueError("JSON 아님")
        return self._body


@pytest.fixture
def firebase(monkeypatch):
    """로그인 요청이 성공하고 토큰이 'token-<uid>' 형태가 되도록 가짜 Firebase를 설정한다."""
    state = {"uid": "stuA"}

    def fake_post(url, params=None, json=None, timeout=None):
        return FakeResponse(200, {"idToken": f"token-{state['uid']}"})

    def fake_verify(id_token, app=None):
        return {"uid": id_token.removeprefix("token-")}

    monkeypatch.setattr(auth.requests, "post", fake_post)
    monkeypatch.setattr(auth.fb_auth, "verify_id_token", fake_verify)
    monkeypatch.setattr(auth, "_firebase_app", lambda: None)
    return state


def get_user(uid):
    """가짜 users 조회: 문서가 없으면 None."""
    return USERS.get(uid)


# 정상 로그인
@pytest.mark.parametrize("uid, role", [("stuA", ROLE_STUDENT), ("t1", ROLE_INSTRUCTOR)])
def test_login_ok(firebase, uid, role):
    firebase["uid"] = uid
    user = auth.login("e@test.com", "pw", get_user)
    assert user["uid"] == uid
    assert user["role"] == role
    assert user["name"] == USERS[uid]["name"]


# 이메일·비밀번호 틀림
def test_wrong_password(monkeypatch):
    body = {"error": {"message": "INVALID_LOGIN_CREDENTIALS"}}
    monkeypatch.setattr(auth.requests, "post", lambda *a, **k: FakeResponse(400, body))
    with pytest.raises(LoginFailed) as e:
        auth.login("e@test.com", "wrong", get_user)
    assert e.value.message == MSG_WRONG_PASSWORD


def test_wrong_password_bad_json(monkeypatch):
    monkeypatch.setattr(auth.requests, "post", lambda *a, **k: FakeResponse(400, bad_json=True))
    with pytest.raises(LoginFailed) as e:
        auth.sign_in("e@test.com", "wrong")
    assert e.value.message == MSG_WRONG_PASSWORD


# 사용할 수 없는 계정 
def test_no_user_doc(firebase):
    firebase["uid"] = "ghost"
    with pytest.raises(LoginFailed) as e:
        auth.login("e@test.com", "pw", get_user)
    assert e.value.message == MSG_BAD_ACCOUNT


@pytest.mark.parametrize("uid", ["bad", "norole"])
def test_wrong_role(firebase, uid):
    firebase["uid"] = uid
    with pytest.raises(LoginFailed) as e:
        auth.login("e@test.com", "pw", get_user)
    assert e.value.message == MSG_BAD_ACCOUNT


# 연결 실패
@pytest.mark.parametrize("error", [requests.ConnectionError(), requests.Timeout()])
def test_sign_in_connection_error(monkeypatch, error):
    def fake_post(*a, **k):
        raise error

    monkeypatch.setattr(auth.requests, "post", fake_post)
    with pytest.raises(LoginFailed) as e:
        auth.sign_in("e@test.com", "pw")
    assert e.value.message == MSG_CONNECTION


def test_sign_in_server_error(monkeypatch):
    monkeypatch.setattr(auth.requests, "post", lambda *a, **k: FakeResponse(503))
    with pytest.raises(LoginFailed) as e:
        auth.sign_in("e@test.com", "pw")
    assert e.value.message == MSG_CONNECTION


def test_get_user_connection_error(firebase):
    def broken_get_user(uid):
        raise OSError("Firestore 연결 실패")

    with pytest.raises(LoginFailed) as e:
        auth.login("e@test.com", "pw", broken_get_user)
    assert e.value.message == MSG_CONNECTION


# 토큰 검증 실패
def test_verify_token_invalid(monkeypatch):
    def fake_verify(id_token, app=None):
        raise fb_auth.InvalidIdTokenError("잘못된 토큰")

    monkeypatch.setattr(auth.fb_auth, "verify_id_token", fake_verify)
    monkeypatch.setattr(auth, "_firebase_app", lambda: None)
    with pytest.raises(LoginFailed) as e:
        auth.verify_token("bad-token")
    assert e.value.message == MSG_CONNECTION


def test_verify_token_key_file_error(monkeypatch):
    def broken_app():
        raise FileNotFoundError("키 파일 없음")

    monkeypatch.setattr(auth, "_firebase_app", broken_app)
    with pytest.raises(LoginFailed) as e:
        auth.verify_token("token-stuA")
    assert e.value.message == MSG_CONNECTION


# 세션 저장·로그아웃
def test_save_and_current_user():
    state = {}
    user = {"uid": "stuA", "role": ROLE_STUDENT}
    auth.save_login(state, user)
    assert auth.current_user(state) == user


def test_logout():
    state = {}
    auth.save_login(state, {"uid": "stuA", "role": ROLE_STUDENT})
    auth.logout(state)
    assert auth.current_user(state) is None


def test_logout_clears_other_session_values():
    state = {"draft_memo": "이전 사용자 메모", "zoom": (0, 0, 100, 100)}
    auth.save_login(state, {"uid": "stuA", "role": ROLE_STUDENT})
    auth.logout(state)
    assert state == {}


def test_not_logged_in():
    assert auth.current_user({}) is None
