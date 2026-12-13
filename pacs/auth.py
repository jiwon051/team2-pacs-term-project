"""로그인·토큰 검증·역할 확인 

토큰은 로그인할 때 한 번만 검증하고, 그 뒤에는 세션에 저장한 uid·역할을 쓴다.
비밀번호와 토큰은 내부 기록에도 남기지 않는다.
"""

from __future__ import annotations

import logging
from typing import Callable, MutableMapping, Optional

import firebase_admin
import requests
from firebase_admin import auth as fb_auth
from firebase_admin import credentials
from firebase_admin.exceptions import FirebaseError
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError

from pacs.config import (
    AUTH_CLOCK_SKEW_SEC,
    AUTH_TIMEOUT_SEC,
    FIREBASE_CREDENTIALS,
    FIREBASE_SIGN_IN_URL,
    FIREBASE_WEB_API_KEY,
    ROLES,
)

logger = logging.getLogger(__name__)

# 화면 문구 
MSG_WRONG_PASSWORD = "이메일 또는 비밀번호가 올바르지 않습니다."
MSG_BAD_ACCOUNT = "사용할 수 없는 계정입니다. 팀에 문의해 주세요."
MSG_CONNECTION = "로그인 서버에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요."

# 토큰 검증·users 조회에서 연결 실패로 보는 예외
# (firebase-admin 예외, 키 파일 오류, Firestore·Google 인증 연결 오류)
_SERVER_ERRORS = (FirebaseError, GoogleAPIError, GoogleAuthError, ValueError, OSError)

# st.session_state 안에서 로그인 사용자를 담는 키
_SESSION_KEY = "user"


class LoginFailed(Exception):
    """로그인 실패(이메일·비밀번호 틀림, 사용할 수 없는 계정, 연결 실패)를 알린다."""

    def __init__(self, message: str):
        """화면에 보여 줄 문구를 message에 담는다."""
        self.message = message
        super().__init__(message)


def _firebase_app() -> firebase_admin.App:
    """firebase-admin 기본 앱을 돌려주고, 없으면 서비스 계정 키로 만든다."""
    try:
        return firebase_admin.get_app()
    except ValueError:
        return firebase_admin.initialize_app(credentials.Certificate(FIREBASE_CREDENTIALS))


def sign_in(email: str, password: str) -> str:
    """이메일·비밀번호로 Firebase Auth에 로그인하고 idToken을 돌려준다."""
    try:
        resp = requests.post(
            FIREBASE_SIGN_IN_URL,
            params={"key": FIREBASE_WEB_API_KEY},
            json={"email": email, "password": password, "returnSecureToken": True},
            timeout=AUTH_TIMEOUT_SEC,
        )
    except requests.RequestException as e:
        logger.error("auth.sign_in 로그인 서버 연결 실패: %s", type(e).__name__)
        raise LoginFailed(MSG_CONNECTION) from e

    if resp.status_code == 400:
        logger.warning("auth.sign_in 로그인 거절: %s", _error_reason(resp))
        raise LoginFailed(MSG_WRONG_PASSWORD)
    if resp.status_code != 200:
        logger.error("auth.sign_in 로그인 서버 응답 오류: HTTP %s", resp.status_code)
        raise LoginFailed(MSG_CONNECTION)
    return resp.json()["idToken"]


def _error_reason(resp: requests.Response) -> str:
    """Firebase 오류 응답에서 이유 코드를 꺼내고, 읽을 수 없으면 빈 문자열을 돌려준다."""
    try:
        return resp.json().get("error", {}).get("message", "")
    except (ValueError, AttributeError):
        return ""


def verify_token(id_token: str) -> str:
    """idToken을 firebase-admin으로 검증하고 uid를 돌려준다."""
    try:
        # PC 시계가 조금 느려도 토큰 발급 시각(iat)이 미래로 보여 거절되지 않게 시계 차이를 허용한다
        decoded = fb_auth.verify_id_token(id_token, app=_firebase_app(), clock_skew_seconds=AUTH_CLOCK_SKEW_SEC)
    except _SERVER_ERRORS as e:
        logger.error("auth.verify_token 토큰 검증 실패: %s", type(e).__name__)
        raise LoginFailed(MSG_CONNECTION) from e
    return decoded["uid"]


def _load_user(uid: str, get_user: Callable[[str], Optional[dict]]) -> Optional[dict]:
    """users/{uid} 문서를 읽어 돌려주고, 연결 오류는 LoginFailed로 바꾼다."""
    try:
        return get_user(uid)
    except _SERVER_ERRORS as e:
        logger.error("auth.login uid=%s users 조회 실패: %s", uid, type(e).__name__)
        raise LoginFailed(MSG_CONNECTION) from e


def login(email: str, password: str, get_user: Callable[[str], Optional[dict]]) -> dict:
    """로그인 → 토큰 검증 → users/{uid}에서 역할 확인 후 사용자 정보를 돌려준다."""
    email = email.strip()  # 붙여 넣기·자동완성으로 붙은 앞뒤 공백 때문에 INVALID_EMAIL로 거절되지 않게. 비밀번호는 그대로
    uid = verify_token(sign_in(email, password))
    doc = _load_user(uid, get_user)
    if doc is None:
        logger.warning("auth.login uid=%s 로그인 거절: users 문서 없음", uid)
        raise LoginFailed(MSG_BAD_ACCOUNT)
    role = doc.get("role")
    if role not in ROLES:
        logger.warning("auth.login uid=%s 로그인 거절: 잘못된 역할 %r", uid, role)
        raise LoginFailed(MSG_BAD_ACCOUNT)

    logger.info("auth.login uid=%s role=%s 로그인", uid, role)
    return {
        "uid": uid,
        "name": doc.get("name", ""),
        "email": doc.get("email", email),
        "role": role,
    }


def create_account(email: str, password: str, name: str) -> str:
    """시연 계정을 Firebase Auth에 만들고 uid를 돌려준다. 같은 이메일 계정이 있으면 비밀번호·이름을 맞추고 그 uid를 쓴다 (R-26)."""
    app = _firebase_app()
    try:
        uid = fb_auth.get_user_by_email(email, app=app).uid
    except fb_auth.UserNotFoundError:
        uid = None
    if uid is not None:
        fb_auth.update_user(uid, password=password, display_name=name, disabled=False, app=app)
        logger.info("auth.create_account uid=%s 기존 계정 사용", uid)
        return uid
    uid = fb_auth.create_user(email=email, password=password, display_name=name, app=app).uid
    logger.info("auth.create_account uid=%s 계정 생성", uid)
    return uid


def save_login(state: MutableMapping, user: dict) -> None:
    """로그인한 사용자 정보를 세션에 저장한다."""
    state[_SESSION_KEY] = user


def current_user(state: MutableMapping) -> Optional[dict]:
    """세션에 저장된 로그인 사용자를 돌려주고, 로그인하지 않았으면 None을 돌려준다."""
    return state.get(_SESSION_KEY)


def logout(state: MutableMapping) -> None:
    """세션 값을 모두 지운다 (로그인 정보와 이전 사용자의 입력값까지)."""
    state.clear()
