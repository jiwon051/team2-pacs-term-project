"""Firebase 연결 공통 모듈 (로그인 + Firestore).

다른 파일에서는 이렇게 가져다 씁니다:
    from firebase_client import db, sign_in, LoginError
"""
import os

import firebase_admin
import requests
from dotenv import load_dotenv
from firebase_admin import auth, credentials, firestore

load_dotenv()

API_KEY = os.environ["FIREBASE_API_KEY"]
CRED_PATH = os.environ["FIREBASE_CREDENTIALS"]

# Streamlit은 화면을 다시 그릴 때마다 코드를 다시 실행하므로, 이미 연결돼 있으면 건너뜀
try:
    firebase_admin.get_app()
except ValueError:
    firebase_admin.initialize_app(credentials.Certificate(CRED_PATH))

db = firestore.client()

SIGN_IN_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"


class LoginError(Exception):
    """로그인 실패. str(e)에 실패 코드가 들어 있음."""


def sign_in(email: str, password: str) -> dict:
    """이메일/비밀번호로 로그인하고, 서버에서 토큰을 검증한 뒤 역할까지 읽어 돌려준다."""
    resp = requests.post(
        SIGN_IN_URL,
        params={"key": API_KEY},
        json={"email": email, "password": password, "returnSecureToken": True},
        timeout=10,
    )
    data = resp.json()
    if resp.status_code != 200:
        # 예: "INVALID_LOGIN_CREDENTIALS", "TOO_MANY_ATTEMPTS_TRY_LATER : ..."
        code = data.get("error", {}).get("message", "UNKNOWN").split(" ")[0]
        raise LoginError(code)

    # 받은 토큰이 진짜 우리 프로젝트에서 발급된 것인지 서버(firebase-admin)에서 검증
    decoded = auth.verify_id_token(data["idToken"])
    uid = decoded["uid"]

    doc = db.collection("users").document(uid).get()
    if not doc.exists:
        raise LoginError("NO_ROLE")
    info = doc.to_dict()
    if info.get("role") not in ("student", "instructor"):
        raise LoginError("NO_ROLE")

    return {"uid": uid, "email": email, "name": info.get("name", ""), "role": info["role"]}
