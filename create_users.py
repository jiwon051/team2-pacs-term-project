"""테스트 계정 4개(지도자 1, 실습생 3)를 만들고 Firestore users에 역할을 저장한다.
실행: python create_users.py   (여러 번 실행해도 중복 생성되지 않음)
"""
import os

from firebase_admin import auth

from firebase_client import db

PASSWORD = os.environ["TEST_PASSWORD"]

USERS = [
    ("teacher1@test.com", "지도자", "instructor"),
    ("student1@test.com", "실습생 1", "student"),
    ("student2@test.com", "실습생 2", "student"),
    ("student3@test.com", "실습생 3", "student"),
]

for email, name, role in USERS:
    try:
        u = auth.get_user_by_email(email)
        print(f"이미 있음: {email}")
    except auth.UserNotFoundError:
        u = auth.create_user(email=email, password=PASSWORD, display_name=name)
        print(f"생성: {email}")
    db.collection("users").document(u.uid).set({"name": name, "email": email, "role": role})

print("완료")
