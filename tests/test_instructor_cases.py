"""S-06 케이스 목록 화면 테스트. 데이터 함수는 가짜로 바꿔 Firestore에 접속하지 않는다."""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pacs import auth, db
from pacs.config import (
    ANSWER_FILTER_NONE,
    ASSIGNED,
    CASE_PENDING_ANSWER,
    CASE_READY,
    GRADED,
    ROLE_INSTRUCTOR,
)
from pacs.status import MSG_ALREADY_ASSIGNED, InvalidState

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
TEACHER = {"uid": "t1", "name": "지도자", "email": "t@test.com", "role": ROLE_INSTRUCTOR}
STUDENTS = [{"uid": "sA", "name": "실습생A", "email": ""}, {"uid": "sB", "name": "실습생B", "email": ""}]
AT = datetime(2026, 12, 1, 3, tzinfo=timezone.utc)


def case(case_id, status=CASE_READY, label="pneumonia", count=0):
    """케이스 목록 한 줄."""
    return {"id": case_id, "registered_at": AT, "view_position": "PA", "status": status,
            "label": label, "zones": ["RM"] if label == "pneumonia" else [],
            "assigned_count": count, "student_uids": []}


CASES = [case("CXR-031", status=CASE_PENDING_ANSWER, label=None), case("CXR-007", count=1)]


class FakeData:
    """화면이 부르는 데이터 함수를 흉내 내고, 어떻게 불렸는지 기록한다."""

    def __init__(self, cases=None, assignments=None):
        self.cases = CASES if cases is None else cases
        self.assignments = assignments or []
        self.list_calls, self.assign_calls, self.cancel_calls = [], [], []

    def list_cases(self, user, **filters):
        self.list_calls.append(filters)
        return list(self.cases)

    def assign_case(self, user, case_id, uids):
        self.assign_calls.append((case_id, uids))
        if case_id == "CXR-031":
            raise InvalidState("현재 상태(정답 대기)에서는 할 수 없는 작업입니다.")
        if "sA" in uids and len(uids) == 1:
            raise InvalidState(MSG_ALREADY_ASSIGNED.format(name="실습생A"))
        return {"case_id": case_id, "assigned": ["실습생B"], "skipped": ["실습생A"] if "sA" in uids else []}

    def cancel_assignment(self, user, assignment_id):
        self.cancel_calls.append(assignment_id)


@pytest.fixture
def data(monkeypatch):
    """가짜 데이터 함수를 끼운다."""
    fake = FakeData()
    monkeypatch.setattr(auth, "login", lambda email, password, get_user: dict(TEACHER))
    monkeypatch.setattr(db, "list_students", lambda user: STUDENTS)
    monkeypatch.setattr(db, "list_cases", fake.list_cases)
    monkeypatch.setattr(db, "list_case_assignments", lambda user, case_id: fake.assignments)
    monkeypatch.setattr(db, "assign_case", fake.assign_case)
    monkeypatch.setattr(db, "cancel_assignment", fake.cancel_assignment)
    return fake


def open_page():
    """지도자로 로그인해서 S-06을 연다."""
    app = AppTest.from_file(APP_FILE, default_timeout=30).run()
    app.text_input[0].input("t@test.com")
    app.text_input[1].input("pw")
    app.button[0].click()
    return app.run()


def select_cases(app, *rows):
    """케이스 목록 표에서 줄을 고른다."""
    app.session_state["cases_table"] = {"selection": {"rows": list(rows), "columns": [], "cells": []}}
    return app.run()


def test_list_and_pending_notice(data):
    app = open_page()
    assert not app.exception
    assert [t.value for t in app.title] == ["케이스 목록"]
    assert "정답 대기 케이스 1건" in [i.value for i in app.info]
    table = app.dataframe[0].value
    assert list(table["케이스 ID"]) == ["CXR-031", "CXR-007"]
    assert list(table["정답 판단"]) == ["—", "폐렴 의심"]
    assert list(table["상태"]) == ["정답 대기", "접수"]


def test_empty_result(data):
    data.cases = []
    app = open_page()
    assert "조건에 맞는 케이스가 없습니다." in [i.value for i in app.info]


def test_filter_answer_none(data):
    app = open_page()
    app.selectbox(key="f_label").select(ANSWER_FILTER_NONE).run()
    assert list(app.dataframe[0].value["케이스 ID"]) == ["CXR-031"]


def test_only_pending_button(data):
    app = open_page()
    app.button(key="only_pending").click().run()
    assert app.selectbox(key="f_status").value == CASE_PENDING_ANSWER
    assert list(app.dataframe[0].value["케이스 ID"]) == ["CXR-031"]


def test_list_cases_read_once(data):
    """검색해도 목록은 한 번만 읽는다."""
    app = open_page()
    data.list_calls.clear()
    app.text_input(key="f_keyword").input("007").run()
    assert data.list_calls == [{}]
    assert list(app.dataframe[0].value["케이스 ID"]) == ["CXR-007"]


def test_assign_skips_pending_case(data):
    """정답 대기 케이스는 배정에서 빠지고 안내가 나온다."""
    app = select_cases(open_page(), 0, 1)
    assert "정답 대기 케이스는 배정할 수 없습니다: CXR-031" in [c.value for c in app.caption]
    app.multiselect(key="assign_students").select("sA").select("sB").run()
    app.button(key="assign").click().run()
    assert data.assign_calls == [("CXR-007", ["sA", "sB"])]
    assert not app.error
    assert [s.value for s in app.success] == [
        "CXR-007: 1명에게 배정했습니다. 이미 이 케이스를 배정받은 학생: 실습생A"]
    assert not app.button(key="assign").disabled


def test_only_pending_picked_has_no_assign(data):
    app = select_cases(open_page(), 0)
    assert not app.multiselect
    assert "정답 대기 케이스는 배정할 수 없습니다: CXR-031" in [c.value for c in app.caption]


def test_assign_button_disabled_while_running(data, monkeypatch):
    """배정을 처리하는 동안 [배정]은 꺼진 채로 그려진다. 처리 중 멈추게 해서 확인한다."""
    def stop(user, case_id, uids):
        raise RuntimeError("stop")

    app = select_cases(open_page(), 1)
    monkeypatch.setattr(db, "assign_case", stop)
    app.multiselect(key="assign_students").select("sB").run()
    app.button(key="assign").click().run()
    assert app.button(key="assign").disabled
    app.run()
    assert not app.button(key="assign").disabled


def test_assign_all_already_assigned(data):
    app = select_cases(open_page(), 1)
    app.multiselect(key="assign_students").select("sA").run()
    app.button(key="assign").click().run()
    assert [e.value for e in app.error] == ["CXR-007: 이미 이 케이스를 배정받은 학생입니다: 실습생A"]


def test_detail_and_cancel(data):
    """한 줄을 고르면 배정 현황이 보이고, [배정 취소]는 확인 창을 거쳐 취소한다."""
    data.assignments = [
        {"id": "CXR-007_sA", "student_name": "실습생A", "status": ASSIGNED, "created_at": AT,
         "submitted_at": None, "is_mock": False},
        {"id": "CXR-007_sB", "student_name": "실습생B", "status": GRADED, "created_at": AT,
         "submitted_at": AT, "is_mock": True},
    ]
    app = select_cases(open_page(), 1)
    assert [s.value for s in app.subheader] == ["CXR-007"]
    status_table = app.dataframe[1].value
    assert status_table["배정 취소"][0] == "배정 취소"
    assert pd.isna(status_table["배정 취소"][1])  # 채점 완료 줄에는 버튼이 없다
    assert list(status_table["모의 데이터"]) == ["", "모의 데이터"]

    app.session_state["cancel_click"] = {"row": 0, "label": "배정 취소"}
    app.run()
    assert ("실습생A의 CXR-007 배정을 취소합니다. 취소한 배정은 실습생에게 보이지 않으며, "
            "나중에 다시 배정할 수 있습니다. 취소할까요?") in [m.value for m in app.markdown]
    app.button(key="cancel_confirm").click().run()
    assert data.cancel_calls == ["CXR-007_sA"]
    assert "배정을 취소했습니다." in [s.value for s in app.success]


def test_load_failure_shows_message_only(data, monkeypatch):
    def broken(user, **filters):
        raise RuntimeError("firestore down")

    monkeypatch.setattr(db, "list_cases", broken)
    app = open_page()
    assert [e.value for e in app.error] == ["데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요."]
    assert not app.dataframe
