"""S-03 판독 화면 테스트 (06 8장)."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from pacs import auth, db, storage
from pacs.config import FEEDBACK_DONE, GRADED, IN_REVIEW, ROLE_STUDENT, STUDENT_TABS
from pacs.status import InvalidState, PermissionDenied

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
STUDENT = {"uid": "sA", "name": "실습생A", "email": "a@test.com", "role": ROLE_STUDENT}
AID = "CXR-007_sA"
IMAGE = np.full((64, 64), 100, dtype=np.uint8)
DRAFT = {"label": "pneumonia", "zones": ["RM"], "memo": "오른쪽 중간", "processing": [],
         "roi": {"x": 10, "y": 10, "w": 20, "h": 20}, "roi_source": {}}


def opened(status=IN_REVIEW, draft=None):
    """가짜 open_assignment 결과."""
    return {"assignment_id": AID, "status": status, "draft": draft or {},
            "case": {"id": "CXR-007", "view_path": "views/CXR-007.png", "view_position": "PA",
                     "width": 64, "height": 64}}


def open_review(monkeypatch, open_assignment, calls=None):
    """실습생으로 로그인해 판독 화면을 연다. calls 에 저장·제출 호출을 모은다."""
    calls = calls if calls is not None else []
    monkeypatch.setattr(auth, "login", lambda email, password, get_user: dict(STUDENT))
    monkeypatch.setattr(db, "list_my_worklist", lambda user: {tab: [] for tab in STUDENT_TABS})
    monkeypatch.setattr(db, "open_assignment", open_assignment)
    monkeypatch.setattr(db, "save_draft", lambda user, aid, draft: calls.append(("save", aid, draft)))
    monkeypatch.setattr(db, "submit_attempt", lambda user, aid, image: calls.append(("submit", aid, image.shape)))
    monkeypatch.setattr(storage, "load_gray_image", lambda path, base_dir=None: IMAGE)
    app = AppTest.from_file(APP_FILE, default_timeout=30).run()
    app.text_input[0].input("a@test.com")
    app.text_input[1].input("pw")
    app.button[0].click()
    app.run()
    app.query_params["assignment"] = AID
    app.switch_page("pages/student_review.py")
    return app.run()


def button(app, label):
    """글자로 버튼을 찾는다."""
    return next(b for b in app.button if b.label == label)


def test_open_fills_inputs_from_draft(monkeypatch):
    """판독 중 과제를 열면 제목과 임시 저장한 판단·구역·메모·ROI 정보가 보인다."""
    app = open_review(monkeypatch, lambda user, aid: opened(draft=DRAFT))
    assert not app.exception and not app.warning
    assert app.title[0].value == "판독 · CXR-007"
    assert app.radio[0].value == "pneumonia"
    checked = {c.label: c.value for c in app.checkbox}
    assert checked["우중 RM"] is True and checked["좌중 LM"] is False
    assert [c.label for c in app.checkbox][:2] == ["우상 RU", "좌상 LU"]  # 왼쪽 열 = 환자 우측
    assert app.text_area[0].value == "오른쪽 중간"
    assert app.caption[-1].value == "ROI x 10, y 10, w 20, h 20 · 평균 100.0 · 표준편차 0.0 · 기준 원본"


def test_new_assignment_starts_empty(monkeypatch):
    """처음 여는 과제는 판단이 비어 있고 ROI 정보가 없다."""
    app = open_review(monkeypatch, lambda user, aid: opened())
    assert app.radio[0].value is None
    assert not any(c.value.startswith("ROI x") for c in app.caption)


@pytest.mark.parametrize("status", [GRADED, FEEDBACK_DONE])
def test_submitted_shows_notice_and_report_button(monkeypatch, status):
    """제출된 과제는 판독 화면 대신 "이미 제출된 과제입니다." + [판독 리포트 보기] (06 8.2)."""
    app = open_review(monkeypatch, lambda user, aid: opened(status=status))
    assert app.info[0].value == "이미 제출된 과제입니다."
    assert [b.label for b in app.button if b.label == "판독 리포트 보기"]
    assert not app.radio


@pytest.mark.parametrize("error, message", [
    (PermissionDenied(), "이 작업을 할 권한이 없습니다."),
    (InvalidState("항목을 찾을 수 없습니다."), "항목을 찾을 수 없습니다."),
])
def test_rejected_open_shows_message(monkeypatch, error, message):
    """데이터 함수가 거절하면 그 문구를 보여 준다 (06 8.2)."""
    def rejected(user, aid):
        """거절."""
        raise error

    app = open_review(monkeypatch, rejected)
    assert app.error[0].value == message


def test_save_draft_sends_inputs(monkeypatch):
    """[임시 저장]은 입력과 ROI를 draft 로 보내고 "임시 저장했습니다."를 보여 준다."""
    calls = []
    app = open_review(monkeypatch, lambda user, aid: opened(draft=DRAFT), calls)
    app.radio[0].set_value("normal")
    app.text_area[0].input("고침")
    button(app, "임시 저장").click()
    app.run()
    assert calls == [("save", AID, {**DRAFT, "label": "normal", "memo": "고침"})]
    assert app.success[0].value == "임시 저장했습니다."


def test_submit_without_label_is_rejected(monkeypatch):
    """판단 없이 [제출]하면 문구만 보이고 확인 창·제출이 없다."""
    calls = []
    app = open_review(monkeypatch, lambda user, aid: opened(), calls)
    button(app, "제출").click()
    app.run()
    assert app.error[0].value == "판단(정상 / 폐렴 의심)을 골라 주세요."
    assert calls == []


def test_submit_confirm_saves_then_submits(monkeypatch):
    """확인 창에서 [제출]하면 임시 저장 후 제출한다 (submit_attempt 는 저장된 draft 를 읽음)."""
    calls = []
    app = open_review(monkeypatch, lambda user, aid: opened(draft=DRAFT), calls)
    button(app, "제출").click()
    app.run()
    assert any(m.value == "제출하면 수정할 수 없습니다. 제출할까요?" for m in app.markdown)
    app.button[-1].click()  # 확인 창의 [제출]
    app.run()
    assert [c[0] for c in calls] == ["save", "submit"]
    assert calls[1] == ("submit", AID, (64, 64))
