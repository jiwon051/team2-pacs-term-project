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


def open_review(monkeypatch, open_assignment, calls=None, logs=()):
    """실습생으로 로그인해 판독 화면을 연다. calls 에 저장·제출 호출을 모은다. logs 는 처리 이력."""
    calls = calls if calls is not None else []
    monkeypatch.setattr(auth, "login", lambda email, password, get_user: dict(STUDENT))
    monkeypatch.setattr(db, "list_my_worklist", lambda user: {tab: [] for tab in STUDENT_TABS})
    monkeypatch.setattr(db, "open_assignment", open_assignment)
    monkeypatch.setattr(db, "save_draft", lambda user, aid, draft: calls.append(("save", aid, draft)))
    monkeypatch.setattr(db, "submit_attempt", lambda user, aid, image: calls.append(("submit", aid, image.shape)))
    monkeypatch.setattr(db, "list_processing_logs", lambda user, aid: list(logs))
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
    """처음 여는 과제는 판단이 비어 있고 ROI 정보가 없으며, 영상 처리 칸은 "없음"으로 보인다."""
    app = open_review(monkeypatch, lambda user, aid: opened())
    assert app.radio[0].value is None
    assert app.selectbox[0].value is None and app.selectbox[0].placeholder == "없음"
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
    assert [p.proto.label for p in app.get("page_link")] == ["목록으로"]  # 06 4.7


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


def test_reopen_after_leaving_loads_saved_draft(monkeypatch):
    """임시 저장 뒤 다른 화면에 갔다가 다시 열면 저장한 판단·구역·메모가 다시 채워진다 (R-19)."""
    calls = []
    app = open_review(monkeypatch, lambda user, aid: opened(draft=calls[-1][2] if calls else None), calls)
    app.radio[0].set_value("pneumonia")
    next(c for c in app.checkbox if c.label.endswith("RM")).check()
    app.text_area[0].input("저장한 메모")
    button(app, "임시 저장").click()
    app.run()
    app.switch_page("pages/student_worklist.py")
    app.run()
    app.switch_page("pages/student_review.py")
    app.run()
    assert app.radio[0].value == "pneumonia"
    assert next(c for c in app.checkbox if c.label.endswith("RM")).value is True
    assert app.text_area[0].value == "저장한 메모"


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
    assert f"s03_{AID}_opened" not in app.session_state  # 다시 열면 제출된 상태를 새로 읽는다 (06 8.2)


# --- 2단계: 영상 처리·처리 결과 저장·처리 이력 (06 5.6·8.4, R-10·R-11) ---
LOG = {"algorithm": "median", "params": {"kernel": 5}, "roi": {"x": 1, "y": 2, "w": 3, "h": 4},
       "result_path": "results/CXR-007_log1.png", "created_at": None}


def layouts(app):
    """보기 방식 radio 의 선택지 (처리를 적용했을 때만 있다)."""
    return [list(g.options) for g in app.button_group if "나란히" in g.options]


def test_choosing_processing_applies_and_records_it(monkeypatch):
    """CLAHE를 고르면 기본값으로 바로 적용되고, 보기 방식이 생기고, [임시 저장] 때 사용한 처리로 넘어간다."""
    calls = []
    app = open_review(monkeypatch, lambda user, aid: opened(), calls)
    assert not layouts(app)  # 처리 전에는 보기 방식이 없다
    app.selectbox[0].set_value("clahe").run()
    assert not app.exception
    assert layouts(app) == [["나란히", "원본", "처리 결과"]]
    assert next(g for g in app.button_group if "나란히" in g.options).value == "처리 결과"  # 처음에는 한 장
    app.select_slider[0].set_value(3.0).run()
    button(app, "임시 저장").click()
    app.run()
    assert calls[0][2]["processing"] == [{"algorithm": "clahe", "params": {"clip_limit": 3.0, "tile": 8}}]


def test_canny_low_not_below_high_is_not_applied(monkeypatch):
    """Canny 하위 임계값 ≥ 상위 임계값이면 문구를 보여 주고 적용하지 않는다 (05 9.2)."""
    app = open_review(monkeypatch, lambda user, aid: opened())
    app.selectbox[0].set_value("canny").run()
    app.slider[0].set_value(150).run()  # low = high = 150
    assert app.error[0].value == "하위 임계값은 상위 임계값보다 작아야 합니다."
    assert not layouts(app)
    assert button(app, "저장").disabled


@pytest.mark.parametrize("returned, kind, message", [
    ("log1", "success", "처리 결과를 저장했습니다."),
    (None, "info", "같은 설정의 처리 결과가 이미 저장되어 있습니다."),
])
def test_save_result_sends_setting_and_roi(monkeypatch, returned, kind, message):
    """처리 [저장]은 지금 설정과 ROI로 save_processing_result 를 부르고 결과에 맞는 문구를 보여 준다 (06 4.8)."""
    saved = []

    def fake_save(user, aid, image, algorithm, params, roi):
        """가짜 저장."""
        saved.append((aid, image.shape, algorithm, params, roi))
        return returned

    monkeypatch.setattr(db, "save_processing_result", fake_save)
    app = open_review(monkeypatch, lambda user, aid: opened(draft=DRAFT))
    assert button(app, "저장").disabled  # 처리 없음
    app.selectbox[0].set_value("median").run()
    button(app, "저장").click()
    app.run()
    assert saved == [(AID, (64, 64), "median", {"kernel": 3}, DRAFT["roi"])]
    assert getattr(app, kind)[0].value == message


def test_reset_clears_processing_but_keeps_roi(monkeypatch):
    """[화면 초기화]는 처리를 해제하고 ROI·기준 처리는 그대로 둔다 (06 5.2·6장)."""
    app = open_review(monkeypatch, lambda user, aid: opened(draft=DRAFT))
    app.selectbox[0].set_value("otsu").run()
    button(app, "화면 초기화").click()
    app.run()
    assert app.selectbox[0].value is None
    assert not layouts(app)
    assert app.caption[-1].value == "ROI x 10, y 10, w 20, h 20 · 평균 100.0 · 표준편차 0.0 · 기준 원본"


def test_history_reapply_restores_setting_and_roi(monkeypatch):
    """처리 이력 줄을 고르면 [이 설정 다시 적용]이 생기고, 누르면 설정·저장된 ROI·기준 처리를 되살린다 (R-11)."""
    app = open_review(monkeypatch, lambda user, aid: opened(), logs=[LOG])
    app.session_state[f"s03_{AID}_history"] = {"selection": {"rows": [0], "columns": [], "cells": []}}
    app.run()
    button(app, "이 설정 다시 적용").click()
    app.run()
    assert not app.exception
    assert app.selectbox[0].value == "median"
    assert app.select_slider[0].value == 5
    assert app.caption[-1].value == "ROI x 1, y 2, w 3, h 4 · 평균 100.0 · 표준편차 0.0 · 기준 Median (kernel 5)"


def test_params_text_follows_table_order(monkeypatch):
    """Firestore가 키 이름순으로 돌려준 params 도 05 7.2 표 순서(clip_limit, tile)로 쓴다."""
    log = {**LOG, "algorithm": "clahe", "params": {"tile": 8, "clip_limit": 2.0}}
    app = open_review(monkeypatch, lambda user, aid: opened(), logs=[log])
    app.session_state[f"s03_{AID}_history"] = {"selection": {"rows": [0], "columns": [], "cells": []}}
    app.run()
    button(app, "이 설정 다시 적용").click()
    app.run()
    assert app.caption[-1].value.endswith("기준 CLAHE (clip_limit 2.0, tile 8)")


def test_toolbar_order_and_zoom_out_keeps_mode(monkeypatch):
    """도구 막대는 [확대 / 이동 / ROI 그리기] [축소] [화면 초기화] 순서이고, [축소]를 눌러도 모드는 그대로다 (06 5.2)."""
    app = open_review(monkeypatch, lambda user, aid: opened())
    modes = next(g for g in app.button_group if "이동" in g.options)
    assert list(modes.options) == ["확대", "이동", "ROI 그리기"]
    labels = [b.label for b in app.button]
    assert labels.index("축소") < labels.index("화면 초기화")
    modes.set_value("이동").run()
    app.session_state["s03_viewer_view"] = (-0.5, 31.5, -0.5, 31.5)  # 확대한 상태 (영상 64×64)
    app.run()
    button(app, "축소").click()
    app.run()
    assert not app.exception
    assert next(g for g in app.button_group if "이동" in g.options).value == "이동"


def test_list_link_above_title(monkeypatch):
    """판독 화면 제목 위에 S-04처럼 "목록으로" 링크가 있다."""
    app = open_review(monkeypatch, lambda user, aid: opened())
    assert [p.proto.label for p in app.get("page_link")] == ["목록으로"]


def test_full_view_disables_zoom_out_and_shows_hint(monkeypatch):
    """전체 보기에서는 [축소]가 비활성이고 안내가 보이며, 확대한 뒤에는 [축소]가 켜지고 안내가 사라진다."""
    hint = "확대한 뒤에 이동·축소할 수 있습니다."
    app = open_review(monkeypatch, lambda user, aid: opened())
    assert button(app, "축소").disabled
    assert hint in [c.value for c in app.caption]
    app.session_state["s03_viewer_view"] = (-0.5, 31.5, -0.5, 31.5)
    app.run()
    assert not button(app, "축소").disabled
    assert hint not in [c.value for c in app.caption]


def test_processed_label_has_prefix(monkeypatch):
    """처리 영상 귀퉁이 라벨은 "처리됨: " 으로 시작한다 (05 7.1, 06 5.4)."""
    from ui import viewer
    labels = []
    monkeypatch.setattr(viewer, "render_viewer", lambda image, key, **kw: labels.append(kw.get("process_label")))
    app = open_review(monkeypatch, lambda user, aid: opened())
    app.selectbox[0].set_value("clahe").run()
    assert labels[0] is None and labels[-1] == "처리됨: CLAHE (clip_limit 2.0, tile 8)"
