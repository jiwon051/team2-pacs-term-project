"""S-04 판독 리포트 화면 테스트."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from pacs import auth, db, storage
from pacs.config import FEEDBACK_DONE, GRADED, OVERLAY_AI, OVERLAY_ANSWER, ROLE_STUDENT, STUDENT_TABS
from pacs.status import InvalidState, PermissionDenied

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
STUDENT = {"uid": "sA", "name": "실습생A", "email": "a@test.com", "role": ROLE_STUDENT}
AT = datetime(2026, 12, 10, 6, 20, tzinfo=timezone.utc)


def report(status=GRADED, is_mock=False, feedback=None):
    """가짜 get_report 결과."""
    return {
        "assignment": {"id": "CXR-007_sA", "case_id": "CXR-007", "status": status},
        "attempt": {"label": "pneumonia", "zones": ["RM"], "memo": "오른쪽 중간", "processing": [],
                    "roi": {}, "roi_source": {}, "roi_stats": {}, "submitted_at": AT, "is_mock": is_mock,
                    "score": {"label_ok": True, "hit": ["RM"], "miss": ["LM"], "over": [], "perfect": False}},
        "case": {"id": "CXR-007", "view_position": "PA"},
        "student_name": "실습생A",
        "answer": {"label": "pneumonia", "zones": ["RM", "LM"], "explanation": "정답: 폐렴 의심"},
        "ai": {"status": "failed"},
        "feedback": feedback,
        "feedback_author": "김지도",
    }


def open_report(monkeypatch, get_report, assignment="CXR-007_sA"):
    """실습생으로 로그인해 리포트를 연다."""
    monkeypatch.setattr(auth, "login", lambda email, password, get_user: dict(STUDENT))
    monkeypatch.setattr(db, "list_my_worklist", lambda user: {tab: [] for tab in STUDENT_TABS})
    monkeypatch.setattr(db, "get_report", get_report)
    monkeypatch.setattr(db, "list_processing_logs", lambda user, aid: [])
    app = AppTest.from_file(APP_FILE, default_timeout=30).run()
    app.text_input[0].input("a@test.com")
    app.text_input[1].input("pw")
    app.button[0].click()
    app.run()
    if assignment:
        app.query_params["assignment"] = assignment
    app.switch_page("pages/report.py")
    return app.run()


def test_report_shows_compare_and_score(monkeypatch):
    app = open_report(monkeypatch, lambda user, aid: report())
    assert not app.exception
    assert [t.value for t in app.title] == ["판독 리포트 · CXR-007 · 실습생A"]
    compare = app.table[0].value
    assert list(compare["AI 판독 (참고)"]) == ["AI 결과 없음", "—", "—"]
    markdown = [m.value for m in app.markdown]
    assert "채점 결과 · 판단 ○ · 적중 1 · 누락 1 · 과잉 0 · 완전 정답 ×" in [c.value for c in app.caption]
    metrics = {m.label: (m.value, m.delta) for m in app.metric}
    assert metrics["적중"] == ("1", "우중")
    assert metrics["누락"] == ("1", "좌중")
    assert metrics["과잉"] == ("0", "없음")
    assert all(delta for _, delta in metrics.values())  # 카드마다 배지가 있어 높이가 같다 (#127)
    assert ":green-badge[채점 완료]" in markdown
    assert "아직 피드백 코멘트가 없습니다." in [i.value for i in app.info]


def test_report_shows_feedback_and_mock_badge(monkeypatch):
    fb = {"comment": "좌중도 보세요", "created_at": AT}
    app = open_report(monkeypatch, lambda user, aid: report(status=FEEDBACK_DONE, is_mock=True, feedback=fb))
    assert "좌중도 보세요" in [m.value for m in app.markdown]
    assert "김지도 · 2026-12-10 15:20" in [c.value for c in app.caption]
    assert any("모의 데이터" in m.value for m in app.markdown)


@pytest.mark.parametrize("error, message", [
    (PermissionDenied(), "이 작업을 할 권한이 없습니다."),
    (InvalidState("현재 상태(판독 중)에서는 할 수 없는 작업입니다."), "현재 상태(판독 중)에서는 할 수 없는 작업입니다."),
])
def test_report_rejection_message(monkeypatch, error, message):
    def rejected(user, aid):
        raise error

    app = open_report(monkeypatch, rejected)
    assert [e.value for e in app.error] == [message]


def test_report_without_id(monkeypatch):
    app = open_report(monkeypatch, lambda user, aid: report(), assignment=None)
    assert [e.value for e in app.error] == ["항목을 찾을 수 없습니다."]


def test_report_shows_processing_names(monkeypatch):
    clahe = {"algorithm": "clahe", "params": {"clip_limit": 2.0, "tile": 8}}

    def with_processing(user, aid):
        data = report()
        data["attempt"].update(processing=[clahe], roi={"x": 210, "y": 430, "w": 180, "h": 150},
                        roi_source=clahe, roi_stats={"mean": 112.4, "std": 21.7})
        return data

    app = open_report(monkeypatch, with_processing)
    assert not app.exception
    rows = app.table[3].value
    assert rows.loc["사용한 처리"].iloc[0] == "CLAHE (clip_limit 2.0, tile 8)"
    assert rows.loc["기준 처리"].iloc[0] == "CLAHE (clip_limit 2.0, tile 8)"


def test_processing_names_follow_param_order(monkeypatch):
    """Firestore가 파라미터를 이름순으로 돌려줘도 05 7.2 표 순서로 쓴다."""
    clahe = {"algorithm": "clahe", "params": {"tile": 8, "clip_limit": 2.0}}
    canny = {"algorithm": "canny", "params": {"high": 150, "low": 50, "sigma": 1.0}}

    def with_processing(user, aid):
        data = report()
        data["attempt"]["processing"] = [clahe, canny]
        return data

    app = open_report(monkeypatch, with_processing)
    rows = app.table[3].value
    assert rows.loc["사용한 처리"].iloc[0] == "CLAHE (clip_limit 2.0, tile 8) → Canny (low 50, high 150, sigma 1.0)"


ROI = {"x": 10, "y": 12, "w": 20, "h": 16}
CLAHE = {"algorithm": "clahe", "params": {"clip_limit": 2.0, "tile": 8}}
OTSU = {"algorithm": "otsu", "params": {"blur": 3}}


def with_image(monkeypatch, **attempt):
    """영상이 있는 리포트 (정답 박스 1개, AI 박스는 임계값 위·아래 하나씩)."""
    monkeypatch.setattr(storage, "load_gray_image", lambda path, base_dir=None: np.full((64, 64), 100, np.uint8))

    def get_report(user, aid):
        data = report()
        data["case"]["view_path"] = "views/CXR-007.png"
        data["answer"]["boxes"] = [{"x": 5, "y": 5, "w": 10, "h": 10}]
        data["ai"] = {"status": "done", "ai_label": "pneumonia", "threshold": 0.5,
                      "boxes": [{"x": 30, "y": 30, "w": 8, "h": 8, "conf": 0.72},
                                {"x": 40, "y": 40, "w": 8, "h": 8, "conf": 0.3}]}
        data["attempt"].update(attempt)
        return data
    return get_report


def test_viewer_overlays_answer_ai_and_zones(monkeypatch):
    """뷰어에 정답 박스, 임계값 이상 AI 박스, 내 체크 구역을 겹쳐 그린다."""
    app = open_report(monkeypatch, with_image(monkeypatch))
    assert not app.exception
    shapes = json.loads(app.get("plotly_chart")[0].proto.spec)["layout"]["shapes"]
    colors = [shape.get("line", {}).get("color") for shape in shapes]
    assert colors.count(OVERLAY_ANSWER["color"]) == 1
    assert colors.count(OVERLAY_AI["color"]) == 1  # 확신도 0.3 박스는 그리지 않는다
    assert app.selectbox(key="s04_CXR-007_sA_algo").value is None
    assert app.selectbox(key="s04_CXR-007_sA_algo").placeholder == "없음"


def test_report_has_back_link(monkeypatch):
    """리포트가 열렸을 때도 목록으로 링크가 있다."""
    app = open_report(monkeypatch, lambda user, aid: report())
    links = [p.proto.label for p in app.get("page_link")]
    assert links == ["목록으로"]


def test_replay_uses_roi_and_its_source(monkeypatch):
    """ROI가 있으면 [다시 보기]가 제출 때 ROI를 그리고 ROI 기준 처리를 적용한다."""
    app = open_report(monkeypatch, with_image(monkeypatch, processing=[CLAHE, OTSU], roi=ROI, roi_source=CLAHE))
    app.button(key="s04_CXR-007_sA_replay").click().run()
    assert not app.exception
    assert app.session_state["s04_CXR-007_sA_roi"] == ROI
    assert app.selectbox(key="s04_CXR-007_sA_algo").value == "clahe"
    assert app.select_slider(key="s04_CXR-007_sA_clahe_clip_limit").value == 2.0


def test_replay_without_roi_uses_last_processing(monkeypatch):
    """ROI가 없으면 사용한 처리의 마지막 설정을 적용한다 (05 10.2)."""
    app = open_report(monkeypatch, with_image(monkeypatch, processing=[CLAHE, OTSU]))
    app.button(key="s04_CXR-007_sA_replay").click().run()
    assert not app.exception
    assert app.session_state["s04_CXR-007_sA_roi"] is None
    assert app.selectbox(key="s04_CXR-007_sA_algo").value == "otsu"
    assert app.select_slider(key="s04_CXR-007_sA_otsu_blur").value == 3


def test_roi_source_empty_is_original(monkeypatch):
    """ROI를 그릴 때 처리가 없었으면 기준 처리를 "원본"으로 적는다 (06 4.9)."""
    def get_report(user, aid):
        data = report()
        data["attempt"].update(roi=ROI, roi_source={}, roi_stats={"mean": 100.0, "std": 0.0})
        return data

    app = open_report(monkeypatch, get_report)
    assert app.table[3].value.loc["기준 처리"].iloc[0] == "원본"


def test_processing_history_table(monkeypatch):
    """처리 이력 표를 보여 주고, 줄을 고르면 저장된 결과 영상을 보여 준다."""
    logs = [{"algorithm": "otsu", "params": {"blur": 3}, "roi": ROI, "created_at": AT, "result_path": "results/a.png"}]
    monkeypatch.setattr(storage, "load_gray_image", lambda path, base_dir=None: np.zeros((8, 8), np.uint8))
    get_report = lambda user, aid: report()
    app = open_report(monkeypatch, get_report)
    monkeypatch.setattr(db, "list_processing_logs", lambda user, aid: logs)
    app.run()
    table = app.dataframe[0].value
    assert list(table["처리"]) == ["Otsu (blur 3)"]
    assert list(table["ROI"]) == ["x 10, y 12, w 20, h 16"]
    app.session_state["s04_CXR-007_sA_history"] = {"selection": {"rows": [0], "columns": [], "cells": []}}
    app.run()
    assert not app.exception
    assert len(app.get("image")) == 1


def test_reset_clears_processing(monkeypatch):
    """[화면 초기화]를 누르면 처리를 해제하고 ROI는 그대로 둔다 (06 5.2)."""
    app = open_report(monkeypatch, with_image(monkeypatch, processing=[CLAHE], roi=ROI, roi_source=CLAHE))
    app.button(key="s04_CXR-007_sA_replay").click().run()
    assert app.selectbox(key="s04_CXR-007_sA_algo").value == "clahe"
    app.button(key="s04_viewer_reset").click().run()
    assert not app.exception
    assert app.selectbox(key="s04_CXR-007_sA_algo").value is None
    assert app.session_state["s04_CXR-007_sA_roi"] == ROI
