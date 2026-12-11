"""S-04 판독 리포트 화면 테스트."""

from datetime import datetime, timezone
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from pacs import auth, db
from pacs.config import FEEDBACK_DONE, GRADED, ROLE_STUDENT, STUDENT_TABS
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
    assert metrics["과잉"] == ("0", "")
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
