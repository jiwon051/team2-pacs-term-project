"""S-04 판독 리포트 화면."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from pacs import db, storage
from pacs.config import (
    ALGORITHM_NAMES,
    FEEDBACK_DONE,
    HOME_PAGES,
    LABEL_NAMES,
    ROLE_INSTRUCTOR,
    ROLE_STUDENT,
    STATUS_COLORS,
    STATUS_NAMES,
)
from pacs.report import NO_VALUE, compare_rows, score_text, zone_names
from pacs.status import MSG_EMPTY_COMMENT, MSG_LOAD_FAILED, MSG_NOT_FOUND, InvalidState, PermissionDenied
from ui.common import format_time, require_login

APP_DIR = Path(__file__).resolve().parent.parent

# 화면 문구 (06 10장)
TITLE = "판독 리포트 · {case_id} · {student}"
MOCK_LABEL = "모의 데이터"
MSG_NO_FEEDBACK = "아직 피드백 코멘트가 없습니다."
MSG_FEEDBACK_SAVED = "피드백 코멘트를 저장했습니다."

logger = logging.getLogger(__name__)


def back_link(role: str) -> None:
    """목록으로 가는 링크. 목록 화면이 없으면 안 둔다."""
    path = HOME_PAGES.get(role)
    if path and (APP_DIR / path).exists():
        st.page_link(path, label="목록으로", icon=":material/arrow_back:")


def show_image(case: dict) -> None:
    """보기용 영상."""
    try:
        st.image(storage.read_file_bytes(case["view_path"]), alt=f"{case['id']} 흉부 X-ray")
    except Exception as e:  # 영상이 없어도 나머지는 보여 준다
        logger.error("report.show_image case=%s %s(%s)", case.get("id"), type(e).__name__, e)


def card_title(icon: str, text: str) -> None:
    """카드 제목."""
    st.markdown(f":material/{icon}: **{text}**")


def info_table(rows: dict, alt: str) -> None:
    """항목·값 표."""
    st.table(rows, border="horizontal", alt=alt)


def show_score(score: dict) -> None:
    """채점 결과 카드."""
    ok, perfect = score["label_ok"], score["perfect"]
    with st.container(horizontal=True):
        st.metric("판단", "○" if ok else "×", "맞음" if ok else "틀림",
                  delta_color="green" if ok else "red", delta_arrow="off", border=True)
        for key, name, color in (("hit", "적중", "green"), ("miss", "누락", "red"), ("over", "과잉", "orange")):
            st.metric(name, len(score[key]), zone_names(score[key]) if score[key] else None,
                      delta_color=color, delta_arrow="off", border=True)
        st.metric("완전 정답", "○" if perfect else "×", "판단·구역 모두 맞음" if perfect else "누락·과잉 있음",
                  delta_color="green" if perfect else "gray", delta_arrow="off", border=True)
    st.caption(f"채점 결과 · {score_text(score)}")


def show_compare(report: dict) -> None:
    """내 판독·AI·정답 비교 표."""
    rows = compare_rows(report["attempt"], report["ai"], report["answer"])
    with st.container(border=True):
        card_title("compare_arrows", "내 판독 · AI · 정답 비교")
        st.table(pd.DataFrame(rows), hide_index=True, border="horizontal", alt="내 판독, AI 판독, 정답 비교")


def setting_text(setting: dict) -> str:
    """처리 설정 글자. 예: CLAHE (clip_limit 2.0, tile 8)"""
    params = ", ".join(f"{k} {v}" for k, v in setting.get("params", {}).items())
    return f"{ALGORITHM_NAMES.get(setting['algorithm'], setting['algorithm'])} ({params})"


def show_processing(attempt: dict) -> None:
    """사용한 처리와 ROI 정보."""
    used = [setting_text(p) for p in attempt.get("processing") or []]
    roi = attempt.get("roi")
    rows = {"사용한 처리": " → ".join(used) if used else NO_VALUE}
    if roi:
        stats = attempt.get("roi_stats") or {}
        source = attempt.get("roi_source") or {}
        rows.update({
            "ROI 좌표": f"x {roi['x']}, y {roi['y']}",
            "ROI 크기": f"{roi['w']} × {roi['h']}",
            "평균 · 표준편차": f"{stats.get('mean', NO_VALUE)} · {stats.get('std', NO_VALUE)}",
            "기준 처리": setting_text(source) if source else "보기용 영상",
        })
    info_table(rows, "사용한 처리와 ROI 정보")


def show_details(report: dict) -> None:
    """기본 정보·내 판독·사용한 처리·정답 카드."""
    attempt, case, answer = report["attempt"], report["case"], report["answer"] or {}
    top_left, top_right = st.columns(2)
    with top_left.container(border=True, height="stretch"):
        card_title("info", "기본 정보")
        info_table({"케이스 ID": case["id"], "실습생": report["student_name"],
                    "제출 시각": format_time(attempt.get("submitted_at")),
                    "촬영 방향": case.get("view_position") or NO_VALUE}, "기본 정보")
    with top_right.container(border=True, height="stretch"):
        card_title("edit_note", "내 판독")
        info_table({"판단": LABEL_NAMES.get(attempt.get("label"), NO_VALUE),
                    "체크 구역": zone_names(attempt.get("zones")),
                    "판독 메모": attempt.get("memo") or NO_VALUE}, "내 판독")
    bottom_left, bottom_right = st.columns(2)
    with bottom_left.container(border=True, height="stretch"):
        card_title("tune", "사용한 처리")
        show_processing(attempt)
    with bottom_right.container(border=True, height="stretch"):
        card_title("task_alt", "정답·해설")
        info_table({"정답 판단": LABEL_NAMES.get(answer.get("label"), NO_VALUE),
                    "정답 구역": zone_names(answer.get("zones")),
                    "해설": answer.get("explanation") or NO_VALUE}, "정답과 해설")


def show_feedback(report: dict, user: dict | None = None) -> None:
    """피드백 코멘트 (역할별: 실습생은 최신 코멘트만, 지도자는 입력·수정·수정 이력까지 표시)."""
    with st.container(border=True):
        card_title("chat", "피드백 코멘트")
        feedback = report["feedback"]
        status = report["assignment"].get("status")
        is_instructor = bool(user and user.get("role") == ROLE_INSTRUCTOR)

        if not is_instructor:
            if status != FEEDBACK_DONE or not feedback:
                st.info(MSG_NO_FEEDBACK)
                return
            with st.chat_message("instructor", avatar=":material/school:"):
                st.write(feedback.get("comment", ""))
                st.caption(f"{report['feedback_author']} · {format_time(feedback.get('created_at'))}")
            return

        assignment_id = report["assignment"]["id"]
        notice_key = f"s04_feedback_saved_{assignment_id}"
        busy_key = f"s04_feedback_busy_{assignment_id}"
        if st.session_state.pop(notice_key, False):
            st.success(MSG_FEEDBACK_SAVED)

        if status == FEEDBACK_DONE and feedback:
            with st.chat_message("instructor", avatar=":material/school:"):
                st.write(feedback.get("comment", ""))
                st.caption(f"{report['feedback_author']} · {format_time(feedback.get('created_at'))}")

        default_comment = feedback.get("comment", "") if (status == FEEDBACK_DONE and feedback) else ""
        label = "피드백 코멘트 수정" if status == FEEDBACK_DONE else "피드백 코멘트 입력"
        comment_text = st.text_area(
            label,
            value=default_comment,
            key=f"s04_comment_input_{assignment_id}",
            placeholder="실습생에게 전달할 피드백 코멘트를 입력하세요.",
        )

        if st.button(
            "코멘트 저장",
            type="primary",
            disabled=st.session_state.get(busy_key, False),
            key=f"s04_save_feedback_{assignment_id}",
        ):
            if not comment_text or not comment_text.strip():
                st.error(MSG_EMPTY_COMMENT)
            else:
                st.session_state[busy_key] = True
                try:
                    db.save_feedback(user, assignment_id, comment_text)
                    st.session_state[notice_key] = True
                    st.rerun()
                except (PermissionDenied, InvalidState) as e:
                    st.error(e.message)
                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    logger.error("report.save_feedback assignment=%s %s(%s)", assignment_id, type(e).__name__, e)
                    st.error(MSG_LOAD_FAILED)
                finally:
                    st.session_state[busy_key] = False

        history = (feedback or {}).get("history") or []
        if history:
            with st.expander(f"수정 이력 ({len(history)}건)"):
                for item in reversed(history):
                    st.markdown(f"- **{format_time(item.get('at'))}** — {item.get('comment', '')}")


def main() -> None:
    """판독 리포트 화면."""
    user = require_login(ROLE_STUDENT, ROLE_INSTRUCTOR)
    assignment_id = st.query_params.get("assignment")
    try:
        if not assignment_id:
            raise InvalidState(MSG_NOT_FOUND)
        report = db.get_report(user, assignment_id)
    except (PermissionDenied, InvalidState) as e:
        st.error(e.message)
        back_link(user["role"])
        return
    except Exception as e:  # 오류 내용은 로그에만
        logger.error("report.main uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
        return

    case = report["case"]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(TITLE.format(case_id=case["id"], student=report["student_name"]))
        status = report["assignment"].get("status")
        st.badge(STATUS_NAMES.get(status, status), color=STATUS_COLORS.get(status, "gray"))
        if report["attempt"].get("is_mock"):
            st.badge(MOCK_LABEL, color="orange")
    left, right = st.columns([1, 2])
    with left.container(border=True, height="stretch"):
        card_title("radiology", "영상")
        if case.get("view_path"):
            show_image(case)
    with right:
        show_compare(report)
        show_score(report["attempt"]["score"])
    show_details(report)
    show_feedback(report, user)


main()
