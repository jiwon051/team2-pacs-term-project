"""S-04 판독 리포트 화면."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from pacs import db, storage
from pacs.ai_model import boxes_over_threshold
from pacs.config import (
    AI_DONE,
    ALGO_CANNY,
    ALGORITHM_NAMES,
    ALGORITHMS,
    FEEDBACK_DONE,
    HOME_PAGES,
    LABEL_NAMES,
    PROCESSING_PARAMS,
    ROLE_INSTRUCTOR,
    ROLE_STUDENT,
    STATUS_COLORS,
    STATUS_NAMES,
)
from pacs.processing import MSG_CANNY_THRESHOLD, apply_processing
from pacs.report import NO_VALUE, compare_rows, score_text, zone_names
from pacs.status import MSG_EMPTY_COMMENT, MSG_LOAD_FAILED, MSG_NOT_FOUND, InvalidState, PermissionDenied
from ui.common import format_time, require_login
from ui.viewer import render_viewer

APP_DIR = Path(__file__).resolve().parent.parent

# 화면 문구 (06 10장)
TITLE = "판독 리포트 · {case_id} · {student}"
MOCK_LABEL = "모의 데이터"
MSG_NO_FEEDBACK = "아직 피드백 코멘트가 없습니다."
MSG_FEEDBACK_SAVED = "피드백 코멘트를 저장했습니다."
BASELINE = "원본"
PROCESSED = "처리됨: {setting}"  # 05 7.1 처리 영상 위 라벨
NO_PROCESSING = "없음"
NO_ZONE = "없음"  # 적중·누락·과잉 0개일 때 카드 배지
REPLAY = "내가 본 설정으로 다시 보기"

logger = logging.getLogger(__name__)


def back_link(role: str) -> None:
    """목록으로 가는 링크. 목록 화면이 없으면 안 둔다."""
    path = HOME_PAGES.get(role)
    if path and (APP_DIR / path).exists():
        st.page_link(path, label="목록으로", icon=":material/arrow_back:")


def _key(aid: str, name: str) -> str:
    """배정마다 따로 쓰는 session_state 키."""
    return f"s04_{aid}_{name}"


def load_image(case: dict) -> np.ndarray | None:
    """보기용 영상. 못 읽으면 None."""
    try:
        return storage.load_gray_image(case["view_path"])
    except Exception as e:  # 영상이 없어도 나머지는 보여 준다
        logger.error("report.load_image case=%s %s(%s)", case.get("id"), type(e).__name__, e)
        return None


def card_title(icon: str, text: str) -> None:
    """카드 제목."""
    st.markdown(f":material/{icon}: **{text}**")


def info_table(rows: dict, alt: str) -> None:
    """항목·값 표."""
    st.table(rows, border="horizontal", alt=alt)


def show_score(score: dict) -> None:
    """채점 결과 카드. 빈 칸에도 배지를 둬서 높이를 맞춘다."""
    ok, perfect = score["label_ok"], score["perfect"]
    with st.container(horizontal=True):
        st.metric("판단", "○" if ok else "×", "맞음" if ok else "틀림",
                  delta_color="green" if ok else "red", delta_arrow="off", border=True)
        for key, name, color in (("hit", "적중", "green"), ("miss", "누락", "red"), ("over", "과잉", "orange")):
            st.metric(name, len(score[key]), zone_names(score[key]) if score[key] else NO_ZONE,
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
    """처리 설정 글자. 예: CLAHE (clip_limit 2.0, tile 8). 없으면 "원본"."""
    if not setting:
        return BASELINE
    values = setting.get("params", {})
    order = list(PROCESSING_PARAMS.get(setting["algorithm"], {}))  # 05 7.2 표 순서
    keys = sorted(values, key=lambda k: order.index(k) if k in order else len(order))
    params = ", ".join(f"{k} {values[k]}" for k in keys)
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
            "기준 처리": setting_text(source),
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


def ai_boxes(ai: dict | None) -> list[dict]:
    """임계값 이상 AI 박스. AI가 실패했으면 빈 목록."""
    if not ai or ai.get("status") != AI_DONE:
        return []
    return boxes_over_threshold(ai.get("boxes", []), ai.get("threshold", 0))


def replay_setting(attempt: dict) -> tuple[dict | None, dict | None]:
    """다시 보기의 (ROI, 처리). ROI가 있으면 ROI 기준 처리, 없으면 사용한 처리의 마지막 (05 10.2)."""
    roi = attempt.get("roi") or None
    if roi:
        return roi, attempt.get("roi_source") or None
    used = attempt.get("processing") or []
    return None, (used[-1] if used else None)


def _set_setting(aid: str, setting: dict | None) -> None:
    """알고리즘 선택과 파라미터 칸을 설정으로 맞춘다. None이면 처리 없음."""
    st.session_state[_key(aid, "algo")] = setting["algorithm"] if setting else None
    for name, value in (setting or {}).get("params", {}).items():
        st.session_state[_key(aid, f"{setting['algorithm']}_{name}")] = value


def _replay(aid: str, attempt: dict) -> None:
    """[내가 본 설정으로 다시 보기]: 제출 때 ROI를 그리고 그 처리를 다시 적용한다."""
    roi, setting = replay_setting(attempt)
    st.session_state[_key(aid, "roi")] = roi
    _set_setting(aid, setting)


def processing_panel(aid: str) -> dict:
    """영상처리 도구 (저장 안 함, 06 5.6). 없음·잘못된 Canny면 빈 값."""
    algo = st.selectbox("영상 처리", (None, *ALGORITHMS), key=_key(aid, "algo"), placeholder=NO_PROCESSING,
                        format_func=lambda a: ALGORITHM_NAMES.get(a, NO_PROCESSING))
    if algo is None:
        return {}
    params = {}
    for name, spec in PROCESSING_PARAMS[algo].items():
        key = _key(aid, f"{algo}_{name}")
        st.session_state.setdefault(key, spec["default"])
        if "values" in spec:
            params[name] = st.select_slider(name, spec["values"], key=key)
        else:
            params[name] = st.slider(name, spec["min"], spec["max"], key=key)
    if algo == ALGO_CANNY and params["low"] >= params["high"]:
        st.error(MSG_CANNY_THRESHOLD)
        return {}
    return {"algorithm": algo, "params": params}


def show_viewer(report: dict, image: np.ndarray) -> None:
    """정답·AI 박스·내 체크 구역을 겹친 뷰어와 [내가 본 설정으로 다시 보기] (06 10.2)."""
    aid, attempt, case = report["assignment"]["id"], report["attempt"], report["case"]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        setting = processing_panel(aid)
        st.button(REPLAY, key=_key(aid, "replay"), on_click=_replay, args=(aid, attempt),
                  icon=":material/history:")
    shown = apply_processing(image, setting["algorithm"], setting["params"]) if setting else image

    def on_reset() -> None:
        """[화면 초기화]: 처리를 해제한다. ROI는 그대로 둔다 (06 5.2)."""
        st.session_state[_key(aid, "algo")] = None

    render_viewer(
        shown, "s04_viewer", case_id=case["id"], projection=case.get("view_position") or "", on_reset=on_reset,
        process_label=PROCESSED.format(setting=setting_text(setting)) if setting else None,
        original=image if setting else None,
        answer_boxes=(report["answer"] or {}).get("boxes") or [], ai_boxes=ai_boxes(report["ai"]),
        roi=st.session_state.get(_key(aid, "roi")), checked_zones=attempt.get("zones") or [], zone_grid=True,
    )


def roi_text(roi: dict | None) -> str:
    """ROI 좌표 글자."""
    return f"x {roi['x']}, y {roi['y']}, w {roi['w']}, h {roi['h']}" if roi else NO_VALUE


def show_history(user: dict, aid: str) -> None:
    """처리 이력: 줄을 고르면 저장된 처리 결과 영상 (06 10.3)."""
    with st.container(border=True):
        card_title("history", "처리 이력")
        try:
            logs = db.list_processing_logs(user, aid)
        except Exception as e:
            logger.error("report.history aid=%s %s(%s)", aid, type(e).__name__, e)
            st.error(MSG_LOAD_FAILED)
            return
        if not logs:
            st.caption(NO_VALUE)
            return
        rows = [{"처리": setting_text(log), "ROI": roi_text(log.get("roi")), "저장 시각": format_time(log.get("created_at"))}
                for log in logs]
        event = st.dataframe(rows, hide_index=True, on_select="rerun", selection_mode="single-row",
                             key=_key(aid, "history"))
        if not event.selection.rows:
            return
        log = logs[event.selection.rows[0]]
        try:
            st.image(storage.load_gray_image(log["result_path"]), caption=setting_text(log), width=400)
        except Exception as e:
            logger.error("report.history_image aid=%s %s(%s)", aid, type(e).__name__, e)
            st.error(MSG_LOAD_FAILED)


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
    back_link(user["role"])
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(TITLE.format(case_id=case["id"], student=report["student_name"]))
        status = report["assignment"].get("status")
        st.badge(STATUS_NAMES.get(status, status), color=STATUS_COLORS.get(status, "gray"))
        if report["attempt"].get("is_mock"):
            st.badge(MOCK_LABEL, color="orange")
    left, right = st.columns([3, 2])
    with left.container(border=True, height="stretch"):
        card_title("radiology", "영상")
        image = load_image(case) if case.get("view_path") else None
        if image is not None:
            show_viewer(report, image)
    with right:
        show_compare(report)
        show_score(report["attempt"]["score"])
    show_details(report)
    show_feedback(report, user)
    show_history(user, report["assignment"]["id"])


main()
