"""S-08 정답 입력 화면 (지도자 전용, 06 화면 명세서 9장, 05 계산·처리 규칙 13~15장, R-05, R-22, R-27)."""

from __future__ import annotations

import copy
import logging
from typing import Any

import pandas as pd
import streamlit as st

from pacs import config, db
from pacs.ai_model import (
    SOURCE_ADDED,
    boxes_over_threshold,
    count_edited_boxes,
    draft_from_ai,
    fill_added_source,
    run_inference,
)
from pacs.config import (
    AI_DONE,
    AI_FAILED,
    CASE_PENDING_ANSWER,
    CASE_READY,
    LABEL_NAMES,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    LABELS,
    ROLE_INSTRUCTOR,
    STATUS_NAMES,
    VIEWS_DIR,
    ZONE_NAMES,
)
from pacs.grading import boxes_zones
from pacs.roi import round_half_up
from pacs.status import (
    MSG_ANSWER_LOCKED,
    MSG_LOAD_FAILED,
    MSG_MISSING_BOX,
    MSG_MISSING_LABEL,
    MSG_NOT_FOUND,
    InvalidState,
    PermissionDenied,
)
from pacs.storage import load_gray_image
from ui.common import require_login
from ui.viewer import render_viewer

st.set_page_config(page_title="정답 입력", layout="wide")

logger = logging.getLogger(__name__)
CASES_PAGE = config.HOME_PAGES[ROLE_INSTRUCTOR]
MSG_CONFIRM_PROMPT = "정답을 확정하면 케이스가 접수 상태가 되어 배정할 수 있습니다. 확정할까요?"
MSG_CONFIRM_SUCCESS = "정답을 확정했습니다. 이제 배정할 수 있습니다."
MSG_UPDATE_SUCCESS = "정답을 수정했습니다."


def _load_case(user: dict, case_id: str) -> dict | None:
    """케이스 단건 문서를 조회한다."""
    try:
        return db.get_case(user, case_id)
    except InvalidState:
        return None


def _normalize_boxes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """표/세션의 박스 목록을 정수 좌표와 출처가 채워진 딕셔너리 목록으로 정리한다."""
    filled = fill_added_source(rows or [])
    cleaned: list[dict[str, Any]] = []
    for row in filled:
        if row is None:
            continue
        try:
            x = round_half_up(float(row["x"]))
            y = round_half_up(float(row["y"]))
            w = round_half_up(float(row["w"]))
            h = round_half_up(float(row["h"]))
        except (KeyError, TypeError, ValueError):
            continue
        source = str(row.get("source") or SOURCE_ADDED).strip() or SOURCE_ADDED
        cleaned.append({"x": x, "y": y, "w": w, "h": h, "source": source})
    return cleaned


def _validate_boxes(boxes: list[dict[str, Any]], width: int, height: int) -> str | None:
    """박스 좌표와 크기가 영상 범위 안인지 검사한다. 문제가 있으면 오류 문구를 돌려준다."""
    for idx, box in enumerate(boxes, start=1):
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        if w <= 0 or h <= 0:
            return f"{idx}번 박스의 너비(w)와 높이(h)는 1 이상이어야 합니다."
        if x < 0 or y < 0 or x + w > width or y + h > height:
            return f"{idx}번 박스가 영상 범위({width} × {height})를 벗어났습니다."
    return None


def _build_explanation_preview(label: str | None, zones: list[str]) -> str:
    """05 계산·처리 규칙 13.3장 형식의 해설 미리보기 문장을 만든다."""
    if label is None:
        return MSG_MISSING_LABEL
    if label == LABEL_NORMAL:
        return "정답: 정상 (RSNA 판독자 라벨 기준)"
    if not zones:
        return MSG_MISSING_BOX
    zone_labels = ", ".join(ZONE_NAMES[z] for z in zones)
    return f"정답: 폐렴 의심 · 음영 위치: {zone_labels} 구역 (RSNA 판독자 라벨 기준)"


def _init_case_state(
    case_id: str,
    is_pending: bool,
    answer: dict | None,
) -> tuple[str, str, str, str, str]:
    """케이스별 세션 키를 준비하고, 처음 연 경우 초기 상태를 채운다."""
    init_key = f"s08_init_{case_id}"
    label_key = f"s08_label_{case_id}"
    boxes_key = f"s08_boxes_{case_id}"
    draft_used_key = f"s08_draft_used_{case_id}"
    draft_rows_key = f"s08_draft_rows_{case_id}"
    ver_key = f"s08_editor_ver_{case_id}"

    expected_token = (case_id, is_pending, bool(answer))
    if st.session_state.get(init_key) != expected_token:
        st.session_state[init_key] = expected_token
        st.session_state[ver_key] = 0
        st.session_state[draft_used_key] = False
        st.session_state[draft_rows_key] = []

        if not is_pending and answer:
            st.session_state[label_key] = answer.get("label", LABEL_NORMAL)
            saved_boxes = [
                {
                    "x": int(b["x"]),
                    "y": int(b["y"]),
                    "w": int(b["w"]),
                    "h": int(b["h"]),
                    "source": b.get("source") or SOURCE_ADDED,
                }
                for b in (answer.get("boxes") or [])
            ]
            st.session_state[boxes_key] = saved_boxes
        else:
            st.session_state[label_key] = None
            st.session_state[boxes_key] = []

    return label_key, boxes_key, draft_used_key, draft_rows_key, ver_key


def _set_busy(busy_key: str) -> None:
    """버튼 클릭 콜백에서 작업 중 플래그를 먼저 켠다."""
    st.session_state[busy_key] = True


def _render_case_selector(user: dict) -> None:
    """주소 파라미터(?case=) 없이 들어왔을 때 정답 대기 케이스 선택 상자를 보여준다."""
    st.title("정답 입력")
    st.info("AI 초안은 참고용입니다. 정답 확정 책임은 지도자에게 있습니다.")

    pending_cases = db.list_cases(user, status=CASE_PENDING_ANSWER)
    if not pending_cases:
        st.info("정답 대기 케이스가 없습니다.")
        if st.button("케이스 목록으로 이동"):
            st.switch_page(CASES_PAGE)
        return

    options = [c["id"] for c in pending_cases]
    labels_map = {
        c["id"]: f"{c['id']} ({c.get('view_position') or '-'})"
        for c in pending_cases
    }
    selected = st.selectbox(
        "정답 대기 케이스 선택",
        options=options,
        format_func=lambda cid: labels_map.get(cid, cid),
    )
    if st.button("선택한 케이스 열기", type="primary"):
        st.query_params["case"] = selected
        st.rerun()


def _render_ai_status(ai_result: dict | None) -> None:
    """06 9.3장 형식에 맞춰 AI 추론 요약 또는 실패 사유를 표시한다."""
    if not ai_result:
        st.caption("AI 결과 없음")
        return

    status = ai_result.get("status")
    if status == AI_FAILED:
        reason = ai_result.get("error") or "AI 추론에 실패했습니다."
        st.warning(f"AI 실행 실패: {reason}")
        return

    if status == AI_DONE:
        threshold = ai_result.get("threshold")
        over_boxes = boxes_over_threshold(ai_result.get("boxes", []), threshold)
        ai_label = ai_result.get("ai_label", "")
        label_text = LABEL_NAMES.get(ai_label, ai_label or "-")
        inference_ms = ai_result.get("inference_ms")
        time_text = f"{inference_ms}ms" if inference_ms is not None else "-"
        st.markdown(
            f"**AI 결과**: 박스 **{len(over_boxes)}개** (임계값 {threshold}) · "
            f"AI 판단 **{label_text}** · 추론 시간 **{time_text}**"
        )


def _execute_confirm(
    user: dict,
    case_id: str,
    label: str,
    boxes: list[dict[str, Any]],
    draft_used: bool,
    draft_rows: list[dict[str, Any]],
) -> None:
    """정답 확정 DB 트랜잭션을 실행하고 S-06 알림을 남긴 뒤 케이스 목록으로 이동한다."""
    final_boxes = boxes if label == LABEL_PNEUMONIA else []
    edited_count = count_edited_boxes(draft_rows, final_boxes, label, draft_used)
    db.confirm_answer_key(
        user,
        case_id,
        label,
        boxes=final_boxes,
        ai_draft_used=draft_used,
        ai_boxes_edited=edited_count,
    )
    st.session_state.pop(f"s08_confirm_open_{case_id}", None)
    st.session_state.setdefault("s06_flash", []).append(("success", MSG_CONFIRM_SUCCESS))
    st.switch_page(CASES_PAGE)


def main() -> None:
    """S-08 정답 입력 화면을 렌더링하고 정답 확정·수정을 처리한다."""
    user = require_login(ROLE_INSTRUCTOR)

    case_id = st.query_params.get("case")
    if isinstance(case_id, list):
        case_id = case_id[0] if case_id else None

    if not case_id:
        _render_case_selector(user)
        return

    case = _load_case(user, case_id)
    if case is None:
        st.error(MSG_NOT_FOUND)
        if st.button("케이스 목록으로 이동"):
            st.switch_page(CASES_PAGE)
        return

    case_status = case.get("status", CASE_PENDING_ANSWER)
    is_pending = case_status == CASE_PENDING_ANSWER
    answer = db.get_answer_key(user, case_id)
    ai_result = db.get_ai_result(user, case_id)
    is_locked = (case_status == CASE_READY) and bool((answer or {}).get("locked", False))

    view_path = case.get("view_path") or f"{VIEWS_DIR}/{case_id}.png"
    try:
        gray_image = load_gray_image(view_path)
    except Exception as exc:
        logger.error("instructor_answer.load_gray_image case=%s path=%s %s(%s)", case_id, view_path, type(exc).__name__, exc)
        st.error(MSG_LOAD_FAILED)
        return

    img_h, img_w = gray_image.shape[:2]
    projection = case.get("view_position") or "-"

    label_key, boxes_key, draft_used_key, draft_rows_key, ver_key = _init_case_state(
        case_id, is_pending, answer
    )
    busy_key = f"s08_busy_{case_id}"
    is_busy = bool(st.session_state.get(busy_key, False))

    st.title(f"정답 입력 · {case_id}")
    st.info("AI 초안은 참고용입니다. 정답 확정 책임은 지도자에게 있습니다.")

    if is_locked:
        st.warning(MSG_ANSWER_LOCKED)

    flash_notice = st.session_state.pop(f"s08_notice_{case_id}", None)
    if flash_notice:
        kind, msg = flash_notice
        if kind == "error":
            st.error(msg)
        elif kind == "success":
            st.success(msg)
        else:
            st.info(msg)

    left_col, right_col = st.columns([1, 2])

    with left_col:
        status_text = STATUS_NAMES.get(case_status, case_status)
        st.markdown(f"**케이스 상태**: {status_text} · **촬영 방향**: {projection}")
        _render_ai_status(ai_result)

        # AI 버튼 2종: [AI 다시 실행](정답 대기 전용) · [AI 초안 불러오기]
        if not is_locked:
            btn_cols = st.columns(2 if is_pending else 1)
            if is_pending:
                if btn_cols[0].button(
                    "AI 다시 실행",
                    key=f"s08_rerun_ai_{case_id}",
                    width="stretch",
                    disabled=is_busy,
                    on_click=_set_busy,
                    args=(busy_key,),
                ):
                    try:
                        with st.spinner("AI 추론을 다시 실행하는 중입니다..."):
                            new_ai = run_inference(gray_image, case_id)
                            db.save_ai_result(user, case_id, new_ai)
                        st.rerun()
                    except (InvalidState, PermissionDenied) as exc:
                        st.error(exc.message)
                    except Exception as exc:
                        logger.error("instructor_answer.rerun_ai case=%s %s(%s)", case_id, type(exc).__name__, exc)
                        st.error("AI 다시 실행 중 오류가 발생했습니다.")
                    finally:
                        st.session_state[busy_key] = False

            draft_btn_col = btn_cols[1] if is_pending else btn_cols[0]
            if draft_btn_col.button(
                "AI 초안 불러오기",
                key=f"s08_load_draft_{case_id}",
                width="stretch",
                disabled=is_busy,
            ):
                draft = draft_from_ai(ai_result)
                if draft is None:
                    st.session_state[f"s08_notice_{case_id}"] = (
                        "info",
                        "AI 초안이 없습니다. 직접 입력해 주세요.",
                    )
                else:
                    draft_boxes = copy.deepcopy(draft.get("boxes", []))
                    st.session_state[boxes_key] = draft_boxes
                    st.session_state[label_key] = draft.get("label", LABEL_NORMAL)
                    st.session_state[draft_used_key] = True
                    st.session_state[draft_rows_key] = copy.deepcopy(draft_boxes)
                    st.session_state[ver_key] += 1
                st.rerun()

        st.divider()

        # 판단 선택 (정답 대기 첫 화면은 미선택, 이후 정상 / 폐렴 의심 선택)
        selected_label: str | None = st.radio(
            "판단",
            options=list(LABELS),
            format_func=lambda code: LABEL_NAMES[code],
            key=label_key,
            horizontal=True,
            disabled=is_locked or is_busy,
        )

        # 판단이 '정상'이거나 잠금 상태이면 박스 표 비활성화 (06 9.3)
        boxes_disabled = is_locked or is_busy or (selected_label == LABEL_NORMAL)

        st.markdown("**정답 박스 표**")
        current_boxes: list[dict[str, Any]] = st.session_state.get(boxes_key, [])
        df_init = pd.DataFrame(current_boxes, columns=["x", "y", "w", "h", "source"])

        editor_key = f"s08_editor_{case_id}_{st.session_state[ver_key]}"
        edited_df = st.data_editor(
            df_init,
            key=editor_key,
            num_rows="fixed" if boxes_disabled else "dynamic",
            disabled=boxes_disabled,
            width="stretch",
            hide_index=True,
            column_config={
                "x": st.column_config.NumberColumn("x", min_value=0, max_value=img_w, step=1, format="%d"),
                "y": st.column_config.NumberColumn("y", min_value=0, max_value=img_h, step=1, format="%d"),
                "w": st.column_config.NumberColumn("w", min_value=1, max_value=img_w, step=1, format="%d"),
                "h": st.column_config.NumberColumn("h", min_value=1, max_value=img_h, step=1, format="%d"),
                "source": st.column_config.TextColumn("출처", disabled=True),
            },
        )

        raw_records = edited_df.to_dict(orient="records") if isinstance(edited_df, pd.DataFrame) else list(edited_df)
        clean_boxes = _normalize_boxes(raw_records)
        if not boxes_disabled:
            st.session_state[boxes_key] = clean_boxes

        # 자동 계산 정답 구역 & 해설 미리보기 (수정 불가)
        effective_boxes = clean_boxes if selected_label == LABEL_PNEUMONIA else []
        calc_zones = boxes_zones(effective_boxes, img_w, img_h) if effective_boxes else []
        zones_display = (
            ", ".join(f"{ZONE_NAMES[z]}({z})" for z in calc_zones)
            if calc_zones
            else "없음"
        )
        st.markdown(f"**정답 구역**: {zones_display}")

        explanation_text = _build_explanation_preview(selected_label, calc_zones)
        st.text_area(
            "해설 미리보기 (자동 생성 · 수정 불가)",
            value=explanation_text,
            height=80,
            disabled=True,
            key=f"s08_expl_preview_{case_id}",
        )

        # 저장 버튼 분기: [정답 확정] (@st.dialog 확인 창) vs [수정 저장]
        if not is_locked:
            confirm_flag_key = f"s08_confirm_open_{case_id}"

            @st.dialog("정답 확정")
            def _confirm_dialog() -> None:
                """정답 확정 전 확인 창(06 4.5)을 띄운다."""
                st.write(MSG_CONFIRM_PROMPT)
                c_cancel, c_ok = st.columns(2)
                if c_cancel.button("취소", width="stretch", key=f"s08_dialog_cancel_{case_id}", disabled=is_busy):
                    st.session_state.pop(confirm_flag_key, None)
                    st.rerun()
                if c_ok.button(
                    "정답 확정",
                    type="primary",
                    width="stretch",
                    key=f"s08_dialog_ok_{case_id}",
                    disabled=is_busy,
                    on_click=_set_busy,
                    args=(busy_key,),
                ):
                    try:
                        _execute_confirm(
                            user,
                            case_id,
                            selected_label,
                            clean_boxes,
                            bool(st.session_state.get(draft_used_key, False)),
                            st.session_state.get(draft_rows_key, []),
                        )
                    except (InvalidState, PermissionDenied, ValueError) as exc:
                        st.session_state.pop(confirm_flag_key, None)
                        st.session_state[f"s08_notice_{case_id}"] = (
                            "error",
                            getattr(exc, "message", str(exc)),
                        )
                        st.rerun()
                    finally:
                        st.session_state[busy_key] = False

            if is_pending:
                if st.button(
                    "정답 확정",
                    type="primary",
                    width="stretch",
                    key=f"s08_btn_confirm_{case_id}",
                    disabled=is_busy,
                ):
                    if selected_label is None:
                        st.error(MSG_MISSING_LABEL)
                    elif selected_label == LABEL_PNEUMONIA and not clean_boxes:
                        st.error(MSG_MISSING_BOX)
                    else:
                        range_err = _validate_boxes(effective_boxes, img_w, img_h)
                        if range_err:
                            st.error(range_err)
                        else:
                            st.session_state[confirm_flag_key] = True

                if st.session_state.get(confirm_flag_key):
                    _confirm_dialog()
            else:
                if st.button(
                    "수정 저장",
                    type="primary",
                    width="stretch",
                    key=f"s08_btn_update_{case_id}",
                    disabled=is_busy,
                    on_click=_set_busy,
                    args=(busy_key,),
                ):
                    try:
                        if selected_label is None:
                            st.error(MSG_MISSING_LABEL)
                        elif selected_label == LABEL_PNEUMONIA and not clean_boxes:
                            st.error(MSG_MISSING_BOX)
                        else:
                            range_err = _validate_boxes(effective_boxes, img_w, img_h)
                            if range_err:
                                st.error(range_err)
                            else:
                                db.update_answer_key(
                                    user,
                                    case_id,
                                    selected_label,
                                    boxes=effective_boxes,
                                )
                                st.session_state[f"s08_notice_{case_id}"] = ("success", MSG_UPDATE_SUCCESS)
                                st.rerun()
                    except (InvalidState, PermissionDenied, ValueError) as exc:
                        st.error(getattr(exc, "message", str(exc)))
                    finally:
                        st.session_state[busy_key] = False

    with right_col:
        ai_boxes_for_viewer = (
            boxes_over_threshold(ai_result.get("boxes", []), ai_result.get("threshold"))
            if ai_result and ai_result.get("status") == AI_DONE
            else []
        )

        def _handle_draw_box(new_box: dict[str, int]) -> None:
            """오른쪽 뷰어 [박스 그리기] 드래그 시 표에 새 줄(출처: 추가)을 넣는다."""
            err = _validate_boxes([new_box], img_w, img_h)
            if err:
                st.session_state[f"s08_notice_{case_id}"] = ("error", err)
                return
            updated = list(st.session_state.get(boxes_key, []))
            updated.append({**new_box, "source": SOURCE_ADDED})
            st.session_state[boxes_key] = updated
            st.session_state[ver_key] += 1

        render_viewer(
            gray_image,
            key=f"s08_viewer_{case_id}",
            case_id=case_id,
            projection=projection,
            draw=None if boxes_disabled else "박스",
            on_draw=None if boxes_disabled else _handle_draw_box,
            answer_boxes=effective_boxes,
            ai_boxes=ai_boxes_for_viewer,
        )


if __name__ == "__main__":
    main()