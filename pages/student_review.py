"""S-03 판독 화면 (06 8장, R-07~R-11·R-13·R-18·R-19)."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import streamlit as st

from pacs import db, storage
from pacs.config import (
    ALGO_CANNY,
    ALGORITHM_NAMES,
    ALGORITHMS,
    FEEDBACK_DONE,
    GRADED,
    HOME_PAGES,
    LABEL_NAMES,
    LABELS,
    PROCESSING_PARAMS,
    REPORT_PAGE,
    ROLE_STUDENT,
    ZONE_NAMES,
    ZONES,
)
from pacs.processing import MSG_CANNY_THRESHOLD, apply_processing, update_used_processing
from pacs.report import make_roi_stats
from pacs.roi import check_roi, roi_histogram
from pacs.status import MSG_ALREADY_SUBMITTED, MSG_LOAD_FAILED, MSG_MISSING_LABEL, MSG_NOT_FOUND, InvalidState, PermissionDenied
from ui.common import format_time, require_login
from ui.viewer import render_viewer

# 화면 문구 (06 4.5·4.8·8장)
TITLE = "판독 · {case_id}"
MSG_DRAFT_SAVED = "임시 저장했습니다."
CONFIRM_SUBMIT = "제출하면 수정할 수 없습니다. 제출할까요?"
BASELINE = "원본"
PROCESSED = "처리됨: {setting}"  # 05 7.1 처리 영상 위 라벨
NO_PROCESSING = "없음"
MSG_RESULT_SAVED = "처리 결과를 저장했습니다."
MSG_RESULT_SAME = "같은 설정의 처리 결과가 이미 저장되어 있습니다."
NO_ROI = "ROI 없음"

logger = logging.getLogger(__name__)


def setting_text(setting: Optional[dict]) -> str:
    """처리 설정 글자 (S-04와 같은 형식). 예: CLAHE (clip_limit 2.0, tile 8). 없으면 "원본"."""
    if not setting:
        return BASELINE
    # 05 7.2 표 순서로 쓴다 (Firestore에서 읽은 params 는 키 이름순이라 화면마다 순서가 달라져서)
    order = list(PROCESSING_PARAMS[setting["algorithm"]])
    params = ", ".join(f"{k} {setting['params'][k]}" for k in sorted(setting["params"], key=order.index))
    return f"{ALGORITHM_NAMES[setting['algorithm']]} ({params})"


def _key(aid: str, name: str) -> str:
    """배정마다 따로 쓰는 session_state 키."""
    return f"s03_{aid}_{name}"


def _open(user: dict, aid: str) -> dict:
    """과제를 열고(배정 -> 판독 중) 임시 저장 내용으로 입력칸을 채운다. 다른 화면에 갔다 오면 다시 읽는다."""
    opened_key = _key(aid, "opened")
    # 다른 페이지로 나가면 Streamlit이 입력칸 키만 지우므로, 그때도 저장된 최신 draft 를 다시 읽는다 (R-19)
    if opened_key not in st.session_state or _key(aid, "memo") not in st.session_state:
        opened = db.open_assignment(user, aid)
        draft = opened["draft"]
        st.session_state[_key(aid, "label")] = draft.get("label")
        for zone in ZONES:
            st.session_state[_key(aid, zone)] = zone in (draft.get("zones") or [])
        st.session_state[_key(aid, "memo")] = draft.get("memo") or ""
        st.session_state[_key(aid, "processing")] = list(draft.get("processing") or [])
        st.session_state[_key(aid, "roi")] = draft.get("roi") or {}
        st.session_state[_key(aid, "roi_source")] = draft.get("roi_source") or {}
        st.session_state[opened_key] = opened
    return st.session_state[opened_key]


def current_draft(aid: str) -> dict:
    """입력칸과 뷰어 상태로 임시 저장·제출할 draft 를 만든다 (05 10.1)."""
    return {
        "label": st.session_state[_key(aid, "label")],
        "zones": [z for z in ZONES if st.session_state[_key(aid, z)]],
        "memo": st.session_state[_key(aid, "memo")],
        "processing": st.session_state[_key(aid, "processing")],
        "roi": st.session_state[_key(aid, "roi")],
        "roi_source": st.session_state[_key(aid, "roi_source")],
    }


def show_submitted(aid: str) -> None:
    """채점 완료·피드백 완료 과제: 판독 화면 대신 안내와 [판독 리포트 보기] (06 8.2)."""
    st.info(MSG_ALREADY_SUBMITTED)
    if st.button("판독 리포트 보기"):
        st.switch_page(REPORT_PAGE, query_params={"assignment": aid})


def save_draft(user: dict, aid: str) -> None:
    """[임시 저장]: 판단·구역·메모·사용한 처리·ROI·ROI 기준 처리를 덮어쓴다."""
    try:
        db.save_draft(user, aid, current_draft(aid))
        st.success(MSG_DRAFT_SAVED)
    except (PermissionDenied, InvalidState) as e:
        st.error(e.message)
    except ValueError as e:  # 05 9장 검사 문구
        st.error(str(e))
    except Exception as e:  # 오류 내용은 로그에만
        logger.error("student_review.save_draft aid=%s %s(%s)", aid, type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)


@st.dialog("제출")
def confirm_submit(user: dict, aid: str, image: np.ndarray) -> None:
    """확인 창: [제출]이면 지금 입력을 저장하고 제출한 뒤 판독 리포트로 간다 (06 4.5)."""
    st.write(CONFIRM_SUBMIT)
    cancel, submit = st.columns(2)
    if cancel.button("취소", width="stretch"):
        st.rerun()
    if submit.button("제출", type="primary", width="stretch"):
        try:
            db.save_draft(user, aid, current_draft(aid))  # submit_attempt 는 저장된 draft 로 리포트를 만든다
            db.submit_attempt(user, aid, image)
        except (PermissionDenied, InvalidState) as e:
            st.error(e.message)
            return
        except ValueError as e:
            st.error(str(e))
            return
        except Exception as e:
            logger.error("student_review.submit aid=%s %s(%s)", aid, type(e).__name__, e)
            st.error(MSG_LOAD_FAILED)
            return
        st.session_state.pop(_key(aid, "opened"), None)  # 다시 열면 제출된 상태를 새로 읽게 한다 (06 8.2)
        st.switch_page(REPORT_PAGE, query_params={"assignment": aid})


def _set_setting(aid: str, setting: dict) -> None:
    """알고리즘 선택과 파라미터 칸을 설정 {algorithm, params} 로 맞춘다 (버튼 콜백용)."""
    st.session_state[_key(aid, "algo")] = setting["algorithm"]
    for name, value in setting["params"].items():
        st.session_state[_key(aid, f"{setting['algorithm']}_{name}")] = value


def processing_panel(aid: str) -> dict:
    """① 영상 처리: 알고리즘·파라미터를 고르면 바로 적용할 설정을 돌려준다. 없음·잘못된 Canny면 빈 값 (06 5.6)."""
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
        st.error(MSG_CANNY_THRESHOLD)  # 적용하지 않는다 (05 9.2)
        return {}
    setting = {"algorithm": algo, "params": params}
    if st.session_state.get(_key(aid, "applied")) != setting:  # 바꾼 설정만 사용한 처리에 남긴다 (05 10.1)
        processing_key = _key(aid, "processing")
        st.session_state[processing_key] = update_used_processing(st.session_state[processing_key], algo, params)
        st.session_state[_key(aid, "applied")] = setting
    return setting


def save_result(user: dict, aid: str, image: np.ndarray, setting: dict) -> None:
    """처리 [저장]: 처리 결과 파일과 처리 이력을 저장한다. 마지막 저장과 같으면 안내만 (R-10, 06 4.8)."""
    try:
        saved = db.save_processing_result(user, aid, image, setting["algorithm"], setting["params"],
                                          st.session_state[_key(aid, "roi")])
    except (PermissionDenied, InvalidState) as e:
        st.error(e.message)
    except ValueError as e:
        st.error(str(e))
    except Exception as e:
        logger.error("student_review.save_result aid=%s %s(%s)", aid, type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
    else:
        if saved:
            st.success(MSG_RESULT_SAVED)
        else:
            st.info(MSG_RESULT_SAME)


def _reapply(aid: str, log: dict) -> None:
    """[이 설정 다시 적용]: 저장된 설정을 다시 고르고 저장된 ROI와 그 기준 처리를 그린다 (R-11)."""
    setting = {"algorithm": log["algorithm"], "params": dict(log["params"])}
    _set_setting(aid, setting)
    if log.get("roi"):
        st.session_state[_key(aid, "roi")] = dict(log["roi"])
        st.session_state[_key(aid, "roi_source")] = setting
        st.session_state.pop(_key(aid, "roi_error"), None)


def roi_text(roi: Optional[dict]) -> str:
    """ROI 좌표 글자. 없으면 "ROI 없음"."""
    return f"x {roi['x']}, y {roi['y']}, w {roi['w']}, h {roi['h']}" if roi else NO_ROI


def history_panel(user: dict, aid: str) -> None:
    """처리 이력(접기): 줄을 고르면 저장된 결과 영상과 [이 설정 다시 적용] (06 8.4)."""
    with st.expander("처리 이력"):
        try:
            logs = db.list_processing_logs(user, aid)
        except Exception as e:
            logger.error("student_review.history aid=%s %s(%s)", aid, type(e).__name__, e)
            st.error(MSG_LOAD_FAILED)
            return
        if not logs:
            return
        rows = [{"처리": setting_text(log), "ROI": roi_text(log.get("roi")), "저장 시각": format_time(log.get("created_at"))}
                for log in logs]
        event = st.dataframe(rows, hide_index=True, on_select="rerun", selection_mode="single-row",
                             key=_key(aid, "history"))
        selected = event.selection.rows
        if not selected:
            return
        log = logs[selected[0]]
        try:
            st.image(storage.load_gray_image(log["result_path"]), caption=setting_text(log))
        except Exception as e:
            logger.error("student_review.history_image aid=%s %s(%s)", aid, type(e).__name__, e)
            st.error(MSG_LOAD_FAILED)
        st.button("이 설정 다시 적용", on_click=_reapply, args=(aid, log))


def input_panel(user: dict, aid: str, image: np.ndarray) -> None:
    """② 판독 입력: 판단, 6구역 2열 × 3행, 메모, [임시 저장] [제출] (06 8.3)."""
    st.radio("판단", LABELS, format_func=LABEL_NAMES.get, index=None, horizontal=True, key=_key(aid, "label"))
    st.markdown("구역")
    for right, left in zip(ZONES[:3], ZONES[3:]):  # 왼쪽 열 = 환자 우측, 오른쪽 열 = 환자 좌측 (영상과 같은 방향)
        c1, c2 = st.columns(2)
        c1.checkbox(f"{ZONE_NAMES[right]} {right}", key=_key(aid, right))
        c2.checkbox(f"{ZONE_NAMES[left]} {left}", key=_key(aid, left))
    st.text_area("판독 메모", key=_key(aid, "memo"))
    c_save, c_submit = st.columns(2)
    if c_save.button("임시 저장", width="stretch"):
        save_draft(user, aid)
    if c_submit.button("제출", type="primary", width="stretch"):
        if st.session_state[_key(aid, "label")] is None:
            st.error(MSG_MISSING_LABEL)  # 확인 창을 띄우지 않는다 (06 8.3)
        else:
            confirm_submit(user, aid, image)


def viewer_panel(aid: str, case: dict, image: np.ndarray, setting: dict) -> None:
    """오른쪽 뷰어: 처리 결과·보기 방식, 확대·이동·ROI 그리기, 겹침 표시는 ROI만, ROI 정보 + 히스토그램 (06 5·6장)."""
    roi_key, source_key, error_key = _key(aid, "roi"), _key(aid, "roi_source"), _key(aid, "roi_error")
    height, width = image.shape[:2]

    def on_draw(box: dict) -> None:
        """ROI를 검사해 바꾸고, 그때 보이던 처리를 ROI 기준 처리로 남긴다. 틀리면 문구만 남긴다."""
        try:
            check_roi(box, width, height)
        except ValueError as e:
            st.session_state[error_key] = str(e)  # ROI는 바꾸지 않는다 (06 6장)
            return
        st.session_state[roi_key] = box
        st.session_state[source_key] = dict(setting)  # ROI를 그릴 때 적용돼 있던 처리 (05 8.2)
        st.session_state.pop(error_key, None)

    def on_reset() -> None:
        """[화면 초기화]: 처리를 해제한다. ROI·통계·기준 처리는 그대로 둔다 (06 5.2·6장)."""
        st.session_state[_key(aid, "algo")] = None

    roi = st.session_state[roi_key]
    shown = apply_processing(image, setting["algorithm"], setting["params"]) if setting else image
    render_viewer(shown, "s03_viewer", case_id=case["id"], projection=case.get("view_position") or "",
                  draw="ROI", on_draw=on_draw, on_reset=on_reset, roi=roi or None,
                  process_label=PROCESSED.format(setting=setting_text(setting)) if setting else None, original=image if setting else None)
    if st.session_state.get(error_key):
        st.error(st.session_state[error_key])
    if roi:
        source = st.session_state[source_key]
        stats = make_roi_stats(image, {"roi": roi, "roi_source": source})
        st.caption(f"ROI {roi_text(roi)} · 평균 {stats['mean']} · 표준편차 {stats['std']} · 기준 {setting_text(source)}")
        base = apply_processing(image, source["algorithm"], source["params"]) if source else image
        st.bar_chart(roi_histogram(base, roi), height=160)


def back_link() -> None:
    """내 과제 목록으로 가는 링크 (06 4.7)."""
    st.page_link(HOME_PAGES[ROLE_STUDENT], label="목록으로", icon=":material/arrow_back:")


def main() -> None:
    """판독 화면."""
    user = require_login(ROLE_STUDENT)
    aid = st.query_params.get("assignment")
    try:
        if not aid:
            raise InvalidState(MSG_NOT_FOUND)
        opened = _open(user, aid)
        if opened["status"] in (GRADED, FEEDBACK_DONE):
            show_submitted(aid)
            return
        case = opened["case"]
        image = storage.load_gray_image(case["view_path"])
    except (PermissionDenied, InvalidState) as e:
        st.error(e.message)
        back_link()
        return
    except Exception as e:  # 오류 내용은 로그에만
        logger.error("student_review.main uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
        return

    back_link()  # S-04처럼 제목 위에 둔다
    st.title(TITLE.format(case_id=case["id"]))
    left, right = st.columns([1, 2])
    with left:
        setting = processing_panel(aid)
        if st.button("저장", disabled=not setting):
            save_result(user, aid, image, setting)
        st.divider()
        input_panel(user, aid, image)
    with right:
        viewer_panel(aid, case, image, setting)
        history_panel(user, aid)


main()
