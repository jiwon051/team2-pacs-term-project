"""S-03 판독 화면 (06 8장, R-07·R-09·R-13·R-18·R-19)."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import streamlit as st

from pacs import db, storage
from pacs.config import (
    ALGORITHM_NAMES,
    FEEDBACK_DONE,
    GRADED,
    LABEL_NAMES,
    LABELS,
    REPORT_PAGE,
    ROLE_STUDENT,
    ZONE_NAMES,
    ZONES,
)
from pacs.processing import apply_processing
from pacs.report import make_roi_stats
from pacs.roi import check_roi, roi_histogram
from pacs.status import MSG_ALREADY_SUBMITTED, MSG_LOAD_FAILED, MSG_MISSING_LABEL, MSG_NOT_FOUND, InvalidState, PermissionDenied
from ui.common import require_login
from ui.viewer import render_viewer

# 화면 문구 (06 4.5·4.8·8장)
TITLE = "판독 · {case_id}"
MSG_DRAFT_SAVED = "임시 저장했습니다."
CONFIRM_SUBMIT = "제출하면 수정할 수 없습니다. 제출할까요?"
BASELINE = "원본"

logger = logging.getLogger(__name__)


def setting_text(setting: Optional[dict]) -> str:
    """처리 설정 글자 (S-04와 같은 형식). 예: CLAHE (clip_limit 2.0, tile 8). 없으면 "원본"."""
    if not setting:
        return BASELINE
    params = ", ".join(f"{k} {v}" for k, v in setting["params"].items())
    return f"{ALGORITHM_NAMES[setting['algorithm']]} ({params})"


def _key(aid: str, name: str) -> str:
    """배정마다 따로 쓰는 session_state 키."""
    return f"s03_{aid}_{name}"


def _open(user: dict, aid: str) -> dict:
    """과제를 한 번만 열고(배정 -> 판독 중) 임시 저장 내용으로 입력칸을 채운다."""
    opened_key = _key(aid, "opened")
    if opened_key not in st.session_state:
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
        st.switch_page(REPORT_PAGE, query_params={"assignment": aid})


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


def viewer_panel(aid: str, case: dict, image: np.ndarray) -> None:
    """오른쪽 뷰어: 확대·이동·ROI 그리기, 겹침 표시는 ROI만, ROI 정보 + 히스토그램 (06 5·6장)."""
    roi_key, source_key, error_key = _key(aid, "roi"), _key(aid, "roi_source"), _key(aid, "roi_error")
    height, width = image.shape[:2]
    source_now: dict = {}  # shortcut: 처리 패널(2단계)을 붙이기 전이라 늘 원본

    def on_draw(box: dict) -> None:
        """ROI를 검사해 바꾸고, 그때 보이던 처리를 ROI 기준 처리로 남긴다. 틀리면 문구만 남긴다."""
        try:
            check_roi(box, width, height)
        except ValueError as e:
            st.session_state[error_key] = str(e)  # ROI는 바꾸지 않는다 (06 6장)
            return
        st.session_state[roi_key] = box
        st.session_state[source_key] = dict(source_now)
        st.session_state.pop(error_key, None)

    roi = st.session_state[roi_key]
    render_viewer(image, "s03_viewer", case_id=case["id"], projection=case.get("view_position") or "",
                  draw="ROI", on_draw=on_draw, roi=roi or None)
    if st.session_state.get(error_key):
        st.error(st.session_state[error_key])
    if roi:
        source = st.session_state[source_key]
        stats = make_roi_stats(image, {"roi": roi, "roi_source": source})
        st.caption(f"ROI x {roi['x']}, y {roi['y']}, w {roi['w']}, h {roi['h']} · 평균 {stats['mean']} · "
                   f"표준편차 {stats['std']} · 기준 {setting_text(source)}")
        shown = apply_processing(image, source["algorithm"], source["params"]) if source else image
        st.bar_chart(roi_histogram(shown, roi), height=160)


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
        return
    except Exception as e:  # 오류 내용은 로그에만
        logger.error("student_review.main uid=%s %s(%s)", user.get("uid"), type(e).__name__, e)
        st.error(MSG_LOAD_FAILED)
        return

    st.title(TITLE.format(case_id=case["id"]))
    left, right = st.columns([1, 2])
    with left:
        input_panel(user, aid, image)
    with right:
        viewer_panel(aid, case, image)


main()
