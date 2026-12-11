"""S-07 케이스 등록 화면 (지도자 전용, 06 화면 명세서 7.7장, R-03, R-04, R-22)."""

from __future__ import annotations

import streamlit as st

from pacs import db
from pacs.config import AI_THRESHOLD, LABEL_NAMES, ROLE_INSTRUCTOR
from pacs.dicom_io import DicomValidationError
from pacs.status import InvalidState, PermissionDenied

try:
    st.set_page_config(page_title="케이스 등록", layout="wide")
except Exception:
    pass


def _check_instructor() -> dict:
    """로그인 및 지도자 권한을 확인한다 (03 상태·권한 규칙 8·10장)."""
    user = st.session_state.get("user")
    if not user:
        st.error("로그인이 필요합니다.")
        st.stop()
    if user.get("role") != ROLE_INSTRUCTOR:
        st.error("이 작업을 할 권한이 없습니다.")
        st.stop()
    return user


def _start_submit() -> None:
    """[등록] 버튼 클릭 즉시 중복 클릭을 막기 위해 제출 플래그를 켠다 (03 11.3장)."""
    st.session_state["s07_submitting"] = True


def _render_ai_summary(ai_result: dict) -> None:
    """AI 추론 성공·실패 결과를 화면 명세서 7.7장 형식에 맞춰 표시한다."""
    if ai_result.get("status") == "failed":
        reason = ai_result.get("error") or "AI 추론에 실패했습니다."
        st.warning(f"AI 초안 생성 실패: {reason} (정답 입력 화면에서 직접 입력할 수 있습니다.)")
        return

    threshold = ai_result.get("threshold")
    if threshold is None:
        threshold = AI_THRESHOLD if AI_THRESHOLD is not None else 0.1
    boxes = [b for b in ai_result.get("boxes", []) if float(b.get("conf", 0.0)) >= float(threshold)]
    ai_label = ai_result.get("ai_label", "")
    label_text = LABEL_NAMES.get(ai_label, ai_label or "-")
    inference_ms = ai_result.get("inference_ms")
    time_text = f"{inference_ms}ms" if inference_ms is not None else "-"

    st.markdown(
        f"- **AI 결과**: 검출 박스 **{len(boxes)}개** (임계값 {threshold}) · "
        f"AI 판단 **{label_text}** · 추론 시간 **{time_text}**"
    )


def _render_result(result: dict) -> None:
    """등록 완료 후 케이스 정보, 보기용 영상 미리보기, AI 결과 및 S-08 이동 버튼을 표시한다."""
    case_id = result["case_id"]
    meta = result["metadata"]
    ai_result = result["ai_result"]

    st.success(f"{case_id}을 등록했습니다.")

    left_col, right_col = st.columns([1, 1])
    with left_col:
        st.subheader("등록 결과")
        age_val = meta.get("age")
        age_text = f"{age_val}세" if age_val not in (None, "") else "-"
        view_pos = meta.get("view_position") or "-"
        sex_text = meta.get("sex") or "-"
        size_text = f"{meta.get('width', 0)} × {meta.get('height', 0)}"

        st.markdown(
            f"- **케이스 ID**: `{case_id}`\n"
            f"- **촬영 방향**: {view_pos}\n"
            f"- **나이 / 성별**: {age_text} / {sex_text}\n"
            f"- **영상 크기**: {size_text} px"
        )
        _render_ai_summary(ai_result)

        st.divider()
        if st.button("정답 입력으로 이동", key=f"goto_answer_{case_id}"):
            st.query_params["case"] = case_id
            st.session_state["selected_case_id"] = case_id
            st.switch_page("pages/instructor_answer.py")

    with right_col:
        st.image(
            result["view_png_bytes"],
            caption=f"{case_id} 보기용 영상",
            use_container_width=True,
        )


def main() -> None:
    user = _check_instructor()

    st.title("케이스 등록")
    st.caption("DICOM(.dcm) 파일, 20MB 이하")

    uploaded = st.file_uploader(
        "DICOM 파일 선택",
        type=None,
        accept_multiple_files=False,
    )

    is_submitting = bool(st.session_state.get("s07_submitting", False))
    clicked = st.button(
        "등록",
        type="primary",
        disabled=(uploaded is None or is_submitting),
        on_click=_start_submit,
    )

    if clicked and uploaded is not None:
        try:
            with st.spinner("케이스를 등록하고 AI 초안을 분석하는 중입니다..."):
                result = db.register_case(
                    user,
                    uploaded.getvalue(),
                    filename=uploaded.name,
                )
            st.session_state["s07_last_result"] = result
        except (DicomValidationError, PermissionDenied, InvalidState) as exc:
            st.session_state.pop("s07_last_result", None)
            st.error(exc.message)
        except FileExistsError:
            st.session_state.pop("s07_last_result", None)
            st.error("이미 같은 이름의 영상 파일이 저장되어 있어 등록할 수 없습니다.")
        except Exception:
            st.session_state.pop("s07_last_result", None)
            st.error("케이스 등록 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.")
        finally:
            st.session_state["s07_submitting"] = False

    last_result = st.session_state.get("s07_last_result")
    if last_result:
        _render_result(last_result)


if __name__ == "__main__":
    main()