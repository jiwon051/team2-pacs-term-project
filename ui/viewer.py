"""영상 뷰어 (화면 명세서 5·6장): 확대·이동·축소·화면 초기화, 박스 그리기, 겹침 표시, 귀퉁이 정보.

S-03 판독, S-04 판독 리포트, S-08 정답 입력이 함께 쓴다. 영상은 원본 픽셀 크기 그대로 좌표축에 놓고
(픽셀 i는 i-0.5 ~ i+0.5), 보이는 범위(view)는 (x0, x1, y0, y1) 튜플이다. 앞의 함수들은 화면 없이 계산만 한다.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Callable, Sequence

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pacs import config
from pacs.grading import zone_cells
from pacs.roi import box_from_points

View = tuple[float, float, float, float]  # (x0, x1, y0, y1), x0 < x1, y0 < y1

MODE_ZOOM = "확대"
MODE_PAN = "이동"
ZOOM_OUT = "축소"  # 모드가 아니라 누를 때마다 한 번 넓히는 버튼 (06 5.2)
LAYOUT_SIDE = "나란히"
LAYOUT_ORIGINAL = "원본"
LAYOUT_PROCESSED = "처리 결과"
LAYOUTS = (LAYOUT_SIDE, LAYOUT_ORIGINAL, LAYOUT_PROCESSED)  # 06 5.2 보기 방식
MSG_ZOOM_FIRST = "확대한 뒤에 이동·축소할 수 있습니다."  # 전체 보기일 때 도구 막대 아래 안내


# ---------------------------------------------------------------------------
# 보이는 범위 계산 (화면 없이 테스트할 수 있다)
# ---------------------------------------------------------------------------
def full_view(width: int, height: int) -> View:
    """영상 전체가 보이는 범위를 돌려준다."""
    return (-0.5, width - 0.5, -0.5, height - 0.5)


def _clamp(view: View, width: int, height: int) -> View:
    """크기는 그대로 두고 범위가 영상 밖으로 나가지 않게 옮긴다 (영상보다 크면 영상 크기로 줄인다)."""
    x0, x1, y0, y1 = view
    w, h = min(x1 - x0, width), min(y1 - y0, height)
    x0 = max(-0.5, min(x0, width - 0.5 - w))
    y0 = max(-0.5, min(y0, height - 0.5 - h))
    return (x0, x0 + w, y0, y0 + h)


def zoom_to(xs: Sequence[float], ys: Sequence[float], width: int, height: int) -> View | None:
    """드래그한 박스로 확대한 범위를 만든다. 영상 비율에 맞게 넓히고, 1픽셀보다 작으면 None."""
    x0, x1 = max(min(xs), -0.5), min(max(xs), width - 0.5)
    y0, y1 = max(min(ys), -0.5), min(max(ys), height - 0.5)
    w, h = x1 - x0, y1 - y0
    if w < 1 or h < 1:
        return None
    # 찌그러져 보이지 않게 영상과 같은 가로세로 비율로 맞춘다 (박스 중심 기준)
    aspect = width / height
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return _clamp((cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), width, height)


def pan(view: View, start: tuple[float, float], end: tuple[float, float], width: int, height: int) -> View:
    """드래그한 방향·거리만큼 보이는 범위를 옮긴다 (영상이 마우스를 따라가는 방향)."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    x0, x1, y0, y1 = view
    return _clamp((x0 - dx, x1 - dx, y0 - dy, y1 - dy), width, height)


def zoom_out(view: View, width: int, height: int) -> View:
    """보이는 범위를 중심 기준으로 넓힌다 (영상 전체보다 넓어지지 않음)."""
    x0, x1, y0, y1 = view
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * config.VIEWER_ZOOM_OUT, (y1 - y0) * config.VIEWER_ZOOM_OUT
    return _clamp((cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), width, height)


# ---------------------------------------------------------------------------
# 그림 만들기
# ---------------------------------------------------------------------------
def _add_box(fig: go.Figure, box: dict, style: dict, label: str | None = None) -> None:
    """박스 {x, y, w, h}를 영상 위에 테두리로 그린다 (칸 경계: x-0.5 ~ x+w-0.5)."""
    x0, y0 = box["x"] - 0.5, box["y"] - 0.5
    fig.add_shape(
        type="rect", x0=x0, y0=y0, x1=x0 + box["w"], y1=y0 + box["h"],
        line={"color": style["color"], "width": style["width"], "dash": style["dash"]},
    )
    if label:
        fig.add_annotation(
            x=x0, y=y0, text=label, showarrow=False, xanchor="left", yanchor="bottom",
            font={"color": style["color"], "size": config.VIEWER_CORNER_FONT_SIZE},
        )


def _add_zones(fig: go.Figure, width: int, height: int, checked_zones: Sequence[str], grid: bool) -> None:
    """체크한 구역을 반투명으로 칠하고, 구역 경계선과 칸 이름을 그린다 (05 4장 경계, 06 5.5)."""
    cells = {code: [v - 0.5 for v in cell] for code, cell in zone_cells(width, height).items()}
    fill = config.OVERLAY_CHECKED_ZONE
    for code in checked_zones:
        x0, x1, y0, y1 = cells[code]
        fig.add_shape(
            type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
            fillcolor=fill["color"], opacity=fill["opacity"], line={"width": 0},
        )
    if not grid:
        return
    line = dict(config.OVERLAY_ZONE_GRID)  # color·width·dash
    mx = cells["LU"][0]                     # x = W ÷ 2
    fig.add_shape(type="line", x0=mx, x1=mx, y0=-0.5, y1=height - 0.5, line=line)
    for y in (cells["RM"][2], cells["RL"][2]):  # y = H ÷ 3, 2 × H ÷ 3
        fig.add_shape(type="line", x0=-0.5, x1=width - 0.5, y0=y, y1=y, line=line)
    for code, (x0, _, _, y1) in cells.items():  # 칸 왼쪽 아래: 왼쪽 위 귀퉁이 정보와 겹치지 않게 (06 5.4)
        fig.add_annotation(
            x=x0, y=y1, text=code, showarrow=False, xanchor="left", yanchor="bottom",
            font={"color": line["color"], "size": config.VIEWER_CORNER_FONT_SIZE},
        )


def _conf_text(conf: float) -> str:
    """AI 확신도를 0.5에서 올려 소수 둘째 자리 글자로 만든다 (05 3.2, 06 5.5 `AI 0.72`)."""
    return f"AI {Decimal(repr(float(conf))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"


def _corner(fig: go.Figure, text: str, x: float, y: float, xanchor: str, yanchor: str) -> None:
    """영상 귀퉁이에 고정되는 밝은 회색 작은 글씨를 쓴다 (확대·이동해도 제자리, 영상 칸 기준)."""
    fig.add_annotation(
        xref="x domain", yref="y domain", x=x, y=y, text=text, showarrow=False, xanchor=xanchor, yanchor=yanchor,
        font={"color": config.VIEWER_CORNER_COLOR, "size": config.VIEWER_CORNER_FONT_SIZE},
    )


def build_figure(
    image: np.ndarray,
    view: View,
    *,
    case_id: str,
    projection: str,
    process_label: str | None = None,
    answer_boxes: Sequence[dict] | None = None,
    ai_boxes: Sequence[dict] | None = None,
    roi: dict | None = None,
    checked_zones: Sequence[str] | None = None,
    zone_grid: bool = False,
) -> go.Figure:
    """영상·보이는 범위·겹침 표시·귀퉁이 정보로 Plotly 그림을 만든다."""
    height, width = image.shape[:2]
    fig = px.imshow(image, binary_string=True)
    fig.update_traces(hoverinfo="skip", hovertemplate=None)
    fig.update_coloraxes(showscale=False)
    x0, x1, y0, y1 = view
    fig.update_layout(
        dragmode="select", selectdirection="d", margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=config.VIEWER_HEIGHT,
        xaxis={"range": [x0, x1], "visible": False, "constrain": "domain"},
        yaxis={"range": [y1, y0], "visible": False, "scaleanchor": "x", "constrain": "domain"},
    )
    _add_zones(fig, width, height, checked_zones or [], zone_grid)
    for box in answer_boxes or []:
        _add_box(fig, box, config.OVERLAY_ANSWER)
    for box in ai_boxes or []:
        _add_box(fig, box, config.OVERLAY_AI, _conf_text(box["conf"]))
    if roi is not None:
        _add_box(fig, roi, config.OVERLAY_ROI)
    _corner(fig, f"{case_id} / {projection}", 0.01, 0.99, "left", "top")
    # 크기와 처리 상태를 두 줄로: 나란히 보기처럼 칸이 좁아도 왼쪽 위 글자와 겹치지 않게 (06 5.4)
    _corner(fig, f"{width} × {height}<br>{process_label or '원본'}", 0.99, 0.99, "right", "top")
    _corner(fig, "R", 0.01, 0.5, "left", "middle")
    _corner(fig, "교육용", 0.99, 0.01, "right", "bottom")
    return fig


def _legend(answer_boxes, ai_boxes, roi, can_draw_roi: bool, checked_zones=None, zone_grid: bool = False) -> str:
    """영상 아래 범례 한 줄 (색과 선 모양을 함께 적는다)."""
    def item(style: dict, text: str) -> str:
        """범례 한 칸을 그 표시의 색 글자로 만든다."""
        return f'<span style="color:{style["color"]}">{text}</span>'

    items = []
    if checked_zones is not None:
        items.append(item(config.OVERLAY_CHECKED_ZONE, "▦ 내가 체크한 구역"))
    if zone_grid:
        items.append(item(config.OVERLAY_ZONE_GRID, "┈ 구역 경계선"))
    if answer_boxes is not None:
        items.append(item(config.OVERLAY_ANSWER, "━ 정답 박스"))
    if ai_boxes is not None:
        items.append(item(config.OVERLAY_AI, "┅ AI 박스(참고)"))
    if roi is not None or can_draw_roi:
        items.append(item(config.OVERLAY_ROI, "━ ROI"))
    return " · ".join(items)


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------
def render_viewer(
    image: np.ndarray,
    key: str,
    *,
    case_id: str,
    projection: str,
    draw: str | None = None,
    on_draw: Callable[[dict], None] | None = None,
    on_reset: Callable[[], None] | None = None,
    process_label: str | None = None,
    answer_boxes: Sequence[dict] | None = None,
    ai_boxes: Sequence[dict] | None = None,
    roi: dict | None = None,
    checked_zones: Sequence[str] | None = None,
    zone_grid: bool = False,
    original: np.ndarray | None = None,
) -> None:
    """도구 막대와 영상을 그린다.

    draw: 그리기 모드 이름 ("ROI" 또는 "박스"). None이면 [확대 / 이동]만 둔다.
    on_draw: 박스를 그리면 원본 픽셀 정수 {x, y, w, h}로 불린다 (범위 검사는 부르는 쪽 몫). 부른 뒤 화면을 다시 그린다.
        다시 그리면 on_draw 안에서 띄운 문구는 사라지므로, 검사 결과·오류 문구는 session_state에 남겨 두고 화면에서 보여 준다.
        on_draw는 예외를 밖으로 던지지 않는다 (던지면 같은 선택으로 다시 불린다).
    on_reset: [화면 초기화]를 누르면 불린다 (처리 해제는 부르는 쪽 몫).
    answer_boxes·ai_boxes: None이면 그 표시를 쓰지 않는 화면, 목록이면 그린다 (AI 박스는 conf 필요).
        AI 박스는 부르는 쪽이 임계값 이상만 걸러서 준다 (06 5.5, 05 12장).
    checked_zones·zone_grid: S-04에서 내가 체크한 구역 코드 목록과 구역 경계선 표시 여부.
    original: 처리를 적용했을 때 넘기는 보기용 영상(image가 처리 결과). 주면 보기 방식 [나란히 / 원본 / 처리 결과]가 생기고,
        나란히는 두 영상을 같은 확대 범위로 좌우에 놓는다 (06 5.2·5.3).
    """
    height, width = image.shape[:2]
    view_key, shape_key, draw_key = f"{key}_view", f"{key}_shape", f"{key}_draws"
    if st.session_state.get(shape_key) != (case_id, width, height):  # 처음이거나 다른 케이스·영상이면 전체 보기
        st.session_state[shape_key] = (case_id, width, height)
        st.session_state[view_key] = full_view(width, height)
        st.session_state[draw_key] = 0
    view: View = st.session_state[view_key]

    def _set_view(new_view: View) -> None:
        """보이는 범위를 바꾼다 (버튼 콜백용)."""
        st.session_state[view_key] = new_view

    def _reset() -> None:
        """전체 보기로 돌리고 부르는 쪽의 초기화(처리 해제)를 부른다."""
        _set_view(full_view(width, height))
        if on_reset:
            on_reset()

    draw_mode = f"{draw} 그리기" if draw else None
    modes = [MODE_ZOOM, MODE_PAN] + ([draw_mode] if draw_mode else [])  # 06 5.2: [확대 / 이동 / ROI 그리기]
    mode_key = f"{key}_mode"

    def _zoom_out() -> None:
        """[축소]: 지금 보이는 범위를 넓힌다 (버튼 콜백용)."""
        _set_view(zoom_out(st.session_state[view_key], width, height))
    # 스타일 요소는 모드와 상관없이 항상 두어서 모드를 바꿔도 영상 위치가 밀리지 않게 한다 (도구 막대보다 먼저 둬서 막대와 영상 사이를 띄우지 않는다)
    pan_css = (
        ".nsewdrag{cursor:move !important}.select-outline,.selectionlayer,.outline-controllers{display:none !important}"
        if st.session_state.get(mode_key) == MODE_PAN
        else ""
    )
    st.markdown(f"<style>{pan_css}</style>", unsafe_allow_html=True)
    layout_key = f"{key}_layout"
    layout = (st.session_state.get(layout_key) or LAYOUT_PROCESSED) if original is not None else None
    panes = {LAYOUT_SIDE: [(original, None), (image, process_label)], LAYOUT_ORIGINAL: [(original, None)]}.get(
        layout, [(image, process_label)]
    )
    # 한 장일 때는 상자 폭을 영상 폭에 맞춘다 (나란히는 칸 전체)
    viewer = st.container(gap="xsmall", width="stretch" if len(panes) > 1 else int(config.VIEWER_HEIGHT * width / height))
    # 06 5.2: 영상 바로 위 한 줄에 [확대 / 이동 / ROI 그리기] [축소] [화면 초기화], 보기 방식
    tools = viewer.container(horizontal=True, vertical_alignment="center")
    # 붙은 버튼 묶음으로 도구 막대를 버튼 모양으로 맞춘다. 다시 눌러 선택을 풀면 기본값으로 본다
    mode = tools.segmented_control(
        "모드", modes, default=MODE_ZOOM, key=mode_key, label_visibility="collapsed"
    ) or MODE_ZOOM
    x0, x1, y0, y1 = view
    is_full = x1 - x0 >= width - 1e-6 and y1 - y0 >= height - 1e-6  # 전체 보기: 더 넓히거나 옮길 곳이 없다 (06 5.2)
    tools.button(ZOOM_OUT, key=f"{key}_zoom_out", on_click=_zoom_out, disabled=is_full)
    tools.button("화면 초기화", key=f"{key}_reset", on_click=_reset)
    if original is not None:  # 보기 방식은 처리를 적용했을 때만 보인다. 처음에는 한 장(처리 결과)
        tools.segmented_control("보기 방식", LAYOUTS, default=LAYOUT_PROCESSED, key=layout_key, label_visibility="collapsed")
    if is_full:  # 고장처럼 보이지 않게 안내한다
        viewer.caption(MSG_ZOOM_FIRST)

    chart_key = f"{key}_chart_{mode}_{len(panes)}_{[round(v, 1) for v in view]}_{st.session_state[draw_key]}"
    boxes = []
    for i, (col, (pane, label)) in enumerate(zip(viewer.columns(len(panes)), panes)):  # 나란히는 같은 view를 쓰므로 함께 움직인다
        fig = build_figure(
            pane, view, case_id=case_id, projection=projection, process_label=label,
            answer_boxes=answer_boxes, ai_boxes=ai_boxes, roi=roi, checked_zones=checked_zones, zone_grid=zone_grid,
        )
        if mode == MODE_PAN:  # 이동 모드: 드래그 박스·선택 영역을 숨긴다
            fig.update_layout(newselection={"line": {"color": "rgba(0,0,0,0)", "width": 1}}, activeselection={"opacity": 0})
        event = col.plotly_chart(
            fig, key=f"{chart_key}_{i}_{label is None}", on_select="rerun", selection_mode="box", width="stretch",
            config={"displayModeBar": False},  # Plotly 도구 막대를 통째로 숨긴다 (귀퉁이 글자를 가리지 않게)
        )
        boxes = boxes or event["selection"]["box"]
    legend = _legend(answer_boxes, ai_boxes, roi, draw == "ROI", checked_zones, zone_grid)
    st.markdown(legend or "&nbsp;", unsafe_allow_html=True)  # 06 5.5: 범례 줄은 항상 둔다

    if not boxes:
        return
    xs, ys = boxes[-1]["x"], boxes[-1]["y"]  # 여러 개가 넘어오면 마지막 것만 쓴다
    if mode == MODE_ZOOM:
        new_view = zoom_to(xs, ys, width, height)
    elif mode == MODE_PAN:  # [시작점, 끝점] 순서로 온다
        new_view = pan(view, (xs[0], ys[0]), (xs[1], ys[1]), width, height)
    else:
        if on_draw:
            on_draw(box_from_points(xs, ys))
        st.session_state[draw_key] += 1  # 차트를 새로 만들어 선택 박스를 지운다
        st.rerun()
        return
    if new_view is not None and new_view != view:
        _set_view(new_view)
        st.rerun()
