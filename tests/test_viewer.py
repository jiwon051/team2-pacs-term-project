"""ui/viewer.py의 보이는 범위 계산·그림 만들기 테스트 (화면 없이 계산만)."""

import numpy as np
import pytest

from pacs import config
from ui import viewer

W = H = 1024


def test_full_view_covers_all_pixels():
    """전체 보기는 첫 픽셀 가장자리(-0.5)부터 끝 픽셀 가장자리(W-0.5)까지다."""
    assert viewer.full_view(W, H) == (-0.5, W - 0.5, -0.5, H - 0.5)


def test_zoom_to_square_box():
    """정사각형 박스로 끌면 그 박스가 그대로 보이는 범위가 된다."""
    assert viewer.zoom_to([100, 300], [200, 400], W, H) == (100, 300, 200, 400)


def test_zoom_to_ignores_drag_direction():
    """오른쪽 아래에서 왼쪽 위로 끌어도 같은 범위다."""
    assert viewer.zoom_to([300, 100], [400, 200], W, H) == viewer.zoom_to([100, 300], [200, 400], W, H)


def test_zoom_to_keeps_image_aspect():
    """가로로 긴 박스는 영상 비율(정사각형)에 맞게 세로를 넓힌다."""
    x0, x1, y0, y1 = viewer.zoom_to([100, 500], [200, 250], W, H)
    assert x1 - x0 == pytest.approx(y1 - y0)
    assert (x0, x1) == (100, 500)


def test_zoom_to_stays_inside_image():
    """영상 밖까지 끌어도 보이는 범위는 영상 안에 머문다."""
    x0, x1, y0, y1 = viewer.zoom_to([-300, 200], [-300, 200], W, H)
    assert x0 >= -0.5 and y0 >= -0.5 and x1 <= W - 0.5 and y1 <= H - 0.5


def test_zoom_to_ignores_tiny_box():
    """1픽셀보다 작은 박스(그냥 클릭)는 확대하지 않는다."""
    assert viewer.zoom_to([100, 100.4], [200, 300], W, H) is None


def test_zoom_to_non_square_image():
    """가로로 긴 영상에서도 보이는 범위가 영상과 같은 비율이다."""
    x0, x1, y0, y1 = viewer.zoom_to([50, 100], [20, 60], 200, 100)
    assert (x1 - x0) / (y1 - y0) == pytest.approx(2)


def test_pan_moves_view_with_drag():
    """오른쪽으로 끌면 영상이 오른쪽으로 따라와서 보이는 범위는 왼쪽으로 간다."""
    view = (400.0, 600.0, 300.0, 500.0)
    assert viewer.pan(view, (500, 400), (540, 380), W, H) == (360.0, 560.0, 320.0, 520.0)


def test_pan_stops_at_image_edge():
    """이동해도 보이는 범위가 영상 밖으로 나가지 않고 크기도 그대로다."""
    view = (0.0, 200.0, 0.0, 200.0)
    moved = viewer.pan(view, (100, 100), (900, 900), W, H)
    assert moved == (-0.5, 199.5, -0.5, 199.5)


def test_zoom_out_doubles_range_around_center():
    """[축소]는 중심을 두고 보이는 범위를 VIEWER_ZOOM_OUT배로 넓힌다."""
    x0, x1, y0, y1 = viewer.zoom_out((400.0, 500.0, 400.0, 500.0), W, H)
    assert (x1 - x0, y1 - y0) == (100 * config.VIEWER_ZOOM_OUT,) * 2
    assert (x0 + x1) / 2 == 450


def test_zoom_out_never_wider_than_image():
    """아주 많이 축소해도 영상 전체보다 넓어지지 않는다."""
    view = viewer.zoom_out(viewer.full_view(W, H), W, H)
    assert view == viewer.full_view(W, H)


def _fig(**kwargs):
    """1024×1024 검은 영상을 전체 보기로 그린 그림을 만든다."""
    image = np.zeros((H, W), dtype=np.uint8)
    return viewer.build_figure(image, viewer.full_view(W, H), case_id="CXR-007", projection="PA", **kwargs)


def test_figure_axes_follow_view_with_y_reversed():
    """x축은 view 그대로, y축은 위가 0이 되게 뒤집힌다."""
    fig = viewer.build_figure(
        np.zeros((H, W), dtype=np.uint8), (100.0, 300.0, 200.0, 400.0), case_id="C", projection="PA"
    )
    assert tuple(fig.layout.xaxis.range) == (100.0, 300.0)
    assert tuple(fig.layout.yaxis.range) == (400.0, 200.0)
    assert fig.layout.dragmode == "select"
    assert fig.layout.selectdirection == "d"  # 거의 가로로 끌어도 축 전체 띠로 바뀌지 않게


def test_figure_corner_texts():
    """귀퉁이 정보: 케이스·방향, 크기·처리 상태, R, 교육용."""
    texts = [a.text for a in _fig(process_label="처리됨: CLAHE clip=2.0").layout.annotations]
    assert texts == ["CXR-007 / PA", "1024 × 1024<br>처리됨: CLAHE clip=2.0", "R", "교육용"]


def test_figure_corner_says_original_without_processing():
    """처리가 없으면 오른쪽 위에 '원본'이 나온다."""
    assert _fig().layout.annotations[1].text == "1024 × 1024<br>원본"


def test_figure_without_overlays_has_no_shapes():
    """겹침 표시를 주지 않으면 박스를 그리지 않는다."""
    assert len(_fig().layout.shapes) == 0


def test_figure_overlay_styles_and_edges():
    """정답은 초록 실선, AI는 주황 점선과 확신도 글자, ROI는 노랑 실선이고 칸 경계에 맞춰 그린다."""
    box = {"x": 180, "y": 420, "w": 200, "h": 260}
    fig = _fig(answer_boxes=[box], ai_boxes=[{**box, "conf": 0.716}], roi={"x": 10, "y": 20, "w": 30, "h": 40})
    answer, ai, roi = fig.layout.shapes
    assert (answer.x0, answer.y0, answer.x1, answer.y1) == (179.5, 419.5, 379.5, 679.5)
    assert (answer.line.color, answer.line.width, answer.line.dash) == ("#22C55E", 3, "solid")
    assert (ai.line.color, ai.line.dash) == ("#F97316", "dash")
    assert (roi.line.color, roi.line.dash) == ("#FACC15", "solid")
    assert "AI 0.72" in [a.text for a in fig.layout.annotations]


@pytest.mark.parametrize("conf, text", [(0.716, "AI 0.72"), (0.715, "AI 0.72"), (0.125, "AI 0.13"), (0.7, "AI 0.70")])
def test_ai_conf_rounds_half_up(conf, text):
    """AI 확신도는 0.5에서 올려 소수 둘째 자리로 쓴다 (05 3.2, 기본 round와 다름)."""
    assert viewer._conf_text(conf) == text


def test_figure_checked_zones_fill_cells():
    """내가 체크한 구역은 칸 전체를 파랑 0.35로 칠한다 (05 4장 경계, 06 5.5)."""
    rm, ll = _fig(checked_zones=["RM", "LL"]).layout.shapes
    assert (rm.x0, rm.x1, rm.y0, rm.y1) == (-0.5, 511.5, 1024 / 3 - 0.5, 2048 / 3 - 0.5)
    assert (ll.x0, ll.x1, ll.y0, ll.y1) == (511.5, 1023.5, 2048 / 3 - 0.5, 1023.5)
    assert (rm.fillcolor, rm.opacity, rm.line.width) == ("#3B82F6", 0.35, 0)


def test_figure_zone_grid_lines_and_names():
    """구역 경계선은 x = W/2, y = H/3, 2H/3 회색 점선이고 칸 이름 6개를 쓴다."""
    fig = _fig(zone_grid=True)
    v, h1, h2 = fig.layout.shapes
    assert (v.x0, v.x1, v.y0, v.y1) == (511.5, 511.5, -0.5, 1023.5)
    assert (h1.y0, h2.y0) == (1024 / 3 - 0.5, 2048 / 3 - 0.5)
    assert (h1.x0, h1.x1) == (-0.5, 1023.5)
    assert (v.line.color, v.line.width, v.line.dash) == ("#9CA3AF", 1, "dot")
    names = {a.text: a for a in fig.layout.annotations}
    assert all(code in names for code in config.ZONES)
    ru = names["RU"]  # 칸 왼쪽 아래에 써서 왼쪽 위 귀퉁이 정보와 겹치지 않는다
    assert (ru.x, ru.y, ru.yanchor) == (-0.5, 1024 / 3 - 0.5, "bottom")


def test_legend_shows_only_used_overlays():
    """범례는 지금 영상에 보이는 겹침 표시만 적는다 (06 4.9)."""
    box = {"x": 1, "y": 2, "w": 3, "h": 4}
    assert viewer._legend(None, None, None) == ""
    assert viewer._legend([], [], {}) == ""  # 정상 케이스(박스 없음)·ROI 안 그림
    both = viewer._legend([box], [{**box, "conf": 0.9}], None)
    assert "정답" in both and "AI" in both and "ROI" not in both
    assert "ROI" in viewer._legend(None, None, box)
    s04 = viewer._legend([], [], None, ["RM"], True)
    assert "내가 체크한 구역" in s04 and "구역 경계선" in s04
    assert "내가 체크한 구역" not in viewer._legend([], [], None, [], True)
