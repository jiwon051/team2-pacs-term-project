# 05 계산·처리 규칙 17장 예시 표 (구역 판정·채점)
import pytest

from pacs.grading import box_zones, boxes_zones, grade, sort_zones, zone_ratios


def box(x, y, w, h):
    return {"x": x, "y": y, "w": w, "h": h}


# 구역 판정
def test_zone_inside_one_cell():
    assert box_zones(box(180, 420, 200, 260), 1024, 1024) == ["RM"]
    assert zone_ratios(box(180, 420, 200, 260), 1024, 1024)["RM"] == pytest.approx(1.0)


def test_zone_boundary_two_cells():
    r = zone_ratios(box(100, 200, 200, 283), 1024, 1024)
    assert r["RU"] == pytest.approx(0.4994, abs=1e-4)
    assert r["RM"] == pytest.approx(0.5006, abs=1e-4)
    assert box_zones(box(100, 200, 200, 283), 1024, 1024) == ["RU", "RM"]


def test_zone_512_image():
    assert box_zones(box(90, 210, 100, 130), 512, 512) == ["RM"]


def test_zone_min_ratio():
    r = zone_ratios(box(180, 250, 200, 400), 1024, 1024)
    assert r["RU"] == pytest.approx(0.2283, abs=1e-4)
    assert r["RM"] == pytest.approx(0.7717, abs=1e-4)
    assert box_zones(box(180, 250, 200, 400), 1024, 1024) == ["RM"]


def test_zone_below_min_ratio_tie():
    r = zone_ratios(box(412, 100, 200, 800), 1024, 1024)
    assert all(v < 0.25 for v in r.values())
    assert r["RM"] == pytest.approx(0.2133, abs=1e-4)
    assert r["LM"] == pytest.approx(0.2133, abs=1e-4)
    assert box_zones(box(412, 100, 200, 800), 1024, 1024) == ["RM"]


def test_multiple_boxes_and_empty():
    boxes = [box(180, 420, 200, 260), box(700, 800, 100, 100), box(150, 450, 50, 50)]
    assert boxes_zones(boxes, 1024, 1024) == ["RM", "LL"]
    assert boxes_zones([], 1024, 1024) == []


def test_sort_zones_order():
    assert sort_zones(["LL", "RU", "LL", "RM"]) == ["RU", "RM", "LL"]


# 채점
def test_grade_wrong_zones():
    s = grade("pneumonia", ["RL", "LL"], "pneumonia", ["RM", "LM"])
    assert s == {
        "label_ok": True,
        "hit": [],
        "miss": ["RM", "LM"],
        "over": ["RL", "LL"],
        "perfect": False,
    }


def test_grade_normal_image_with_checked_zone():
    s = grade("normal", ["RU"], "normal", [])
    assert s["label_ok"] is True
    assert s["over"] == ["RU"]
    assert s["perfect"] is False


def test_grade_perfect():
    s = grade("pneumonia", ["LM", "RM"], "pneumonia", ["RM", "LM"])
    assert s["hit"] == ["RM", "LM"]
    assert s["perfect"] is True
