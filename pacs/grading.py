# 구역 판정과 채점 (05 계산·처리 규칙 4·5장)
from __future__ import annotations

from pacs.config import ZONE_MIN_RATIO, ZONES


def sort_zones(zones) -> list[str]:
    # 중복을 없애고 RU, RM, RL, LU, LM, LL 순서로 정렬
    found = set(zones)
    return [z for z in ZONES if z in found]


def zone_cells(width: float, height: float) -> dict[str, tuple[float, float, float, float]]:
    # 칸마다 (x 시작, x 끝, y 시작, y 끝). 경계는 소수 그대로 쓴다
    mx = width / 2
    y1, y2 = height / 3, 2 * height / 3
    return {
        "RU": (0, mx, 0, y1),
        "RM": (0, mx, y1, y2),
        "RL": (0, mx, y2, height),
        "LU": (mx, width, 0, y1),
        "LM": (mx, width, y1, y2),
        "LL": (mx, width, y2, height),
    }


def zone_ratios(box: dict, width: float, height: float) -> dict[str, float]:
    # 칸과 겹친 넓이 ÷ 박스 넓이
    bx0, by0 = box["x"], box["y"]
    bx1, by1 = bx0 + box["w"], by0 + box["h"]
    area = box["w"] * box["h"]
    ratios = {}
    for zone, (cx0, cx1, cy0, cy1) in zone_cells(width, height).items():
        ox = max(0.0, min(bx1, cx1) - max(bx0, cx0))
        oy = max(0.0, min(by1, cy1) - max(by0, cy0))
        ratios[zone] = (ox * oy) / area if area > 0 else 0.0
    return ratios


def box_zones(box: dict, width: float, height: float) -> list[str]:
    # 0.25 이상인 칸 전부. 없으면 가장 넓은 칸 1개 (동률이면 ZONES 순서가 앞선 칸)
    ratios = zone_ratios(box, width, height)
    zones = [z for z in ZONES if ratios[z] >= ZONE_MIN_RATIO]
    if zones:
        return zones
    best = max(ZONES, key=lambda z: (ratios[z], -ZONES.index(z)))
    return [best]


def boxes_zones(boxes: list[dict], width: float, height: float) -> list[str]:
    # 여러 박스의 구역을 합친다. 박스가 없으면(정상) 빈 목록
    zones = []
    for box in boxes or []:
        zones.extend(box_zones(box, width, height))
    return sort_zones(zones)


def grade(student_label: str, student_zones, answer_label: str, answer_zones) -> dict:
    # 제출 순간 한 번 계산해 attempts.score 에 저장한다
    student = set(student_zones or [])
    answer = set(answer_zones or [])
    label_ok = student_label == answer_label
    hit = sort_zones(student & answer)
    miss = sort_zones(answer - student)
    over = sort_zones(student - answer)
    return {
        "label_ok": label_ok,
        "hit": hit,
        "miss": miss,
        "over": over,
        "perfect": label_ok and not miss and not over,
    }
