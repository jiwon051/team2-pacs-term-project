"""판독 리포트 저장 값과 표시 글자."""
from __future__ import annotations

from typing import Optional

import numpy as np

from pacs.config import AI_DONE, LABEL_NAMES, LABEL_PNEUMONIA, ZONE_NAMES
from pacs.grading import grade, sort_zones
from pacs.processing import apply_processing
from pacs.roi import roi_stats


def make_roi_stats(view_image: np.ndarray, draft: dict) -> dict:
    """ROI를 그릴 때 보이던 영상에서 ROI 통계를 다시 잰다. ROI가 없으면 빈 값."""
    roi = draft.get("roi")
    if not roi:
        return {}
    source = draft.get("roi_source")
    image = apply_processing(view_image, source["algorithm"], source["params"]) if source else view_image
    return roi_stats(image, roi)


def make_attempt(assignment: dict, draft: dict, answer: dict, stats: Optional[dict]) -> dict:
    """draft 와 정답으로 판독 리포트 내용을 만든다. 제출 시각은 저장할 때 넣는다."""
    label = draft.get("label")
    zones = sort_zones(draft.get("zones") or [])
    roi = draft.get("roi") or {}
    return {
        "assignment_id": assignment["id"],
        "case_id": assignment["case_id"],
        "student_uid": assignment["student_uid"],
        "attempt_no": 1,
        "label": label,
        "zones": zones,
        "memo": draft.get("memo") or "",
        "processing": list(draft.get("processing") or []),
        "roi": roi,
        "roi_source": (draft.get("roi_source") or {}) if roi else {},
        "roi_stats": stats or {},
        "score": grade(label, zones, answer.get("label"), answer.get("zones")),
        "is_mock": False,
    }


# 리포트 화면 글자 (06 10.2)
NO_VALUE = "—"
AI_NONE = "AI 결과 없음"


def _mark(ok: bool) -> str:
    """○ 또는 ×."""
    return "○" if ok else "×"


def zone_names(zones) -> str:
    """구역 이름. 예: 우중, 좌중"""
    return ", ".join(ZONE_NAMES[z] for z in sort_zones(zones or [])) or NO_VALUE


def score_text(score: dict) -> str:
    """채점 결과 한 줄."""
    return (f"판단 {_mark(score['label_ok'])} · 적중 {len(score['hit'])} · 누락 {len(score['miss'])}"
            f" · 과잉 {len(score['over'])} · 완전 정답 {_mark(score['perfect'])}")


def score_zones_text(score: dict) -> str:
    """적중·누락·과잉 구역. 예: 적중 우중 · 누락 좌중"""
    parts = [f"{name} {zone_names(score[key])}" for key, name in (("hit", "적중"), ("miss", "누락"), ("over", "과잉"))
             if score[key]]
    return " · ".join(parts)


def ai_summary(ai: Optional[dict]) -> str:
    """AI 판단과 최고 확신도."""
    if not ai or ai.get("status") != AI_DONE:
        return AI_NONE
    label = LABEL_NAMES.get(ai.get("ai_label"), NO_VALUE)
    confs = [b["conf"] for b in ai.get("boxes", []) if b["conf"] >= ai.get("threshold", 0)]
    if ai.get("ai_label") == LABEL_PNEUMONIA and confs:
        return f"{label} (확신도 {max(confs):.2f})"
    return label


def compare_rows(attempt: dict, ai: Optional[dict], answer: Optional[dict]) -> list[dict]:
    """비교 표 줄."""
    ai_ok = bool(ai) and ai.get("status") == AI_DONE
    answer = answer or {}
    return [
        {"": "판단", "내 판독": LABEL_NAMES.get(attempt.get("label"), NO_VALUE), "AI 판독 (참고)": ai_summary(ai),
         "정답": LABEL_NAMES.get(answer.get("label"), NO_VALUE)},
        {"": "구역", "내 판독": zone_names(attempt.get("zones")),
         "AI 판독 (참고)": zone_names(ai.get("zones")) if ai_ok else NO_VALUE,
         "정답": zone_names(answer.get("zones"))},
        {"": "해설", "내 판독": NO_VALUE, "AI 판독 (참고)": NO_VALUE, "정답": answer.get("explanation") or NO_VALUE},
    ]
