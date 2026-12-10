"""판독 리포트 생성. 제출할 때 draft 와 정답으로 attempts 에 저장할 값을 만든다 (05 10.2)."""
from __future__ import annotations

from typing import Optional

import numpy as np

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
