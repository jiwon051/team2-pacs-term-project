"""AI 검출 모델: 내려받기·SHA-256 확인·불러오기·추론·좌표 변환·임계값·정답 입력칸 변환 (계산·처리 규칙 11~14장).

모델은 YOLOv8s RSNA Pneumonia (Hugging Face) 공개 사전학습 모델을 그대로 쓴다.
AI 결과는 지도자의 정답 입력을 돕는 초안이며, 최종 정답은 지도자가 확정한다.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st

from pacs import config
from pacs.config import (
    AI_DONE,
    AI_FAILED,
    AI_INPUT_SIZE,
    AI_MIN_CONF,
    AI_THRESHOLD,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    MODEL_FILE,
    MODEL_NAME,
    MODEL_REPO,
    MODEL_REVISION,
    MODEL_SHA256,
    MODELS_DIR,
    TORCH_THREADS,
)
from pacs.grading import boxes_zones
from pacs.roi import round_half_up

logger = logging.getLogger("pacs.ai_model")

# 실패 이유 
ERR_NO_MODEL = "모델 파일이 없음"
ERR_SHA_MISMATCH = "모델 파일 SHA-256이 MODEL_SHA256 과 다름"
ERR_LOAD = "모델을 불러오지 못함"
ERR_IMAGE = "영상을 읽지 못함"
ERR_INFERENCE = "추론 중 오류"

# 정답 박스 표의 출처 (계산·처리 규칙 13.4, 화면 명세서 S-08)
SOURCE_AI = "AI {n}"
SOURCE_ADDED = "추가"

# ai_results.version 에 저장하는 고정 커밋 앞 7자리
MODEL_VERSION = MODEL_REVISION[:7]

# 캐시된 모델 하나를 모든 세션이 같이 쓰므로 추론은 한 번에 하나씩 한다
_predict_lock = threading.Lock()


class ModelError(Exception):
    """모델 파일을 쓸 수 없을 때 실패 이유(14장)를 담아 던진다."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------
# 좌표 변환 (계산·처리 규칙 3.3)
# ---------------------------------------------------------------------------
def center_to_corner(cx: float, cy: float, w: float, h: float) -> dict:
    """YOLO 중심 기준 박스를 왼쪽 위 기준 {x, y, w, h}로 바꾼다 (소수 그대로)."""
    return {"x": cx - w / 2, "y": cy - h / 2, "w": w, "h": h}


# ---------------------------------------------------------------------------
# 모델 파일 (프로젝트 규칙서 6.3)
# ---------------------------------------------------------------------------
def model_path() -> Path:
    """모델 파일 위치 PACS_DATA_DIR/models/pytorch_yolov8_model.pt 를 돌려준다."""
    return config.PACS_DATA_DIR / MODELS_DIR / MODEL_FILE


def file_sha256(path: Path) -> str:
    """파일의 SHA-256 값을 16진수 문자열로 계산한다."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_sha256(path: Path) -> None:
    """모델 파일 SHA-256이 MODEL_SHA256 과 다르거나 파일을 읽지 못하면 ModelError를 던진다."""
    try:
        actual = file_sha256(path)
    except OSError as e:
        logger.error("ai_model.check_sha256 모델 파일 읽기 실패 path=%s: %s", path, type(e).__name__)
        raise ModelError(ERR_LOAD) from e
    if actual != MODEL_SHA256:
        logger.error("ai_model.check_sha256 SHA-256 불일치 path=%s actual=%s", path, actual)
        raise ModelError(ERR_SHA_MISMATCH)


def download_model() -> Path:
    """고정 커밋의 모델 파일을 Hugging Face에서 models/ 로 내려받고 SHA-256을 확인한다."""
    from huggingface_hub import hf_hub_download

    target = model_path()
    try:
        downloaded = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILE,
            revision=MODEL_REVISION,
            local_dir=target.parent,
        )
    except Exception as e:  # 네트워크·저장소 오류 모두 "모델 파일이 없음"으로 처리
        logger.error("ai_model.download_model 내려받기 실패: %s", type(e).__name__)
        raise ModelError(ERR_NO_MODEL) from e
    path = Path(downloaded)
    check_sha256(path)
    logger.info("ai_model.download_model 내려받기 완료 path=%s", path)
    return path


def open_model():
    """모델 파일을 확인(없으면 내려받기, SHA-256 비교)하고 YOLO 모델을 불러온다."""
    path = model_path()
    if not path.exists():
        path = download_model()
    check_sha256(path)  # 불러오기 직전에 한 번 더 확인
    try:
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(TORCH_THREADS)
        model = YOLO(str(path))
    except Exception as e:
        logger.error("ai_model.open_model 모델 불러오기 실패: %s", type(e).__name__)
        raise ModelError(ERR_LOAD) from e
    logger.info("ai_model.open_model 모델 불러오기 완료 version=%s", MODEL_VERSION)
    return model


@st.cache_resource
def load_model():
    """앱이 켜질 때 한 번만 모델을 불러와 재사용한다 (실패는 캐시하지 않음, N-07)."""
    return open_model()


@st.cache_resource(show_spinner=False)
def warm_up_model() -> bool:
    """앱이 켜진 뒤 처음 한 번 모델을 내려받고 불러온다. 실패해도 앱은 계속 쓰고 기록만 남긴다."""
    # 실패해도 다시 시도하지 않는다. 케이스 등록 때 run_inference 가 load_model 로 다시 시도한다.
    try:
        load_model()
    except ModelError as e:
        logger.error("ai_model.warm_up_model 실패: %s", e.reason)
        return False
    return True


# ---------------------------------------------------------------------------
# 임계값·판단 (계산·처리 규칙 12장)
# ---------------------------------------------------------------------------
def boxes_over_threshold(boxes: list[dict], threshold: float) -> list[dict]:
    """확신도가 임계값 이상인 박스만 고른다."""
    return [b for b in boxes if b["conf"] >= threshold]


def apply_threshold(boxes: list[dict], width: float, height: float, threshold: float) -> dict:
    """임계값 이상 박스로 zones·ai_label 을 계산해 {threshold, zones, ai_label} 로 돌려준다."""
    kept = boxes_over_threshold(boxes, threshold)
    return {
        "threshold": threshold,
        "zones": boxes_zones(kept, width, height),
        "ai_label": LABEL_PNEUMONIA if kept else LABEL_NORMAL,
    }


# ---------------------------------------------------------------------------
# 추론 (계산·처리 규칙 11.2, 14장)
# ---------------------------------------------------------------------------
def _base_result(threshold: float) -> dict:
    """ai_results 문서의 실행 정보 필드를 채운 기본 결과를 만든다."""
    return {
        "model": MODEL_NAME,
        "version": MODEL_VERSION,
        "source": MODEL_REPO,
        "input_size": AI_INPUT_SIZE,
        "threshold": threshold,
        "boxes": [],
        "zones": [],
        "ai_label": LABEL_NORMAL,
        "status": AI_DONE,
        "error": "",
        "inference_ms": 0,
        "run_at": datetime.now(timezone.utc),
    }


def _failed(result: dict, reason: str) -> dict:
    """결과를 실패(status=failed, error=이유, boxes=[])로 바꾼다."""
    result.update(status=AI_FAILED, error=reason, boxes=[], zones=[], ai_label=LABEL_NORMAL)
    return result


def _is_view_image(image) -> bool:
    """보기용 영상(8비트 흑백 2차원 배열)인지 확인한다."""
    return (
        isinstance(image, np.ndarray)
        and image.ndim == 2
        and image.dtype == np.uint8
        and image.size > 0
    )


def _predict(model, image: np.ndarray) -> list[dict]:
    """모델로 추론해 왼쪽 위 기준 {x, y, w, h, conf} 박스 목록을 만든다 (확신도 0.1 이상 전부)."""
    import cv2

    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    with _predict_lock:
        results = model.predict(bgr, conf=AI_MIN_CONF, imgsz=AI_INPUT_SIZE, verbose=False)
    boxes = []
    for r in results:
        xywh = r.boxes.xywh.tolist()
        confs = r.boxes.conf.tolist()
        for (cx, cy, w, h), conf in zip(xywh, confs):
            box = center_to_corner(float(cx), float(cy), float(w), float(h))
            box["conf"] = float(conf)
            boxes.append(box)
    return boxes


def run_inference(image: np.ndarray, case_id: str = "", threshold: float = AI_THRESHOLD) -> dict:
    """보기용 영상으로 AI 검출을 1번 실행하고 ai_results 필드 dict를 돌려준다 (실패도 dict로)."""
    result = _base_result(threshold)
    try:
        model = load_model()
    except ModelError as e:
        logger.error("ai_model.run_inference case=%s 실패: %s", case_id, e.reason)
        return _failed(result, e.reason)

    if not _is_view_image(image):
        logger.error("ai_model.run_inference case=%s 실패: 영상 형식 오류 %s", case_id, type(image).__name__)
        return _failed(result, ERR_IMAGE)

    start = time.perf_counter()
    try:
        boxes = _predict(model, image)
    except Exception as e:
        logger.error("ai_model.run_inference case=%s 추론 오류: %s", case_id, type(e).__name__)
        return _failed(result, ERR_INFERENCE)
    elapsed_ms = round_half_up((time.perf_counter() - start) * 1000)

    height, width = image.shape
    result.update(boxes=boxes, inference_ms=elapsed_ms)
    result.update(apply_threshold(boxes, width, height, threshold))
    logger.info(
        "ai_model.run_inference case=%s 완료 boxes=%d label=%s ms=%d",
        case_id, len(boxes), result["ai_label"], elapsed_ms,
    )
    return result


# ---------------------------------------------------------------------------
# AI 결과 → 정답 입력칸 (계산·처리 규칙 13장)
# ---------------------------------------------------------------------------
def draft_from_ai(ai_result: Optional[dict]) -> Optional[dict]:
    """[AI 초안 불러오기]: 저장된 임계값 이상 박스를 정수 줄로, 판단은 저장된 ai_label 로 만든다. 초안이 없으면 None."""
    if not ai_result or ai_result.get("status") != AI_DONE:
        return None
    kept = boxes_over_threshold(ai_result.get("boxes", []), ai_result["threshold"])
    rows = []
    for n, b in enumerate(kept, start=1):
        rows.append({
            "x": round_half_up(b["x"]),
            "y": round_half_up(b["y"]),
            "w": round_half_up(b["w"]),
            "h": round_half_up(b["h"]),
            "source": SOURCE_AI.format(n=n),
        })
    return {"label": ai_result["ai_label"], "boxes": rows}


def _is_blank(value) -> bool:
    """표의 빈칸(None, 빈 문자열, NaN)인지 확인한다."""
    if value is None or value == "":
        return True
    return isinstance(value, float) and math.isnan(value)


def fill_added_source(rows: list[dict]) -> list[dict]:
    """출처가 빈 줄(표에서 직접 추가한 줄)의 출처를 "추가"로 채운다 (13.4)."""
    return [{**r, "source": SOURCE_ADDED if _is_blank(r.get("source")) else r["source"]} for r in rows]


def _as_int(value) -> Optional[int]:
    """칸 값을 0.5 올림 정수로 바꾼다. 빈칸이거나 숫자가 아니면 None."""
    if _is_blank(value):
        return None
    try:
        return round_half_up(float(value))
    except (TypeError, ValueError):
        return None


def _same_box(a: dict, b: dict) -> bool:
    """두 박스의 x·y·w·h 가 정수로 같은지 비교한다 (빈칸이 있으면 다른 박스)."""
    for k in ("x", "y", "w", "h"):
        va, vb = _as_int(a.get(k)), _as_int(b.get(k))
        if va is None or vb is None or va != vb:
            return False
    return True


def count_edited_boxes(draft_rows: list[dict], final_rows: list[dict], label: str, draft_used: bool) -> int:
    """고친 박스 수(ai_boxes_edited) = 수정 + 삭제 + 추가 (계산·처리 규칙 13.4)."""
    if not draft_used:
        return 0
    if label == LABEL_NORMAL:
        final_rows = []  # 정상이면 저장 박스가 빈 목록이므로 초안 박스는 모두 삭제
    draft_sources = {d["source"] for d in draft_rows}
    final_by_source = {
        r["source"]: r for r in final_rows
        if not _is_blank(r.get("source")) and r["source"] in draft_sources
    }

    edited = 0
    for d in draft_rows:
        kept = final_by_source.get(d["source"])
        if kept is None or not _same_box(d, kept):
            edited += 1  # 삭제 또는 수정
    added = [r for r in final_rows if _is_blank(r.get("source")) or r["source"] not in draft_sources]
    return edited + len(added)  # 추가 (출처 "추가"·빈 줄)
