"""AI 임계값 실험 (계산·처리 규칙 12.1).

저장된 ai_results.boxes(확신도 0.1 이상 전부)와 RSNA 원본 라벨(cases30.csv)로
임계값마다 민감도·특이도·구역 적중률·지울 칸 수를 계산해 표로 출력한다. 추론은 다시 하지 않는다.

실행 (저장소 맨 위에서)
    python scripts/threshold_experiment.py /home/ubuntu/pacs_demo              표만 출력
    python scripts/threshold_experiment.py /home/ubuntu/pacs_demo --apply 0.3  저장된 결과를 0.3으로 다시 계산
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pacs import db  # noqa: E402
from pacs.ai_model import apply_threshold  # noqa: E402
from pacs.config import (  # noqa: E402
    AI_DONE,
    AI_THRESHOLD,
    CSV_H,
    CSV_PATIENT_ID,
    CSV_W,
    CSV_X,
    CSV_Y,
    DEMO_CSV,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    ROLE_INSTRUCTOR,
    THRESHOLD_CANDIDATES,
)
from pacs.grading import boxes_zones  # noqa: E402

# 데이터 함수를 부를 때 쓰는 사용자. 거절 기록에 스크립트 이름이 남는다
SCRIPT_USER = {"uid": "threshold_experiment", "role": ROLE_INSTRUCTOR}


def load_truth(csv_path: Path) -> dict[str, list[dict]]:
    """cases30.csv 를 읽어 {patientId: 정답 박스 목록} 으로 만든다. 박스 칸이 빈 줄은 정상(빈 목록)."""
    truth: dict[str, list[dict]] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            boxes = truth.setdefault(row[CSV_PATIENT_ID].strip(), [])
            if (row.get(CSV_X) or "").strip():
                boxes.append({
                    "x": float(row[CSV_X]), "y": float(row[CSV_Y]),
                    "w": float(row[CSV_W]), "h": float(row[CSV_H]),
                })
    return truth


def case_row(ai_boxes: list[dict], truth_boxes: list[dict], width: float, height: float, threshold: float) -> dict:
    """케이스 하나의 정답 판단·구역과, 임계값을 적용한 AI 판단·구역을 만든다."""
    ai = apply_threshold(ai_boxes, width, height, threshold)
    return {
        "truth_label": LABEL_PNEUMONIA if truth_boxes else LABEL_NORMAL,
        "truth_zones": boxes_zones(truth_boxes, width, height),
        "ai_label": ai["ai_label"],
        "ai_zones": ai["zones"],
    }


def _ratio(num: int, den: int) -> Optional[float]:
    """나눗셈 결과. 분모가 0이면 None."""
    return num / den if den else None


def summarize(rows: list[dict], threshold: float) -> dict:
    """한 임계값의 ① 민감도 ② 특이도 ③ 구역 적중률 ④ 지울 칸 수(케이스 평균)를 계산한다."""
    pos = [r for r in rows if r["truth_label"] == LABEL_PNEUMONIA]
    neg = [r for r in rows if r["truth_label"] == LABEL_NORMAL]
    tp = sum(r["ai_label"] == LABEL_PNEUMONIA for r in pos)
    tn = sum(r["ai_label"] == LABEL_NORMAL for r in neg)
    hit = sum(len(set(r["ai_zones"]) & set(r["truth_zones"])) for r in pos)
    truth_cells = sum(len(r["truth_zones"]) for r in pos)
    extra = sum(len(set(r["ai_zones"]) - set(r["truth_zones"])) for r in rows)
    return {
        "threshold": threshold,
        "n_pneumonia": len(pos),
        "n_normal": len(neg),
        "tp": tp,
        "tn": tn,
        "hit": hit,
        "truth_cells": truth_cells,
        "extra": extra,
        "sensitivity": _ratio(tp, len(pos)),
        "specificity": _ratio(tn, len(neg)),
        "zone_hit": _ratio(hit, truth_cells),
        "extra_zones": _ratio(extra, len(rows)),
    }


def run_experiment(results: list[dict], truth: dict[str, list[dict]],
                   thresholds=THRESHOLD_CANDIDATES) -> tuple[list[dict], list[str]]:
    """성공한 결과 중 정답이 있는 케이스로 임계값마다 요약하고, 빠진 케이스 ID도 함께 돌려준다."""
    usable = [r for r in results if r.get("status") == AI_DONE and r.get("source_id") in truth]
    used_ids = {r["case_id"] for r in usable}
    skipped = [r["case_id"] for r in results if r["case_id"] not in used_ids]
    table = []
    for t in thresholds:
        rows = [case_row(r["boxes"], truth[r["source_id"]], r["width"], r["height"], t) for r in usable]
        table.append(summarize(rows, t))
    return table, skipped


def pick_threshold(table: list[dict]) -> float:
    """① + ② 가 가장 큰 임계값을 고른다. 같으면 ③ 이 큰 쪽, 그래도 같으면 높은 임계값."""
    def key(row):
        """비교 순서대로 값을 묶는다. 소수 오차로 동률이 갈리지 않게 반올림한다."""
        total = (row["sensitivity"] or 0) + (row["specificity"] or 0)
        return round(total, 9), round(row["zone_hit"] or 0, 9), row["threshold"]

    return max(table, key=key)["threshold"]


def _pct(value: Optional[float], num: int, den: int) -> str:
    """비율을 "86.7% (13/15)" 처럼 쓴다. 분모가 0이면 "—"."""
    return "—" if value is None else f"{value * 100:.1f}% ({num}/{den})"


def format_table(table: list[dict]) -> str:
    """결과 표를 글자로 만든다."""
    lines = ["임계값 | ① 민감도 | ② 특이도 | ③ 구역 적중률 | ④ 지울 칸 수"]
    for r in table:
        extra = "—" if r["extra_zones"] is None else f"{r['extra_zones']:.2f}"
        lines.append(" | ".join([
            f"{r['threshold']:.1f}",
            _pct(r["sensitivity"], r["tp"], r["n_pneumonia"]),
            _pct(r["specificity"], r["tn"], r["n_normal"]),
            _pct(r["zone_hit"], r["hit"], r["truth_cells"]),
            extra,
        ]))
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    """표를 출력하고 고른 임계값을 알려 준다. --apply 를 주면 저장된 결과를 그 값으로 다시 계산한다."""
    parser = argparse.ArgumentParser(description="AI 임계값 실험 (계산·처리 규칙 12.1)")
    parser.add_argument("demo_dir", type=Path, help=f"{DEMO_CSV} 가 있는 원본 폴더")
    parser.add_argument("--apply", type=float, choices=THRESHOLD_CANDIDATES,
                        help="저장된 ai_results 를 이 임계값으로 다시 계산한다")
    args = parser.parse_args(argv)

    if args.apply is not None:
        count = db.recalc_ai_threshold(SCRIPT_USER, args.apply)
        print(f"임계값 {args.apply} 로 AI 결과 {count}개를 다시 계산했습니다.")
        if args.apply != AI_THRESHOLD:
            print(f"pacs/config.py 의 AI_THRESHOLD({AI_THRESHOLD})도 {args.apply} 로 바꿔야 합니다.")
        return 0

    truth = load_truth(args.demo_dir / DEMO_CSV)
    table, skipped = run_experiment(db.list_ai_results_for_experiment(SCRIPT_USER), truth)
    first = table[0]
    print(f"케이스: 폐렴 의심 {first['n_pneumonia']} · 정상 {first['n_normal']}")
    if skipped:
        print(f"제외 (실패했거나 {DEMO_CSV} 에 없음): {', '.join(skipped)}")
    print(format_table(table))
    print(f"고른 임계값: {pick_threshold(table)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
