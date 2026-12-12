"""정답률 계산과 결과 표 줄 만들기 (계산·처리 규칙 6장, 화면 명세서 7.11).

Firestore·화면을 다루지 않는다. db 함수가 읽어 온 목록을 받아 계산만 한다.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable

from pacs.config import CANCELLED, LABEL_NAMES

# 분모가 0일 때 표시 (계산·처리 규칙 6.2)
NO_VALUE = "—"


# ---------------------------------------------------------------------------
# 세는 대상 고르기 (계산·처리 규칙 6.1)
# ---------------------------------------------------------------------------
def active_assignments(assignments: Iterable[dict]) -> list[dict]:
    """취소되지 않은 배정만 남긴다."""
    return [a for a in assignments if a.get("status") != CANCELLED]


def counted_attempts(attempts: Iterable[dict], assignments: Iterable[dict]) -> list[dict]:
    """취소되지 않은 배정의 첫 제출(attempt_no = 1)만 남긴다. 재풀이는 세지 않는다."""
    active_ids = {a["id"] for a in active_assignments(assignments)}
    return [t for t in attempts if t.get("attempt_no") == 1 and t.get("assignment_id") in active_ids]


# ---------------------------------------------------------------------------
# 정답률 (분자, 분모)
# ---------------------------------------------------------------------------
def label_counts(attempts: Iterable[dict]) -> tuple[int, int]:
    """판단 정답률의 (label_ok 가 참인 수, 제출 수)를 센다."""
    attempts = list(attempts)
    ok = sum(1 for t in attempts if (t.get("score") or {}).get("label_ok"))
    return ok, len(attempts)


def zone_counts(attempts: Iterable[dict]) -> tuple[int, int]:
    """구역 적중률의 (적중 칸 수의 합, 정답 칸 수의 합)을 센다. 정답 칸 = 적중 + 누락."""
    # 정답이 정상인 케이스는 정답 칸이 0개라 분모에 저절로 들어가지 않는다 (대상: 정답이 폐렴 의심인 케이스)
    hit = answer = 0
    for t in attempts:
        score = t.get("score") or {}
        hit += len(score.get("hit") or [])
        answer += len(score.get("hit") or []) + len(score.get("miss") or [])
    return hit, answer


def format_rate(num: int, den: int) -> str:
    """정답률을 "66.7% (2/3)" 로 쓴다. 퍼센트는 소수 첫째 자리에서 0.5 올림, 분모가 0이면 "—"."""
    if den == 0:
        return NO_VALUE
    percent = (Decimal(num) * 100 / Decimal(den)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{percent}% ({num}/{den})"


def count_mock(attempts: Iterable[dict]) -> int:
    """모의 판독 리포트(is_mock = 참) 수를 센다 (화면 명세서 4.6)."""
    return sum(1 for t in attempts if t.get("is_mock"))


# ---------------------------------------------------------------------------
# 결과 표 줄 (화면 명세서 7.11)
# ---------------------------------------------------------------------------
def student_rows(students: Iterable[dict], assignments: Iterable[dict], attempts: Iterable[dict]) -> list[dict]:
    """학생별 표 줄: 실습생, 진행(제출 수 / 배정 수, 취소 제외), 판단 정답률, 구역 적중률. 이름순."""
    assignments = list(assignments)
    counted = counted_attempts(attempts, assignments)
    rows = []
    for s in sorted(students, key=lambda s: (s.get("name") or "", s["id"])):
        mine = [t for t in counted if t.get("student_uid") == s["id"]]
        assigned = [a for a in active_assignments(assignments) if a.get("student_uid") == s["id"]]
        submitted = {t["assignment_id"] for t in mine}
        rows.append({
            "student": s.get("name") or s["id"],
            "progress": f"{len(submitted)} / {len(assigned)}",
            "label_rate": format_rate(*label_counts(mine)),
            "zone_rate": format_rate(*zone_counts(mine)),
        })
    return rows


def case_rows(answers: Iterable[dict], assignments: Iterable[dict], attempts: Iterable[dict]) -> list[dict]:
    """케이스별 표 줄: 케이스 ID, 정답 판단, 케이스별 정답률(맞힌 학생 수 / 제출한 학생 수). 케이스 ID순."""
    counted = counted_attempts(attempts, assignments)
    rows = []
    for answer in sorted(answers, key=lambda a: a["id"]):
        mine = [t for t in counted if t.get("case_id") == answer["id"]]
        rows.append({
            "case_id": answer["id"],
            "answer_label": LABEL_NAMES.get(answer.get("label"), answer.get("label") or ""),
            "case_rate": format_rate(*label_counts(mine)),
        })
    return rows
