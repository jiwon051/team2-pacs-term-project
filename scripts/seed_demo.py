"""시연 데이터 준비 (R-26, 데이터 명세서 11장).

계정·역할, 케이스, 배정, 모의 판독 리포트를 등록한다. JCloud 서버에서 한 번만 실행한다.
1단계: 계정·users 를 만들고 케이스 나누기·배정 계획을 출력한다.
2단계: 케이스 등록·정답, 배정, 모의 판독 리포트·피드백, 판독 중 임시 저장을 앱과 같은 데이터 함수로 넣는다.
다시 실행하려면 02 11장대로 users 를 뺀 컬렉션과 서버 영상 폴더를 비운다.

실행 (저장소 맨 위에서)
    python scripts/seed_demo.py /home/ubuntu/pacs_demo

원본 폴더에는 cases30.csv 와 {patientId}.dcm 파일들(하위 폴더도 찾음)이 있어야 한다.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pacs import auth, db, storage  # noqa: E402
from pacs.config import (  # noqa: E402
    ASSIGNED,
    DEMO_CSV,
    FEEDBACK_DONE,
    GRADED,
    IN_REVIEW,
    LABEL_NORMAL,
    LABEL_PNEUMONIA,
    ROLE_INSTRUCTOR,
    ROLE_STUDENT,
    SEED_ASSIGNED_PER_STUDENT,
    SEED_FEEDBACK_PER_STUDENT,
    SEED_GRADED_PER_STUDENT,
    SEED_IN_REVIEW_PER_STUDENT,
    SEED_INSTRUCTOR,
    SEED_MOCK_ACCURACY,
    SEED_PENDING_PER_LABEL,
    SEED_RANDOM_SEED,
    SEED_READY_COUNT,
    SEED_STUDENTS,
    SEED_UPLOAD_PER_LABEL,
    TEST_PASSWORD,
    ZONES,
)
from pacs.dicom_io import DicomValidationError  # noqa: E402
from scripts.threshold_experiment import load_truth  # noqa: E402

# 케이스 나누기·배정 계획 묶음 이름 (스크립트 안에서만 쓰는 키. 상태 코드가 아니다)
READY = "group_ready"            # 접수가 될 케이스 (정답을 넣는다)
PENDING = "group_pending_answer"  # 정답 대기로 둘 케이스 (등록만 한다)
UPLOAD = "group_upload"          # 시연 중 업로드용 (등록하지 않는다)
UNASSIGNED = "group_unassigned"  # 배정하지 않는 케이스

# 모의 답안·피드백 문구
MOCK_MEMOS = {
    LABEL_NORMAL: "뚜렷한 음영 증가가 보이지 않음.",
    LABEL_PNEUMONIA: "폐야에 국소적인 음영 증가가 보임.",
}
IN_REVIEW_MEMO = "판독 중. 좌우 폐야 비교 필요."
FEEDBACK_CORRECT = "판단과 구역이 모두 정확합니다. 지금처럼 좌우 폐야를 비교하며 보세요."
FEEDBACK_WRONG = "정답 박스와 비교해 음영이 있는 위치를 다시 확인해 보세요."
MSG_ALREADY_SEEDED = "이미 시드한 데이터가 있습니다. 02 11장대로 초기화한 뒤 다시 실행하세요."
DUPLICATE_CODE = "duplicate_file"  # register_case 가 같은 영상을 거절할 때의 코드


class AlreadySeeded(Exception):
    """초기화하지 않고 시드를 다시 실행했을 때 멈추는 예외."""


def split_cases(truth: dict[str, list[dict]]) -> dict[str, list[str]]:
    """CSV 순서의 케이스를 접수·정답 대기·시연 중 업로드로 나눈다. 판단마다 맨 뒤를 업로드, 그 앞을 정답 대기로 둔다."""
    by_label = {
        LABEL_PNEUMONIA: [pid for pid, boxes in truth.items() if boxes],
        LABEL_NORMAL: [pid for pid, boxes in truth.items() if not boxes],
    }
    upload, pending = [], []
    for ids in by_label.values():
        if len(ids) < SEED_UPLOAD_PER_LABEL + SEED_PENDING_PER_LABEL:
            raise ValueError("판단마다 정답 대기·업로드에 쓸 케이스가 모자랍니다.")
        cut = len(ids) - SEED_UPLOAD_PER_LABEL
        upload += ids[cut:]
        pending += ids[cut - SEED_PENDING_PER_LABEL:cut]
    excluded = set(upload) | set(pending)
    ready = [pid for pid in truth if pid not in excluded]
    if len(ready) != SEED_READY_COUNT:
        raise ValueError(f"접수 케이스가 {len(ready)}개입니다. {SEED_READY_COUNT}개여야 합니다.")
    return {READY: ready, PENDING: pending, UPLOAD: upload}


def plan_assignments(ready: list[str], n_students: int) -> list[dict[str, list[str]]]:
    """실습생마다 접수 케이스를 돌려 가며 피드백 완료·채점 완료·배정·판독 중·배정 안 함으로 나눈다."""
    counts = (
        (FEEDBACK_DONE, SEED_FEEDBACK_PER_STUDENT),
        (GRADED, SEED_GRADED_PER_STUDENT),
        (ASSIGNED, SEED_ASSIGNED_PER_STUDENT),
        (IN_REVIEW, SEED_IN_REVIEW_PER_STUDENT),
    )
    if sum(n for _, n in counts) > len(ready):
        raise ValueError("실습생 한 명에게 나눌 케이스가 접수 케이스보다 많습니다.")
    plans = []
    for i in range(n_students):
        # 실습생마다 시작 위치를 옮겨서 케이스마다 푼 학생 수가 고르게 나오게 한다
        shift = i * len(ready) // n_students
        order = ready[shift:] + ready[:shift]
        plan, start = {}, 0
        for status, n in counts:
            plan[status] = order[start:start + n]
            start += n
        plan[UNASSIGNED] = order[start:]
        plans.append(plan)
    return plans


def mock_answer(rng: random.Random, truth_label: str, truth_zones: list[str], accuracy: float) -> dict:
    """정답을 accuracy 확률로 맞히는 모의 답안(label·zones·memo)을 만든다. 틀릴 때는 판단 또는 구역을 틀린다."""
    if rng.random() < accuracy:
        label, zones = truth_label, list(truth_zones)
    elif truth_label == LABEL_PNEUMONIA and 0 < len(truth_zones) < len(ZONES) and rng.choice((True, False)):
        # 판단은 맞히고 구역을 다른 칸 하나로 고른다
        label, zones = LABEL_PNEUMONIA, [rng.choice([z for z in ZONES if z not in truth_zones])]
    elif truth_label == LABEL_PNEUMONIA:
        label, zones = LABEL_NORMAL, []
    else:
        label, zones = LABEL_PNEUMONIA, [rng.choice(ZONES)]
    return {"label": label, "zones": zones, "memo": MOCK_MEMOS[label]}


def feedback_comment(answer: dict, truth_label: str, truth_zones: list[str]) -> str:
    """모의 답안이 판단·구역 모두 맞았으면 칭찬, 아니면 다시 보라는 피드백 코멘트를 고른다."""
    correct = answer["label"] == truth_label and set(answer["zones"]) == set(truth_zones)
    return FEEDBACK_CORRECT if correct else FEEDBACK_WRONG


def find_dicom(demo_dir: Path, patient_id: str) -> Optional[Path]:
    """원본 폴더(하위 폴더 포함)에서 {patientId}.dcm 파일을 찾는다. 없으면 None."""
    return next(demo_dir.rglob(f"{patient_id}.dcm"), None)


def create_accounts(password: str) -> tuple[dict, list[dict]]:
    """지도자 1 · 실습생 3 계정과 users 문서를 만들고 (지도자, 실습생 목록) 사용자 정보를 돌려준다."""
    inst_uid = auth.create_account(SEED_INSTRUCTOR["email"], password, SEED_INSTRUCTOR["name"])
    instructor = {"uid": inst_uid, "role": ROLE_INSTRUCTOR, **SEED_INSTRUCTOR}
    db.save_user(instructor, inst_uid, instructor["name"], instructor["email"], ROLE_INSTRUCTOR)
    students = []
    for info in SEED_STUDENTS:
        uid = auth.create_account(info["email"], password, info["name"])
        db.save_user(instructor, uid, info["name"], info["email"], ROLE_STUDENT)
        students.append({"uid": uid, "role": ROLE_STUDENT, **info})
    return instructor, students


def register_cases(instructor: dict, demo_dir: Path, groups: dict, truth: dict) -> dict[str, dict]:
    """접수·정답 대기 케이스를 CSV 순서로 등록하고(AI 실행), 접수 케이스에 RSNA 박스로 정답을 넣는다."""
    ready = set(groups[READY])
    cases = {}
    for pid in [p for p in truth if p in ready or p in groups[PENDING]]:
        try:
            registered = db.register_case(instructor, find_dicom(demo_dir, pid))
        except DicomValidationError as e:
            if e.code == DUPLICATE_CODE:
                raise AlreadySeeded(MSG_ALREADY_SEEDED) from e
            raise
        case = {"case_id": registered["case_id"], "view_path": registered["view_path"], "label": None, "zones": []}
        if pid in ready:
            label = LABEL_PNEUMONIA if truth[pid] else LABEL_NORMAL
            answer = db.confirm_answer_key(instructor, case["case_id"], label, truth[pid], ai_draft_used=False)
            case.update(label=label, zones=answer["zones"])
        cases[pid] = case
    return cases


def seed_student(instructor: dict, student: dict, plan: dict, cases: dict, rng: random.Random, accuracy: float) -> None:
    """한 실습생의 배정을 계획대로 만든다: 모의 답안 제출·피드백, 배정, 판독 중 임시 저장."""
    for status in (FEEDBACK_DONE, GRADED, ASSIGNED, IN_REVIEW):
        for pid in plan[status]:
            db.assign_case(instructor, cases[pid]["case_id"], [student["uid"]])
    for status in (FEEDBACK_DONE, GRADED):
        for pid in plan[status]:
            case = cases[pid]
            aid = db.make_assignment_id(case["case_id"], student["uid"])
            answer = mock_answer(rng, case["label"], case["zones"], accuracy)
            db.open_assignment(student, aid)
            db.save_draft(student, aid, answer)
            db.submit_attempt(student, aid, storage.load_gray_image(case["view_path"]))
            if status == FEEDBACK_DONE:
                db.save_feedback(instructor, aid, feedback_comment(answer, case["label"], case["zones"]))
    for pid in plan[IN_REVIEW]:
        aid = db.make_assignment_id(cases[pid]["case_id"], student["uid"])
        db.open_assignment(student, aid)
        db.save_draft(student, aid, {"memo": IN_REVIEW_MEMO})  # 판단은 비워 두고 시연에서 이어서 고른다


def mark_all_mock(instructor: dict, students: list[dict]) -> int:
    """시드 실습생의 판독 리포트 중 is_mock 이 빠진 것을 모두 모의 데이터로 표시하고 그 개수를 돌려준다."""
    marked = 0
    for student in students:
        for attempt in db.list_my_attempts(student):
            if not attempt.get("is_mock"):
                db.mark_mock_attempt(instructor, attempt["id"])
                marked += 1
    return marked


def main(argv: Optional[list[str]] = None) -> int:
    """원본 폴더를 받아 계정을 만들고 케이스·배정·모의 판독 리포트·피드백을 등록한다."""
    parser = argparse.ArgumentParser(description="시연 데이터 준비 (데이터 명세서 11장)")
    parser.add_argument("demo_dir", type=Path, help=f"{DEMO_CSV} 와 원본 .dcm 이 있는 폴더")
    args = parser.parse_args(argv)

    if not TEST_PASSWORD:
        print(".env 에 TEST_PASSWORD 가 없습니다.")
        return 1
    if len(SEED_MOCK_ACCURACY) != len(SEED_STUDENTS):
        print("SEED_MOCK_ACCURACY 와 SEED_STUDENTS 의 개수가 다릅니다.")
        return 1

    truth = load_truth(args.demo_dir / DEMO_CSV)
    groups = split_cases(truth)
    missing = [pid for pid in groups[READY] + groups[PENDING] if find_dicom(args.demo_dir, pid) is None]
    if missing:
        print(f"원본 파일이 없습니다: {', '.join(missing)}")
        return 1

    instructor, students = create_accounts(TEST_PASSWORD)
    print(f"계정: {instructor['name']}, {', '.join(s['name'] for s in students)}")
    print(f"케이스: 접수 {len(groups[READY])} · 정답 대기 {len(groups[PENDING])} · 시연 중 업로드 {len(groups[UPLOAD])}")
    print(f"시연 중 업로드용 (등록하지 않음): {', '.join(groups[UPLOAD])}")
    plans = plan_assignments(groups[READY], len(students))
    for student, plan in zip(students, plans):
        print(f"{student['name']}: " + " · ".join(f"{k} {len(v)}" for k, v in plan.items()))

    try:
        cases = register_cases(instructor, args.demo_dir, groups, truth)
    except AlreadySeeded as e:
        print(e)
        return 1
    print(f"케이스 {len(cases)}개 등록: {cases[next(iter(cases))]['case_id']} ~ {cases[next(reversed(cases))]['case_id']}")
    rng = random.Random(SEED_RANDOM_SEED)
    for student, plan, accuracy in zip(students, plans, SEED_MOCK_ACCURACY):
        seed_student(instructor, student, plan, cases, rng, accuracy)
        print(f"{student['name']}: 배정·모의 판독 리포트·피드백 등록")
    print(f"모의 판독 리포트 표시: {mark_all_mock(instructor, students)}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
