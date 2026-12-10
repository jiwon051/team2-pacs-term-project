# AI 임계값 실험 스크립트 테스트 (05 계산·처리 규칙 12·12.1장, 17장 임계값 예)
import pytest

from pacs.config import AI_DONE, AI_FAILED, LABEL_NORMAL, LABEL_PNEUMONIA
from scripts import threshold_experiment as te

SIZE = 1024
RM_BOX = {"x": 180, "y": 420, "w": 200, "h": 260}  # 05 17장: RM 칸 안
LL_BOX = {"x": 600, "y": 800, "w": 100, "h": 100}  # LL 칸 안


def ai_boxes(*confs):
    """RM 칸 안 같은 자리에 확신도만 다른 AI 박스들을 만든다."""
    return [dict(RM_BOX, conf=c) for c in confs]


def row(truth_label, truth_zones, ai_label, ai_zones):
    """요약 계산에 넣을 케이스 한 줄."""
    return {"truth_label": truth_label, "truth_zones": truth_zones, "ai_label": ai_label, "ai_zones": ai_zones}


# ---------------------------------------------------------------------------
# 정답 읽기
# ---------------------------------------------------------------------------
def test_load_truth_groups_boxes_and_blank_is_normal(tmp_path):
    """박스 1개당 한 줄을 patientId 로 묶고, 박스 칸이 빈 줄은 정상(빈 목록)으로 읽는다."""
    path = tmp_path / "cases30.csv"
    path.write_text(
        "patientId,x,y,width,height,zone,case_id\n"
        "P1,180,420,200,260,RM,CXR-001\n"
        "P1,600,800,100,100,LL,CXR-001\n"
        "N1,,,,,,CXR-002\n",
        encoding="utf-8",
    )
    truth = te.load_truth(path)
    assert truth["P1"] == [
        {"x": 180.0, "y": 420.0, "w": 200.0, "h": 260.0},
        {"x": 600.0, "y": 800.0, "w": 100.0, "h": 100.0},
    ]
    assert truth["N1"] == []


# ---------------------------------------------------------------------------
# 케이스 한 줄 (05 17장 임계값 예)
# ---------------------------------------------------------------------------
def test_case_row_threshold_02_keeps_two_boxes():
    """확신도 [0.45, 0.25, 0.10], 임계값 0.2 → 박스 2개, pneumonia."""
    r = te.case_row(ai_boxes(0.45, 0.25, 0.10), [RM_BOX], SIZE, SIZE, 0.2)
    assert r == row(LABEL_PNEUMONIA, ["RM"], LABEL_PNEUMONIA, ["RM"])


def test_case_row_threshold_05_is_normal():
    """같은 박스, 임계값 0.5 → 박스 0개, normal."""
    r = te.case_row(ai_boxes(0.45, 0.25, 0.10), [RM_BOX], SIZE, SIZE, 0.5)
    assert (r["ai_label"], r["ai_zones"]) == (LABEL_NORMAL, [])


def test_case_row_normal_truth_has_no_zones():
    r = te.case_row([], [], SIZE, SIZE, 0.1)
    assert r == row(LABEL_NORMAL, [], LABEL_NORMAL, [])


# ---------------------------------------------------------------------------
# ①~④ 계산
# ---------------------------------------------------------------------------
def test_summarize_four_measures():
    rows = [
        row(LABEL_PNEUMONIA, ["RM"], LABEL_PNEUMONIA, ["RM"]),               # 적중 1
        row(LABEL_PNEUMONIA, ["RM", "LM"], LABEL_PNEUMONIA, ["RM", "LL"]),   # 적중 1, 지울 칸 1
        row(LABEL_PNEUMONIA, ["RU"], LABEL_NORMAL, []),                      # 놓침
        row(LABEL_NORMAL, [], LABEL_NORMAL, []),
        row(LABEL_NORMAL, [], LABEL_PNEUMONIA, ["RU"]),                      # 지울 칸 1
    ]
    s = te.summarize(rows, 0.3)
    assert s["sensitivity"] == pytest.approx(2 / 3)
    assert s["specificity"] == pytest.approx(1 / 2)
    assert s["zone_hit"] == pytest.approx(2 / 4)
    assert s["extra_zones"] == pytest.approx(2 / 5)
    assert (s["n_pneumonia"], s["n_normal"]) == (3, 2)


def test_summarize_empty_denominators_are_none():
    """정상 케이스만 있으면 민감도·구역 적중률은 계산하지 않는다 (None)."""
    s = te.summarize([row(LABEL_NORMAL, [], LABEL_NORMAL, [])], 0.1)
    assert s["sensitivity"] is None and s["zone_hit"] is None
    assert s["specificity"] == 1.0 and s["extra_zones"] == 0.0


# ---------------------------------------------------------------------------
# 고르는 기준
# ---------------------------------------------------------------------------
def entry(t, sens, spec, zone):
    """표 한 줄 (고르기에 쓰는 값만)."""
    return {"threshold": t, "sensitivity": sens, "specificity": spec, "zone_hit": zone}


def test_pick_highest_sum():
    table = [entry(0.1, 1.0, 0.2, 0.9), entry(0.2, 0.9, 0.8, 0.5), entry(0.3, 0.5, 0.9, 0.9)]
    assert te.pick_threshold(table) == 0.2


def test_pick_tie_uses_zone_hit_then_higher_threshold():
    """①+② 가 같으면 ③ 이 큰 쪽, 그래도 같으면 높은 임계값."""
    table = [entry(0.1, 0.8, 0.6, 0.5), entry(0.2, 0.7, 0.7, 0.6), entry(0.3, 0.6, 0.8, 0.6)]
    assert te.pick_threshold(table) == 0.3


def test_pick_tie_not_broken_by_float_error():
    """0.1 + 0.2 처럼 소수 오차가 생겨도 같은 합이면 동률로 본다."""
    # 반올림하지 않으면 0.1 + 0.2 = 0.30000000000000004 가 커서 0.4 가 뽑힌다
    table = [entry(0.4, 0.1, 0.2, 0.1), entry(0.5, 0.3, 0.0, 0.9)]
    assert te.pick_threshold(table) == 0.5


# ---------------------------------------------------------------------------
# 실험 실행
# ---------------------------------------------------------------------------
def result(case_id, source_id, boxes, status=AI_DONE):
    """list_ai_results_for_experiment 가 돌려주는 모양의 한 줄."""
    return {"case_id": case_id, "source_id": source_id, "width": SIZE, "height": SIZE,
            "status": status, "boxes": boxes}


def test_run_experiment_skips_failed_and_unknown():
    truth = {"P1": [RM_BOX], "N1": []}
    results = [
        result("CXR-001", "P1", ai_boxes(0.45, 0.25, 0.10)),
        result("CXR-002", "N1", [dict(LL_BOX, conf=0.15)]),
        result("CXR-003", "P1", [], status=AI_FAILED),
        result("CXR-004", "ZZ", []),
    ]
    table, skipped = te.run_experiment(results, truth)
    assert skipped == ["CXR-003", "CXR-004"]
    assert [r["threshold"] for r in table] == [0.1, 0.2, 0.3, 0.4, 0.5]
    t01, t02, t05 = table[0], table[1], table[4]
    assert (t01["tp"], t01["tn"], t01["extra"]) == (1, 0, 1)  # 정상 사진의 0.15 박스가 남음 (LL)
    assert (t02["tp"], t02["tn"], t02["extra"]) == (1, 1, 0)
    assert (t05["tp"], t05["tn"]) == (0, 1)
    assert te.pick_threshold(table) == 0.4  # 0.2·0.3·0.4 동률(①+② = 2, ③ = 1) → 높은 쪽


def test_format_table():
    table, _ = te.run_experiment([result("CXR-001", "P1", ai_boxes(0.45))], {"P1": [RM_BOX]}, (0.2,))
    assert te.format_table(table).splitlines() == [
        "임계값 | ① 민감도 | ② 특이도 | ③ 구역 적중률 | ④ 지울 칸 수",
        "0.2 | 100.0% (1/1) | — | 100.0% (1/1) | 0.00",
    ]


def test_main_prints_table_and_choice(tmp_path, monkeypatch, capsys):
    (tmp_path / "cases30.csv").write_text("patientId,x,y,width,height\nP1,180,420,200,260\nN1,,,,\n", encoding="utf-8")
    calls = []

    def fake_list(user):
        calls.append(user)
        return [result("CXR-001", "P1", ai_boxes(0.45)), result("CXR-002", "N1", [])]

    monkeypatch.setattr(te.db, "list_ai_results_for_experiment", fake_list)
    assert te.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "케이스: 폐렴 의심 1 · 정상 1" in out
    assert "고른 임계값: 0.4" in out
    assert calls == [te.SCRIPT_USER]


def test_main_apply_recalculates(tmp_path, monkeypatch, capsys):
    """--apply 를 주면 표 없이 다시 계산만 하고, config 값이 다르면 바꾸라고 알려 준다."""
    calls = []
    monkeypatch.setattr(te.db, "recalc_ai_threshold", lambda user, t: calls.append((user, t)) or 28)
    monkeypatch.setattr(te, "AI_THRESHOLD", 0.1)
    assert te.main([str(tmp_path), "--apply", "0.3"]) == 0
    out = capsys.readouterr().out
    assert calls == [(te.SCRIPT_USER, 0.3)]
    assert "AI 결과 28개를 다시 계산했습니다." in out
    assert "AI_THRESHOLD(0.1)도 0.3 로 바꿔야 합니다." in out


def test_main_apply_rejects_value_not_in_candidates(tmp_path):
    with pytest.raises(SystemExit):
        te.main([str(tmp_path), "--apply", "0.25"])
