"""config.py 상수가 데이터 명세서의 코드 값과 같은지 확인한다."""

import ast
from pathlib import Path

from pacs import config

APP_FILE = Path(__file__).resolve().parent.parent / "app.py"


def _app_page_paths() -> set[str]:
    """app.py 의 PAGES 목록에 적힌 화면 파일 경로를 읽는다 (app.py 를 실행하지 않고 글자로만 읽음)."""
    tree = ast.parse(APP_FILE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PAGES" for t in node.targets):
            return {entry.elts[0].value for entry in node.value.elts}
    raise AssertionError("app.py 에 PAGES 목록이 없습니다")


def test_page_constants_are_registered_pages():
    """화면 이동에 쓰는 경로 상수가 app.py 에 등록된 화면 파일과 같은지 확인한다 (틀리면 이동이 조용히 실패)."""
    pages = _app_page_paths()
    assert config.REVIEW_PAGE in pages
    assert config.REPORT_PAGE in pages
    assert config.ANSWER_PAGE == "pages/instructor_answer.py"
    assert config.ANSWER_PAGE in pages
    # 로그인 뒤 첫 화면은 실습생 S-02, 지도자 S-06 (화면 명세서 2장)
    assert config.HOME_PAGES == {
        config.ROLE_STUDENT: "pages/student_worklist.py",
        config.ROLE_INSTRUCTOR: "pages/instructor_cases.py",
    }
    assert set(config.HOME_PAGES.values()) <= pages


def test_zone_order():
    assert config.ZONES == ("RU", "RM", "RL", "LU", "LM", "LL")
    assert set(config.ZONE_NAMES) == set(config.ZONES)


def test_status_names_cover_all_codes():
    codes = {
        config.CASE_PENDING_ANSWER,
        config.CASE_READY,
        config.ASSIGNED,
        config.IN_REVIEW,
        config.GRADED,
        config.FEEDBACK_DONE,
        config.CANCELLED,
    }
    assert set(config.STATUS_NAMES) == codes
    assert set(config.STATUS_COLORS) == codes
    assert set(config.STATUS_TEXT_COLORS) == codes


def test_status_text_colors_readable_on_dark_theme():
    """표 상태 글자 색이 어두운 테마 바탕(#0E1117)과 대비 4.5 이상이다 (#108)."""

    def luminance(hex_color: str) -> float:
        """sRGB 색의 상대 휘도 (WCAG)."""
        rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    bg = luminance("#0E1117")
    for code, color in config.STATUS_TEXT_COLORS.items():
        ratio = (luminance(color) + 0.05) / (bg + 0.05)
        assert ratio >= 4.5, (code, color, round(ratio, 1))


def test_processing_defaults_are_allowed_values():
    for algorithm, params in config.PROCESSING_PARAMS.items():
        assert algorithm in config.ALGORITHMS
        for spec in params.values():
            if "values" in spec:
                assert spec["default"] in spec["values"]
            else:
                assert spec["min"] <= spec["default"] <= spec["max"]


def test_experiment_constants_match_rule():
    """비교 실험 경로가 프로젝트 규칙서 5.1, Canny 조합·Sobel 크기가 계산·처리 규칙 7.3과 같고 앱 허용 범위 안인지 확인한다."""
    assert config.EXPERIMENT_SOBEL_KSIZE == 3
    assert config.EXPERIMENT_CASES_FILE == "experiments/cases.txt"
    assert config.EXPERIMENT_RESULTS_DIR == "experiments/results"
    assert config.EXPERIMENT_CANNY_PARAMS == {
        "thresholds": ((25, 75), (50, 150), (100, 200)),
        "sigmas": (0.0, 1.0, 2.0),
    }
    canny = config.PROCESSING_PARAMS[config.ALGO_CANNY]
    for low, high in config.EXPERIMENT_CANNY_PARAMS["thresholds"]:
        assert canny["low"]["min"] <= low < high <= canny["high"]["max"]
    assert set(config.EXPERIMENT_CANNY_PARAMS["sigmas"]) <= set(canny["sigma"]["values"])


def test_answer_filter_none_differs_from_labels():
    """정답 판단 검색의 "정답 없음" 값이 판단 코드와 겹치지 않는지 확인한다."""
    assert config.ANSWER_FILTER_NONE not in config.LABELS


def test_overlay_styles_match_screen_spec():
    """겹침 표시 색·굵기가 화면 명세서 5.5와 같고, 선 모양이 서로 다른지 확인한다."""
    assert config.OVERLAY_ANSWER == {"color": "#22C55E", "width": 3, "dash": "solid"}
    assert config.OVERLAY_AI == {"color": "#F97316", "width": 2, "dash": "dash"}
    assert config.OVERLAY_ROI == {"color": "#FACC15", "width": 2, "dash": "solid"}
    assert config.OVERLAY_CHECKED_ZONE == {"color": "#3B82F6", "opacity": 0.35}
    assert config.OVERLAY_ZONE_GRID["color"] == "#9CA3AF"
    # 색을 구분하기 어려워도 알아보게, 점선끼리는 모양이 다르다 (5.5)
    assert config.OVERLAY_AI["dash"] != config.OVERLAY_ZONE_GRID["dash"]
    assert "solid" not in (config.OVERLAY_AI["dash"], config.OVERLAY_ZONE_GRID["dash"])
    assert config.VIEWER_ZOOM_OUT == 2  # [축소]는 범위를 2배로 (5.2)
    assert config.VIEWER_HEIGHT == 700  # 뷰어 영상 칸 높이(px)


def test_threshold_candidates_match_rule():
    """임계값 실험 비교 값이 계산·처리 규칙 12.1과 같고, 추론 하한 이상인지 확인한다."""
    assert config.THRESHOLD_CANDIDATES == (0.1, 0.2, 0.3, 0.4, 0.5)
    assert min(config.THRESHOLD_CANDIDATES) >= config.AI_MIN_CONF


def test_results_cache_ttl_is_short():
    """결과 표 캐시 시간이 짧게(1분) 잡혀 있는지 확인한다 (N-08)."""
    assert config.RESULTS_CACHE_TTL == 60
