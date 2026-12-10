"""config.py 상수가 데이터 명세서의 코드 값과 같은지 확인한다."""

from pacs import config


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


def test_processing_defaults_are_allowed_values():
    for algorithm, params in config.PROCESSING_PARAMS.items():
        assert algorithm in config.ALGORITHMS
        for spec in params.values():
            if "values" in spec:
                assert spec["default"] in spec["values"]
            else:
                assert spec["min"] <= spec["default"] <= spec["max"]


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
