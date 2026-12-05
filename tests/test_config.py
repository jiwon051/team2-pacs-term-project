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
