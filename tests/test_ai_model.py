# AI 모델: 좌표 변환·임계값·정답 입력칸 변환·고친 박스 수·실패 처리 (05 계산·처리 규칙 3·11~14·17장)
import numpy as np
import pytest

from pacs import ai_model, config
from pacs.config import AI_DONE, AI_FAILED, LABEL_NORMAL, LABEL_PNEUMONIA


def row(x, y, w, h, source):
    """정답 박스 표의 한 줄을 만든다."""
    return {"x": x, "y": y, "w": w, "h": h, "source": source}


def ai_box(x, y, w, h, conf):
    """저장된 AI 박스(왼쪽 위 기준, 확신도 포함)를 만든다."""
    return {"x": x, "y": y, "w": w, "h": h, "conf": conf}


# ---------------------------------------------------------------------------
# 17장 예시: 좌표 변환
# ---------------------------------------------------------------------------
def test_center_to_corner_example():
    """AI 출력 중심 (300, 400), w 200, h 100 → {x: 200, y: 350, w: 200, h: 100}."""
    assert ai_model.center_to_corner(300, 400, 200, 100) == {"x": 200, "y": 350, "w": 200, "h": 100}


# ---------------------------------------------------------------------------
# 17장 예시: 임계값
# ---------------------------------------------------------------------------
THREE_BOXES = [
    ai_box(200, 350, 200, 100, 0.45),
    ai_box(600, 700, 150, 150, 0.25),
    ai_box(100, 100, 80, 80, 0.10),
]


def test_threshold_0_2_example():
    """확신도 [0.45, 0.25, 0.10], 임계값 0.2 → 박스 2개, pneumonia."""
    assert len(ai_model.boxes_over_threshold(THREE_BOXES, 0.2)) == 2
    assert ai_model.apply_threshold(THREE_BOXES, 1024, 1024, 0.2)["ai_label"] == LABEL_PNEUMONIA


def test_threshold_0_5_example():
    """같은 박스, 임계값 0.5 → 박스 0개, normal."""
    assert ai_model.boxes_over_threshold(THREE_BOXES, 0.5) == []
    result = ai_model.apply_threshold(THREE_BOXES, 1024, 1024, 0.5)
    assert result["ai_label"] == LABEL_NORMAL
    assert result["zones"] == []


def test_threshold_is_inclusive_and_zones():
    """임계값과 같은 확신도도 인정하고, 구역은 임계값 이상 박스로만 계산한다."""
    result = ai_model.apply_threshold(THREE_BOXES, 1024, 1024, 0.45)
    assert result == {"threshold": 0.45, "zones": ["RM"], "ai_label": LABEL_PNEUMONIA}


# ---------------------------------------------------------------------------
# 17장 예시: 고친 박스 수
# ---------------------------------------------------------------------------
DRAFT_ABC = [row(100, 100, 50, 50, "AI 1"), row(300, 300, 60, 60, "AI 2"), row(500, 500, 70, 70, "AI 3")]


def test_edited_count_example():
    """초안 A·B·C → A 그대로, B 이동, C 삭제, D 추가 → 3."""
    final = [row(100, 100, 50, 50, "AI 1"), row(320, 300, 60, 60, "AI 2"), row(700, 700, 40, 40, "추가")]
    assert ai_model.count_edited_boxes(DRAFT_ABC, final, LABEL_PNEUMONIA, True) == 3


def test_edited_count_normal_example():
    """초안 A·B → 판단을 normal 로 바꿔 확정 → 2."""
    draft = DRAFT_ABC[:2]
    assert ai_model.count_edited_boxes(draft, list(draft), LABEL_NORMAL, True) == 2


def test_edited_count_blank_source_example():
    """초안 A → A 그대로, 출처가 빈 줄 1개 → 1 (빈 줄은 출처 '추가'로 저장)."""
    draft = DRAFT_ABC[:1]
    final = [row(100, 100, 50, 50, "AI 1"), row(400, 400, 30, 30, "")]
    assert ai_model.count_edited_boxes(draft, final, LABEL_PNEUMONIA, True) == 1
    assert ai_model.fill_added_source(final)[1]["source"] == "추가"


# ---------------------------------------------------------------------------
# 고친 박스 수: 그 밖의 경우
# ---------------------------------------------------------------------------
def test_edited_count_zero_without_draft():
    """AI 초안을 쓰지 않았으면 0이다."""
    final = [row(400, 400, 30, 30, "추가")]
    assert ai_model.count_edited_boxes([], final, LABEL_PNEUMONIA, False) == 0


def test_edited_count_compares_rounded_values():
    """표 값이 소수여도 0.5 올림 정수로 비교한다 (99.5 → 100 은 그대로, 120.6 → 121 은 수정)."""
    draft = [row(100, 100, 50, 120, "AI 1")]
    same = [row(99.5, 100.0, 50, 119.5, "AI 1")]
    moved = [row(100, 100, 50, 120.6, "AI 1")]
    assert ai_model.count_edited_boxes(draft, same, LABEL_PNEUMONIA, True) == 0
    assert ai_model.count_edited_boxes(draft, moved, LABEL_PNEUMONIA, True) == 1


def test_edited_count_blank_cell_does_not_fail():
    """표에서 칸을 비워도(NaN·None) 오류 없이 수정으로 센다."""
    draft = DRAFT_ABC[:2]
    final = [row(float("nan"), 100, 50, 50, "AI 1"), row(300, None, 60, 60, "AI 2")]
    assert ai_model.count_edited_boxes(draft, final, LABEL_PNEUMONIA, True) == 2


def test_fill_added_source_nan():
    """출처가 NaN·None인 줄도 '추가'로 채우고, AI 출처는 그대로 둔다."""
    rows = [row(1, 1, 1, 1, float("nan")), row(1, 1, 1, 1, None), row(1, 1, 1, 1, "AI 1")]
    assert [r["source"] for r in ai_model.fill_added_source(rows)] == ["추가", "추가", "AI 1"]


# ---------------------------------------------------------------------------
# AI 결과 → 정답 입력칸 (13.1)
# ---------------------------------------------------------------------------
def test_draft_from_done_result():
    """임계값 이상 박스를 0.5 올림 정수로, 출처 AI 1·AI 2 로 채우고 판단은 저장된 ai_label 을 쓴다."""
    ai_result = {
        "status": AI_DONE,
        "threshold": 0.2,
        "ai_label": LABEL_PNEUMONIA,
        "boxes": [ai_box(199.5, 349.4, 200.0, 100.5, 0.45), ai_box(600, 700, 150, 150, 0.25), ai_box(1, 1, 1, 1, 0.1)],
    }
    assert ai_model.draft_from_ai(ai_result) == {
        "label": LABEL_PNEUMONIA,
        "boxes": [row(200, 349, 200, 101, "AI 1"), row(600, 700, 150, 150, "AI 2")],
    }


def test_draft_uses_saved_threshold(monkeypatch):
    """지금 상수가 아니라 결과에 저장된 threshold 로 박스를 고른다."""
    monkeypatch.setattr(ai_model, "AI_THRESHOLD", 0.9)
    ai_result = {"status": AI_DONE, "threshold": 0.1, "ai_label": LABEL_PNEUMONIA, "boxes": THREE_BOXES}
    assert len(ai_model.draft_from_ai(ai_result)["boxes"]) == 3


@pytest.mark.parametrize("ai_result", [None, {"status": AI_FAILED, "boxes": [], "threshold": 0.1, "ai_label": LABEL_NORMAL}])
def test_draft_none_when_failed_or_missing(ai_result):
    """AI 결과가 없거나 실패면 초안이 없다 (화면이 안내 문구를 띄운다)."""
    assert ai_model.draft_from_ai(ai_result) is None


# ---------------------------------------------------------------------------
# 추론 (11.2, 14장): 실제 모델 대신 가짜 모델로 시험
# ---------------------------------------------------------------------------
class FakeTensor:
    """ultralytics 결과의 텐서처럼 tolist()만 흉내 낸다."""

    def __init__(self, values):
        self.values = values

    def tolist(self):
        """값 목록을 돌려준다."""
        return self.values


class FakeBoxes:
    """ultralytics 결과의 boxes(xywh·conf)를 흉내 낸다."""

    def __init__(self, xywh, conf):
        self.xywh = FakeTensor(xywh)
        self.conf = FakeTensor(conf)


class FakeResult:
    """ultralytics 결과 한 장을 흉내 낸다."""

    def __init__(self, xywh, conf):
        self.boxes = FakeBoxes(xywh, conf)


class FakeModel:
    """정해 둔 박스를 돌려주는 가짜 YOLO 모델."""

    def __init__(self, xywh=(), conf=(), error=None):
        self.xywh, self.conf, self.error = list(xywh), list(conf), error

    def predict(self, image, **kwargs):
        """정해 둔 결과를 돌려주거나, error가 있으면 던진다."""
        assert ai_model._predict_lock.locked()  # 동시 추론 잠금 안에서만 부른다
        if self.error:
            raise self.error
        assert image.ndim == 3  # 흑백을 3채널로 바꿔 넣는다
        return [FakeResult(self.xywh, self.conf)]


IMAGE = np.zeros((1024, 1024), dtype=np.uint8)


def use_model(monkeypatch, model):
    """run_inference 가 가짜 모델을 쓰게 한다."""
    monkeypatch.setattr(ai_model, "load_model", lambda: model)


def test_inference_done(monkeypatch):
    """중심 기준 출력을 왼쪽 위 기준으로 바꿔 모두 저장하고, 임계값 이상 박스로 구역·판단을 정한다."""
    use_model(monkeypatch, FakeModel([[300, 400, 200, 100], [700, 800, 100, 100]], [0.45, 0.15]))
    result = ai_model.run_inference(IMAGE, "CXR-001", threshold=0.2)
    assert result["status"] == AI_DONE
    assert result["error"] == ""
    assert result["boxes"] == [ai_box(200, 350, 200, 100, 0.45), ai_box(650, 750, 100, 100, 0.15)]
    assert result["zones"] == ["RM"]
    assert result["ai_label"] == LABEL_PNEUMONIA
    assert result["threshold"] == 0.2
    assert result["model"] == config.MODEL_NAME
    assert result["version"] == "caf04c9"
    assert result["source"] == config.MODEL_REPO
    assert result["input_size"] == 640
    assert isinstance(result["inference_ms"], int)
    assert result["run_at"] is not None


def test_inference_no_boxes_is_done(monkeypatch):
    """박스 0개는 실패가 아니다: status done, ai_label normal."""
    use_model(monkeypatch, FakeModel())
    result = ai_model.run_inference(IMAGE)
    assert result["status"] == AI_DONE
    assert result["ai_label"] == LABEL_NORMAL
    assert result["boxes"] == []


def test_inference_error_is_failed(monkeypatch):
    """추론 중 오류 → failed, 이유 저장, 박스 빈 목록."""
    use_model(monkeypatch, FakeModel(error=RuntimeError("boom")))
    result = ai_model.run_inference(IMAGE)
    assert result["status"] == AI_FAILED
    assert result["error"] == ai_model.ERR_INFERENCE
    assert result["boxes"] == []


@pytest.mark.parametrize("image", [None, np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((10, 10), dtype=np.float32)])
def test_bad_image_is_failed(monkeypatch, image):
    """보기용 영상(8비트 흑백)이 아니면 '영상을 읽지 못함'으로 실패한다."""
    use_model(monkeypatch, FakeModel())
    result = ai_model.run_inference(image)
    assert result["status"] == AI_FAILED
    assert result["error"] == ai_model.ERR_IMAGE


# ---------------------------------------------------------------------------
# 모델 파일 확인·캐시 (프로젝트 규칙서 6.3, 11.2, 14장)
# ---------------------------------------------------------------------------
@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """PACS_DATA_DIR 을 임시 폴더로 바꾸고 모델 캐시를 비운다."""
    monkeypatch.setattr(config, "PACS_DATA_DIR", tmp_path)
    ai_model.load_model.clear()
    yield tmp_path
    ai_model.load_model.clear()


def test_failed_load_is_not_cached(data_dir, monkeypatch):
    """불러오기에 실패하면 캐시하지 않아 다음 호출 때 다시 불러오고, 성공한 뒤에는 재사용한다."""
    calls = []

    def flaky_open():
        calls.append(1)
        if len(calls) == 1:
            raise ai_model.ModelError(ai_model.ERR_LOAD)
        return FakeModel()

    monkeypatch.setattr(ai_model, "open_model", flaky_open)
    assert ai_model.run_inference(IMAGE)["status"] == AI_FAILED
    assert ai_model.run_inference(IMAGE)["status"] == AI_DONE
    assert ai_model.run_inference(IMAGE)["status"] == AI_DONE
    assert len(calls) == 2


@pytest.fixture
def warm_cache():
    """앱 시작 준비 캐시를 앞뒤로 비운다."""
    ai_model.warm_up_model.clear()
    yield
    ai_model.warm_up_model.clear()


def test_warm_up_loads_model_once(warm_cache, monkeypatch):
    """앱이 켜진 뒤 처음 한 번만 모델을 불러오고, 그 뒤 호출은 캐시를 쓴다."""
    calls = []
    monkeypatch.setattr(ai_model, "load_model", lambda: calls.append(1) or FakeModel())
    assert ai_model.warm_up_model() is True
    assert ai_model.warm_up_model() is True
    assert len(calls) == 1


def test_warm_up_failure_is_logged_not_raised(warm_cache, monkeypatch, caplog):
    """모델을 준비하지 못해도 예외를 던지지 않고 False 와 실패 이유를 기록한다."""
    def fail():
        raise ai_model.ModelError(ai_model.ERR_NO_MODEL)

    monkeypatch.setattr(ai_model, "load_model", fail)
    with caplog.at_level("ERROR", logger="pacs.ai_model"):
        assert ai_model.warm_up_model() is False
    assert "ai_model.warm_up_model 실패: 모델 파일이 없음" in caplog.text


def test_sha_mismatch_is_failed(data_dir):
    """모델 파일 SHA-256이 다르면 불러오지 않고 실패로 돌려준다."""
    path = ai_model.model_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a model")
    result = ai_model.run_inference(IMAGE)
    assert result["status"] == AI_FAILED
    assert result["error"] == ai_model.ERR_SHA_MISMATCH
    assert result["boxes"] == []


def test_download_failure_is_failed(data_dir, monkeypatch):
    """모델 파일이 없고 내려받기도 실패하면 '모델 파일이 없음'으로 실패한다."""
    import huggingface_hub

    def fail(**kwargs):
        raise OSError("network down")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail)
    result = ai_model.run_inference(IMAGE)
    assert result["status"] == AI_FAILED
    assert result["error"] == ai_model.ERR_NO_MODEL


def test_download_uses_fixed_revision(data_dir, monkeypatch):
    """고정 커밋으로 내려받고, 받은 파일의 SHA-256이 다르면 실패한다."""
    import huggingface_hub

    calls = {}

    def fake_download(**kwargs):
        calls.update(kwargs)
        path = ai_model.model_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"tampered")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    result = ai_model.run_inference(IMAGE)
    assert calls["revision"] == config.MODEL_REVISION
    assert calls["repo_id"] == config.MODEL_REPO
    assert calls["filename"] == config.MODEL_FILE
    assert result["error"] == ai_model.ERR_SHA_MISMATCH


def test_model_file_read_error_is_failed(data_dir, monkeypatch):
    """모델 파일을 읽지 못하면(권한·덜 받아진 파일) 예외 대신 '모델을 불러오지 못함'으로 실패한다."""
    path = ai_model.model_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")

    def deny(path):
        raise PermissionError("denied")

    monkeypatch.setattr(ai_model, "file_sha256", deny)
    result = ai_model.run_inference(IMAGE)
    assert result["status"] == AI_FAILED
    assert result["error"] == ai_model.ERR_LOAD
