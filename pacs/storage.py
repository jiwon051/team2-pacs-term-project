"""JCloud 영상 폴더(PACS_DATA_DIR) 파일 저장·조회·롤백 모듈 (01 규칙서 8·10장, R-03)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from pacs.config import ORIGINALS_DIR, PACS_DATA_DIR, RESULTS_DIR, VIEWS_DIR

logger = logging.getLogger("pacs.storage")


def get_data_root(base_dir: Path | str | None = None) -> Path:
    """영상 저장 최상위 폴더 경로를 확인해 반환한다."""
    root = Path(base_dir) if base_dir is not None else PACS_DATA_DIR
    if not str(root) or str(root) == ".":
        raise RuntimeError("PACS_DATA_DIR 환경 변수가 설정되지 않았습니다.")
    return root


def resolve_path(relative_path: str, base_dir: Path | str | None = None) -> Path:
    """DB에 저장된 상대 경로(예: 'views/CXR-001.png')를 실제 파일 경로로 바꾼다."""
    root = get_data_root(base_dir)
    return root / Path(relative_path)


def save_case_files(
    case_id: str,
    raw_dcm_bytes: bytes,
    view_png_bytes: bytes,
    base_dir: Path | str | None = None,
) -> dict[str, str]:
    """원본(.dcm)과 보기용 영상(.png)을 저장한다.

    - 원본 덮어쓰기 금지(01 규칙서 8장): 이미 파일이 있으면 FileExistsError 발생
    - 중간 단계 실패 시 이미 쓴 파일을 즉시 삭제(롤백)한다 (계산·처리 규칙 16.2장)
    """
    root = get_data_root(base_dir)
    orig_rel = f"{ORIGINALS_DIR}/{case_id}.dcm"
    view_rel = f"{VIEWS_DIR}/{case_id}.png"

    orig_abs = root / ORIGINALS_DIR / f"{case_id}.dcm"
    view_abs = root / VIEWS_DIR / f"{case_id}.png"

    orig_abs.parent.mkdir(parents=True, exist_ok=True)
    view_abs.parent.mkdir(parents=True, exist_ok=True)

    if orig_abs.exists():
        logger.error("storage.save_case_files overwrite blocked path=%s", orig_abs)
        raise FileExistsError(f"원본 파일이 이미 존재합니다: {orig_rel}")
    if view_abs.exists():
        logger.error("storage.save_case_files overwrite blocked path=%s", view_abs)
        raise FileExistsError(f"보기용 파일이 이미 존재합니다: {view_rel}")

    written: list[Path] = []
    try:
        orig_abs.write_bytes(raw_dcm_bytes)
        written.append(orig_abs)

        view_abs.write_bytes(view_png_bytes)
        written.append(view_abs)
    except Exception as exc:
        logger.error("storage.save_case_files failed case=%s err=%s", case_id, exc)
        for path in written:
            try:
                path.unlink(missing_ok=True)
            except Exception as cleanup_exc:
                logger.error("storage.rollback failed path=%s err=%s", path, cleanup_exc)
        raise

    return {
        "original_path": orig_rel,
        "view_path": view_rel,
    }


def delete_case_files(case_id: str, base_dir: Path | str | None = None) -> None:
    """DB 저장 실패 시 이미 기록된 원본·보기용 파일을 삭제해 롤백한다."""
    root = get_data_root(base_dir)
    targets = [
        root / ORIGINALS_DIR / f"{case_id}.dcm",
        root / VIEWS_DIR / f"{case_id}.png",
    ]
    for path in targets:
        try:
            path.unlink(missing_ok=True)
        except Exception as exc:
            logger.error("storage.delete_case_files failed path=%s err=%s", path, exc)


def read_file_bytes(relative_path: str, base_dir: Path | str | None = None) -> bytes:
    """저장된 영상 파일의 바이트를 읽어 반환한다."""
    target = resolve_path(relative_path, base_dir=base_dir)
    return target.read_bytes()


def save_result_bytes(
    filename: str,
    content_bytes: bytes,
    base_dir: Path | str | None = None,
) -> str:
    """영상처리 결과 파일을 results/ 폴더에 새 파일로 저장하고 상대 경로를 돌려준다."""
    root = get_data_root(base_dir)
    rel_path = f"{RESULTS_DIR}/{filename}"
    abs_path = root / RESULTS_DIR / filename
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    if abs_path.exists():
        raise FileExistsError(f"결과 파일이 이미 존재합니다: {rel_path}")
    abs_path.write_bytes(content_bytes)
    return rel_path


def load_gray_image(relative_path: str, base_dir: Path | str | None = None) -> np.ndarray:
    """저장된 보기용/처리 결과 PNG 영상을 2차원 8비트 흑백(uint8) 배열로 읽어 반환한다."""
    target = resolve_path(relative_path, base_dir=base_dir)
    with Image.open(target) as img:
        gray = img.convert("L")
        return np.array(gray, dtype=np.uint8)


def delete_result_file(relative_path: str, base_dir: Path | str | None = None) -> None:
    """DB 저장 실패 시 방금 저장한 results/ 처리 결과 파일을 삭제해 롤백한다."""
    root = get_data_root(base_dir)
    rel = Path(relative_path)
    if not rel.parts or rel.parts[0] != RESULTS_DIR:
        raise ValueError(f"results/ 아래 파일만 삭제할 수 있습니다: {relative_path}")

    results_root = (root / RESULTS_DIR).resolve()
    target = (root / rel).resolve()
    if results_root not in target.parents:
        raise ValueError(f"results/ 폴더 밖의 파일은 삭제할 수 없습니다: {relative_path}")

    try:
        target.unlink(missing_ok=True)
    except Exception as exc:
        logger.error("storage.delete_result_file failed path=%s err=%s", target, exc)
        