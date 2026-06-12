"""설정 파일(data/config.yaml) 로드/저장 관리."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH = Path("data/config.yaml")

_DEFAULTS: dict[str, Any] = {
    "video_dir": None,
    "word_bag_path": "data/word_bag.json",
    "db_dir": "data/indexes",
    # 인덱싱된 영상 파일별 상태
    # 키: 절대 경로 문자열
    # 값: {indexed_at: ISO8601, segment_count: int}
    "indexed_videos": {},
    "last_indexed": None,
    # 인덱싱 파라미터
    "index": {
        "fps": 1.0,           # 프레임 샘플링 주기 (초당 프레임 수)
        "window_sec": 2.0,    # 세그먼트 길이 (초)
        "stride_sec": 1.0,    # 슬라이딩 보폭 (초)
        "top_k_words": 5,     # 프레임당 저장할 top-k 단어 수
    },
    # 검색 파라미터
    "search": {
        "threshold": 0.15,    # temporal smoothing 최소 점수 컷오프
        "gap_sec": 1.0,       # 이 간격 이하인 인접 구간 병합
        "top_k": 10,          # 기본 반환 결과 수
        "weight_semantic": 0.4,
        "weight_keyword": 0.2,
        "weight_quality": 0.4,
    },
}


def load() -> dict:
    """config.yaml을 읽어 반환한다. 없으면 기본값으로 생성한다."""
    if not CONFIG_PATH.exists():
        import copy
        defaults = copy.deepcopy(_DEFAULTS)
        save(defaults)
        return defaults

    with CONFIG_PATH.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    import copy
    merged = copy.deepcopy(_DEFAULTS)
    for key, value in data.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def save(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)


def _rel(path: str) -> str:
    try:
        return str(Path(path).relative_to(Path.cwd()))
    except ValueError:
        return path


def mark_indexed(cfg: dict, video_path: str, segment_count: int) -> None:
    """특정 영상을 인덱싱 완료로 기록한다."""
    import datetime
    key = _rel(video_path)
    cfg.setdefault("indexed_videos", {})[key] = {
        "indexed_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "segment_count": segment_count,
    }
    cfg["last_indexed"] = datetime.datetime.now().isoformat(timespec="seconds")


def unmark_indexed(cfg: dict, video_path: str) -> None:
    """특정 영상의 인덱싱 기록을 삭제한다."""
    cfg.get("indexed_videos", {}).pop(_rel(video_path), None)


def is_indexed(cfg: dict, video_path: str) -> bool:
    return _rel(video_path) in cfg.get("indexed_videos", {})


def any_indexed(cfg: dict) -> bool:
    return bool(cfg.get("indexed_videos"))
