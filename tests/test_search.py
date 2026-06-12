"""검색 파이프라인 단위 테스트."""

import numpy as np
import pytest

from src.indexing.aggregator import aggregate_frames
from src.search.temporal import smooth_and_merge


def _make_frame_feature(ts: float, score_hint: float = 0.5) -> dict:
    sem_emb = np.random.randn(512).astype(np.float32)
    sem_emb /= np.linalg.norm(sem_emb) + 1e-8
    qual_vec = np.random.rand(50).astype(np.float32)
    return {
        "ts": ts,
        "sem_emb": sem_emb,
        "top_words": [("dark", score_hint), ("blurry", score_hint * 0.9)],
        "qual_dict": {},
        "qual_vec": qual_vec,
    }


def test_aggregator_produces_segments():
    features = [_make_frame_feature(float(t)) for t in range(10)]
    segs = aggregate_frames(features, window_sec=2.0, stride_sec=1.0)
    assert len(segs) > 0
    for seg in segs:
        assert seg["start_ts"] < seg["end_ts"]
        assert seg["sem_emb_mean"].shape == (512,)


def test_aggregator_empty_input():
    assert aggregate_frames([]) == []


def test_temporal_merge_basic():
    segs = [
        {"video_path": "a.mp4", "start_ts": 0.0, "end_ts": 2.0, "score": 0.8, "matched_words": ["dark"]},
        {"video_path": "a.mp4", "start_ts": 1.0, "end_ts": 3.0, "score": 0.85, "matched_words": ["blurry"]},
        {"video_path": "a.mp4", "start_ts": 2.0, "end_ts": 4.0, "score": 0.9, "matched_words": ["dark"]},
        {"video_path": "a.mp4", "start_ts": 10.0, "end_ts": 12.0, "score": 0.7, "matched_words": []},
    ]
    merged = smooth_and_merge(segs, threshold=0.5, gap_sec=1.0)
    assert len(merged) >= 1
    # 앞 3개는 연속이므로 하나로 병합되어야 함
    durations = [(m["end_ts"] - m["start_ts"]) for m in merged]
    assert max(durations) >= 2.0


def test_temporal_merge_below_threshold():
    segs = [
        {"video_path": "a.mp4", "start_ts": 0.0, "end_ts": 2.0, "score": 0.1, "matched_words": []},
    ]
    merged = smooth_and_merge(segs, threshold=0.5)
    assert merged == []
