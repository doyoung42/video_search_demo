"""프레임 단위 피처를 세그먼트 단위로 집계한다."""

from __future__ import annotations

import numpy as np


def aggregate_frames(
    frame_features: list[dict],
    window_sec: float = 2.0,
    stride_sec: float = 1.0,
) -> list[dict]:
    """프레임 피처 목록 → 세그먼트 목록.

    Args:
        frame_features: [{"ts", "sem_emb", "top_words", "qual_dict", "qual_vec"}, ...]
        window_sec: 세그먼트 길이 (초)
        stride_sec: 슬라이딩 보폭 (초)

    Returns:
        [{"start_ts", "end_ts", "sem_emb_mean", "top_words", "qual_vec_mean", "qual_stats"}, ...]
    """
    if not frame_features:
        return []

    timestamps = np.array([f["ts"] for f in frame_features])
    max_ts = timestamps[-1]
    segments = []

    start = 0.0
    while start <= max_ts:
        end = start + window_sec
        mask = (timestamps >= start) & (timestamps < end)
        indices = np.where(mask)[0]

        if len(indices) == 0:
            start += stride_sec
            continue

        subset = [frame_features[i] for i in indices]
        sem_embs = np.stack([f["sem_emb"] for f in subset])
        qual_vecs = np.stack([f["qual_vec"] for f in subset])

        sem_mean = sem_embs.mean(axis=0)
        sem_mean /= np.linalg.norm(sem_mean) + 1e-8

        # top words: 빈도 기반 집계
        word_scores: dict[str, list[float]] = {}
        for f in subset:
            for word, score in f["top_words"]:
                word_scores.setdefault(word, []).append(score)
        top_words = sorted(
            [(w, float(np.mean(scores))) for w, scores in word_scores.items()],
            key=lambda x: x[1],
            reverse=True,
        )[:5]

        qual_stats = {
            "blur_mean": float(qual_vecs[:, 7].mean()),
            "blur_p10": float(np.percentile(qual_vecs[:, 7], 10)),
            "brightness_mean": float(qual_vecs[:, 0].mean()),
            "noise_p90": float(np.percentile(qual_vecs[:, 9], 90)),
            "blockiness_mean": float(qual_vecs[:, 11].mean()),
        }

        actual_end = float(min(end, max_ts))
        if actual_end <= start:
            start += stride_sec
            continue
        segments.append({
            "start_ts": float(start),
            "end_ts": actual_end,
            "sem_emb_mean": sem_mean.astype(np.float32),
            "top_words": top_words,
            "qual_vec_mean": qual_vecs.mean(axis=0).astype(np.float32),
            "qual_stats": qual_stats,
        })

        start += stride_sec

    return segments
