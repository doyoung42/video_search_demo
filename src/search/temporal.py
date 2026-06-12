"""프레임/세그먼트 점수 smoothing 및 연속 구간 병합."""

from __future__ import annotations

import numpy as np


def smooth_and_merge(
    segments: list[dict],
    threshold: float = 0.4,
    gap_sec: float = 1.0,
    min_duration_sec: float = 1.0,
) -> list[dict]:
    """점수순 정렬된 세그먼트를 시간 기준으로 smoothing하고 연속 구간을 병합한다.

    Args:
        segments: fuse_scores 결과 (score 포함)
        threshold: 이 점수 미만 구간 제외
        gap_sec: 이 간격 이하인 인접 구간은 하나로 병합
        min_duration_sec: 이 길이 미만 구간 제거

    Returns:
        시간 순서로 정렬된 병합 구간 목록
    """
    if not segments:
        return []

    # video_path별로 그룹화
    by_video: dict[str, list[dict]] = {}
    for seg in segments:
        by_video.setdefault(seg["video_path"], []).append(seg)

    results: list[dict] = []
    for video_path, segs in by_video.items():
        segs.sort(key=lambda x: x["start_ts"])
        scores = np.array([s["score"] for s in segs], dtype=np.float32)

        # median smoothing (kernel=3)
        if len(scores) >= 3:
            from scipy.signal import medfilt
            smoothed = medfilt(scores, kernel_size=3)
        else:
            smoothed = scores.copy()

        # threshold 이상인 구간 병합
        merged = _merge_above_threshold(segs, smoothed, threshold, gap_sec, video_path)
        results.extend(s for s in merged if (s["end_ts"] - s["start_ts"]) >= min_duration_sec)

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def _merge_above_threshold(
    segs: list[dict],
    smoothed: np.ndarray,
    threshold: float,
    gap_sec: float,
    video_path: str,
) -> list[dict]:
    merged: list[dict] = []
    current: dict | None = None

    for seg, score in zip(segs, smoothed):
        if score < threshold:
            if current is not None:
                merged.append(current)
                current = None
            continue

        if current is None:
            current = {
                "video_path": video_path,
                "start_ts": seg["start_ts"],
                "end_ts": seg["end_ts"],
                "score": float(score),
                "matched_words": seg.get("matched_words", []),
                "_scores": [float(score)],
            }
        else:
            gap = seg["start_ts"] - current["end_ts"]
            if gap <= gap_sec:
                current["end_ts"] = max(current["end_ts"], seg["end_ts"])
                current["_scores"].append(float(score))
                current["score"] = float(np.mean(current["_scores"]))
                # matched_words 합집합
                existing = set(current["matched_words"])
                current["matched_words"] = list(existing | set(seg.get("matched_words", [])))
            else:
                merged.append(current)
                current = {
                    "video_path": video_path,
                    "start_ts": seg["start_ts"],
                    "end_ts": seg["end_ts"],
                    "score": float(score),
                    "matched_words": seg.get("matched_words", []),
                    "_scores": [float(score)],
                }

    if current is not None:
        merged.append(current)

    for m in merged:
        m.pop("_scores", None)

    return merged
