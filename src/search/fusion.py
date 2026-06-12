"""Late fusion: semantic + keyword + quality 점수 결합."""

from __future__ import annotations

import numpy as np

from src.storage.vector_store import VectorStore


def fuse_scores(
    candidates: list[dict],
    semantic_query_vec: np.ndarray,
    keyword_scores: dict[str, float],
    weights: tuple[float, float, float] = (0.4, 0.2, 0.4),
    vector_store: VectorStore | None = None,
) -> list[dict]:
    """각 후보에 final_score를 추가하고 내림차순 정렬한다.

    Args:
        weights: (semantic_w, keyword_w, quality_w)
        vector_store: semantic 벡터 복원용. None이면 semantic_score=0.
    """
    w_sem, w_kw, w_qual = weights

    for seg in candidates:
        top_words: list[list] = seg.get("top_words", [])
        word_list = [w[0] for w in top_words]

        # semantic score: FAISS에서 해당 세그먼트 벡터를 복원해 직접 계산
        sem_score = 0.0
        if vector_store is not None:
            seg_vec = vector_store.get_semantic_vector(seg["semantic_idx"])
            if seg_vec is not None:
                sem_score = float(np.clip(np.dot(semantic_query_vec, seg_vec), -1.0, 1.0))

        # keyword score: 세그먼트의 top_words와 쿼리 word bag 유사도 평균
        kw_score = float(np.mean([keyword_scores.get(w, 0.0) for w in word_list])) if word_list else 0.0

        # quality score: word bag에서 화질 관련 단어를 뽑아 세그먼트 top_words와 비교
        qual_score = _quality_keyword_score(top_words, keyword_scores)

        seg["semantic_score"] = sem_score
        seg["keyword_score"] = kw_score
        seg["quality_score"] = qual_score
        seg["score"] = w_sem * sem_score + w_kw * kw_score + w_qual * qual_score
        seg["matched_words"] = word_list

    return sorted(candidates, key=lambda x: x["score"], reverse=True)


_QUALITY_WORDS = {
    "blurry", "sharp", "noisy", "grainy", "low light", "dark", "overexposed",
    "underexposed", "low contrast", "high contrast", "washed out", "color banding",
    "posterized", "blocky", "compression artifact", "ringing artifact",
    "saturated", "desaturated", "color cast", "flickering",
}


def _quality_keyword_score(
    top_words: list[list],
    keyword_scores: dict[str, float],
) -> float:
    """세그먼트의 top_words 중 화질 단어만 골라 쿼리 유사도 평균을 계산한다."""
    quality_hits = [
        keyword_scores.get(w, 0.0)
        for w, _ in top_words
        if w.lower() in _QUALITY_WORDS
    ]
    if not quality_hits:
        # 화질 단어가 없으면 전체 top_words 점수를 약하게 반영
        all_scores = [keyword_scores.get(w, 0.0) for w, _ in top_words]
        return float(np.mean(all_scores)) * 0.5 if all_scores else 0.0
    return float(np.mean(quality_hits))
