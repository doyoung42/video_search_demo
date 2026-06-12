"""자연어 쿼리 → semantic 벡터 + keyword 점수 변환."""

from __future__ import annotations

import numpy as np

from src.indexing.semantic_extractor import SemanticExtractor


def parse_query(
    query: str,
    extractor: SemanticExtractor,
) -> tuple[np.ndarray, dict[str, float]]:
    """쿼리를 CLIP 텍스트 임베딩과 word bag 유사도 점수로 변환한다.

    Args:
        query: 자연어 검색어
        extractor: 이미 초기화된 SemanticExtractor (CLIP 모델 공유)

    Returns:
        semantic_vec: shape (512,) float32, L2-normalized
        keyword_scores: {word: cosine_similarity} — word bag 전체 단어
    """
    sem_vec = extractor.encode_text(query)
    scores = extractor.word_embeddings @ sem_vec
    keyword_scores = {w: float(s) for w, s in zip(extractor.words, scores)}
    return sem_vec, keyword_scores
