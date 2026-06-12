"""각 FAISS 인덱스에서 Top-N 후보를 독립적으로 추출한다."""

from __future__ import annotations

import json

import numpy as np

from src.storage.metadata_db import MetadataDB
from src.storage.vector_store import VectorStore


def retrieve_candidates(
    vector_store: VectorStore,
    metadata_db: MetadataDB,
    semantic_vec: np.ndarray,
    top_n: int = 200,
    quality_vec: np.ndarray | None = None,
) -> list[dict]:
    """두 인덱스에서 후보를 추출하고 union한다.

    Returns:
        [{"segment_id", "video_path", "start_ts", "end_ts",
          "top_words", "quality_json", "sem_emb", "qual_vec",
          "semantic_idx", "quality_idx"}, ...]
    """
    sem_scores, sem_indices = vector_store.search_semantic(semantic_vec, top_n)
    sem_idx_list = [int(i) for i in sem_indices if i >= 0]
    sem_rows = {r["semantic_idx"]: r for r in metadata_db.get_by_semantic_indices(sem_idx_list)}

    qual_idx_list: list[int] = []
    if quality_vec is not None:
        _, qual_indices = vector_store.search_quality(quality_vec, top_n)
        qual_idx_list = [int(i) for i in qual_indices if i >= 0]
    qual_rows = {r["quality_idx"]: r for r in metadata_db.get_by_quality_indices(qual_idx_list)}

    seen: set[str] = set()
    candidates: list[dict] = []

    for row in {**sem_rows, **qual_rows}.values():
        seg_id = row["segment_id"]
        if seg_id in seen:
            continue
        seen.add(seg_id)
        candidates.append({
            "segment_id": seg_id,
            "video_path": row["video_path"],
            "start_ts": row["start_ts"],
            "end_ts": row["end_ts"],
            "top_words": json.loads(row["top_words"] or "[]"),
            "quality_json": json.loads(row["quality_json"] or "{}"),
            "semantic_idx": row["semantic_idx"],
            "quality_idx": row["quality_idx"],
        })

    return candidates
