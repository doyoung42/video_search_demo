"""FAISS 듀얼 인덱스 관리 (semantic / quality)."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    def __init__(self, db_dir: Path) -> None:
        self._db_dir = db_dir
        self._semantic_path = db_dir / "semantic.index"
        self._quality_path = db_dir / "quality.index"
        self._semantic: faiss.Index | None = None
        self._quality: faiss.Index | None = None
        self._semantic_count = 0
        self._quality_count = 0

    def load(self) -> None:
        if self._semantic_path.exists():
            self._semantic = faiss.read_index(str(self._semantic_path))
            self._semantic_count = self._semantic.ntotal
        if self._quality_path.exists():
            self._quality = faiss.read_index(str(self._quality_path))
            self._quality_count = self._quality.ntotal

    def _ensure_semantic(self, dim: int) -> None:
        if self._semantic is None:
            self._semantic = faiss.IndexFlatIP(dim)

    def _ensure_quality(self, dim: int) -> None:
        if self._quality is None:
            self._quality = faiss.IndexFlatL2(dim)

    def add_semantic(self, embedding: np.ndarray) -> int:
        """임베딩을 추가하고 행 번호(index 내 위치)를 반환한다."""
        self._ensure_semantic(embedding.shape[0])
        self._semantic.add(embedding.reshape(1, -1).astype(np.float32))
        idx = self._semantic_count
        self._semantic_count += 1
        return idx

    def add_quality(self, vector: np.ndarray) -> int:
        self._ensure_quality(vector.shape[0])
        self._quality.add(vector.reshape(1, -1).astype(np.float32))
        idx = self._quality_count
        self._quality_count += 1
        return idx

    def save(self) -> None:
        self._db_dir.mkdir(parents=True, exist_ok=True)
        if self._semantic is not None:
            faiss.write_index(self._semantic, str(self._semantic_path))
        if self._quality is not None:
            faiss.write_index(self._quality, str(self._quality_path))

    def search_semantic(self, query: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray]:
        """(scores, indices) — 인덱스 내 행 번호 기준."""
        if self._semantic is None or self._semantic.ntotal == 0:
            return np.array([]), np.array([])
        q = query.reshape(1, -1).astype(np.float32)
        scores, indices = self._semantic.search(q, min(top_n, self._semantic.ntotal))
        return scores[0], indices[0]

    def search_quality(self, query: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray]:
        """(distances, indices) — L2 거리, 작을수록 유사."""
        if self._quality is None or self._quality.ntotal == 0:
            return np.array([]), np.array([])
        q = query.reshape(1, -1).astype(np.float32)
        dists, indices = self._quality.search(q, min(top_n, self._quality.ntotal))
        return dists[0], indices[0]

    def get_semantic_vector(self, idx: int) -> np.ndarray | None:
        """인덱스 내 특정 행의 semantic 벡터를 복원한다."""
        if self._semantic is None or idx < 0 or idx >= self._semantic.ntotal:
            return None
        v = np.zeros(self._semantic.d, dtype=np.float32)
        self._semantic.reconstruct(int(idx), v)
        return v
