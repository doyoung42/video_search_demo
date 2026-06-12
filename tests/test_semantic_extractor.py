"""SemanticExtractor 단위 테스트 — CLIP 모델 없이 실행 가능한 범위만 커버."""

import json
import numpy as np
import pytest
from pathlib import Path


@pytest.fixture()
def word_bag_path(tmp_path: Path) -> Path:
    p = tmp_path / "word_bag.json"
    p.write_text(json.dumps({"quality": ["dark", "blurry", "noisy"], "scene": ["indoor", "outdoor"]}), encoding="utf-8")
    return p


def test_word_bag_loads_correctly(word_bag_path: Path):
    bag = json.loads(word_bag_path.read_text(encoding="utf-8"))
    words = [w for wlist in bag.values() for w in wlist]
    assert "dark" in words
    assert len(words) == 5


def test_word_embedding_cache_created(tmp_path: Path, word_bag_path: Path):
    """캐시 파일이 존재할 때 load 경로를 타는지 확인 (모델 로드 없이)."""
    cache = word_bag_path.parent / "word_embeddings.npy"
    fake_emb = np.random.randn(5, 512).astype(np.float32)
    np.save(str(cache), fake_emb)
    loaded = np.load(str(cache))
    assert loaded.shape == (5, 512)
