"""CLIP 기반 의미 피처 추출."""

from __future__ import annotations

import json
from pathlib import Path

import clip
import numpy as np
import torch

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SemanticExtractor:
    def __init__(self, word_bag_path: Path, model_name: str = "ViT-B/32", top_k: int = 5) -> None:
        self.top_k = top_k
        self._model, self._preprocess = clip.load(model_name, device=_DEVICE)
        self._model.eval()

        bag: dict = json.loads(word_bag_path.read_text(encoding="utf-8"))
        self._words: list[str] = [w for words in bag.values() for w in words]
        self._word_embeddings = self._load_or_compute_word_embeddings(word_bag_path)

    def _load_or_compute_word_embeddings(self, word_bag_path: Path) -> np.ndarray:
        cache_path = word_bag_path.parent / "word_embeddings.npy"
        if cache_path.exists():
            return np.load(str(cache_path)).astype(np.float32)

        tokens = clip.tokenize(self._words).to(_DEVICE)
        with torch.no_grad():
            embeddings = self._model.encode_text(tokens).float().cpu().numpy()
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        np.save(str(cache_path), embeddings)
        return embeddings

    def extract(self, frame: np.ndarray) -> tuple[np.ndarray, list[tuple[str, float]]]:
        """BGR 프레임 → (512-dim embedding, top-k [(word, score)] ).

        Returns:
            image_embedding: shape (512,) float32, L2-normalized
            top_words: [(word, cosine_similarity), ...]
        """
        from PIL import Image
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        tensor = self._preprocess(img).unsqueeze(0).to(_DEVICE)

        with torch.no_grad():
            emb = self._model.encode_image(tensor).float().cpu().numpy()[0]

        emb /= np.linalg.norm(emb) + 1e-8
        scores = self._word_embeddings @ emb
        top_indices = np.argsort(scores)[::-1][: self.top_k]
        top_words = [(self._words[i], float(scores[i])) for i in top_indices]
        return emb, top_words

    def encode_text(self, text: str) -> np.ndarray:
        """자연어 쿼리 → 512-dim embedding."""
        tokens = clip.tokenize([text]).to(_DEVICE)
        with torch.no_grad():
            emb = self._model.encode_text(tokens).float().cpu().numpy()[0]
        emb /= np.linalg.norm(emb) + 1e-8
        return emb

    @property
    def words(self) -> list[str]:
        return self._words

    @property
    def word_embeddings(self) -> np.ndarray:
        return self._word_embeddings
