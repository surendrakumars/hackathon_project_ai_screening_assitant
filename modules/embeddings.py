"""Lightweight text similarity without downloading an embedding model."""

import math
import re
from collections import Counter
from typing import Dict, List

from .constants import DEFAULT_SCORE


class EmbeddingGenerator:
    """Token-frequency vectors used for fast local resume ranking."""

    @staticmethod
    def generate_embedding(text: str) -> Dict[str, int]:
        words = re.findall(r"[a-z0-9+#.]{2,}", (text or "").lower())
        return dict(Counter(words))

    def generate_embeddings_batch(self, texts: List[str]) -> List[Dict[str, int]]:
        return [self.generate_embedding(text) for text in texts]

    @staticmethod
    def compute_cosine_similarity(embedding1: Dict[str, int], embedding2: Dict[str, int]) -> float:
        if not embedding1 or not embedding2:
            return DEFAULT_SCORE
        dot = sum(value * embedding2.get(word, 0) for word, value in embedding1.items())
        norm1 = math.sqrt(sum(value * value for value in embedding1.values()))
        norm2 = math.sqrt(sum(value * value for value in embedding2.values()))
        return max(0.0, min(1.0, dot / (norm1 * norm2))) if norm1 and norm2 else DEFAULT_SCORE

    def compute_similarity_scores(self, resume_embeddings, jd_embedding):
        return [self.compute_cosine_similarity(embedding, jd_embedding) for embedding in resume_embeddings]

    @staticmethod
    def get_similarity_percentage(similarity: float) -> float:
        return round(similarity * 100, 2)
