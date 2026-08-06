"""
Embeddings module for generating semantic embeddings and computing similarity.
Uses sentence-transformers for embedding generation and cosine similarity.
"""

from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from .constants import EMBEDDING_MODEL, DEFAULT_SCORE


class EmbeddingGenerator:
    """Generator for semantic embeddings using sentence-transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """
        Initialize the embedding generator.

        Args:
            model_name: Name of the sentence-transformers model
        """
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Input text to embed

        Returns:
            Embedding vector as numpy array
        """
        if not text or not text.strip():
            return np.zeros(384)  # Default dimension for all-MiniLM-L6-v2

        embedding = self.model.encode(text, show_progress_bar=False)
        return embedding

    def generate_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of input texts to embed

        Returns:
            Embedding vectors as numpy array
        """
        if not texts:
            return np.array([]).reshape(0, 384)

        valid_texts = [text if text and text.strip() else "" for text in texts]
        embeddings = self.model.encode(valid_texts, show_progress_bar=False)
        return embeddings

    def compute_cosine_similarity(self, embedding1: np.ndarray, 
                                   embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score (0 to 1)
        """
        if embedding1.size == 0 or embedding2.size == 0:
            return DEFAULT_SCORE

        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return DEFAULT_SCORE

        similarity = dot_product / (norm1 * norm2)
        return float(max(0, min(1, similarity)))

    def compute_similarity_scores(self, resume_embeddings: List[np.ndarray],
                                   jd_embedding: np.ndarray) -> List[float]:
        """
        Compute similarity scores for multiple resumes against JD.

        Args:
            resume_embeddings: List of resume embedding vectors
            jd_embedding: Job description embedding vector

        Returns:
            List of similarity scores
        """
        scores = []
        for resume_emb in resume_embeddings:
            score = self.compute_cosine_similarity(resume_emb, jd_embedding)
            scores.append(score)
        return scores

    def get_similarity_percentage(self, similarity: float) -> float:
        """
        Convert similarity score to percentage.

        Args:
            similarity: Cosine similarity score (0 to 1)

        Returns:
            Similarity as percentage (0 to 100)
        """
        return round(similarity * 100, 2)
