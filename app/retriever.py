"""Hybrid retrieval: embedding search plus BM25 keyword search, merged with Reciprocal Rank Fusion."""
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from .documents import Chunk

RRF_K = 60


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers: "NGN 15,000!" -> ["ngn", "15", "000"]."""
    cleaned = ""
    for character in text.lower():
        cleaned += character if character.isalnum() else " "
    return cleaned.split()


def unit_length(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so a dot product is the cosine similarity."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def add_rrf_points(points: np.ndarray, scores: np.ndarray) -> None:
    """Add 1 / (RRF_K + rank) to each section, where rank 1 has the highest score."""
    best_first = np.argsort(-scores)
    for rank, position in enumerate(best_first, start=1):
        points[position] += 1 / (RRF_K + rank)


class Retriever:
    def __init__(self, chunks: list[Chunk], model_name: str, cache_dir: str):
        self.chunks = chunks
        texts = [f"{c.doc_title}. {c.heading}. {c.text}" for c in chunks]

        self.embedder = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.section_vectors = unit_length(np.array(list(self.embedder.passage_embed(texts))))

        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, question: str, top_k: int) -> list[Chunk]:
        """Return the top_k sections for the question, best first."""
        question_vector = unit_length(np.array(list(self.embedder.query_embed([question]))))[0]
        meaning_scores = self.section_vectors @ question_vector
        keyword_scores = self.bm25.get_scores(tokenize(question))

        points = np.zeros(len(self.chunks))
        add_rrf_points(points, meaning_scores)
        add_rrf_points(points, keyword_scores)

        best_first = np.argsort(-points)[:top_k]
        return [self.chunks[i] for i in best_first]
