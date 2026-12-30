"""Normalized cosine retrieval followed by a multilingual cross-encoder."""
from dataclasses import dataclass, replace
import numpy as np
from .ingestion import Chunk

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
E5_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


@dataclass(frozen=True)
class Candidate:
    chunk: Chunk
    cosine: float
    rerank_score: float | None = None


def normalize_vectors(vectors):
    matrix = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite, nonempty embedding matrix.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid or zero-norm embedding.")
    return matrix / norms


class Retriever:
    def __init__(self, chunks, embedder, backend="faiss", embedding_model=EMBEDDING_MODEL):
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("Cannot index zero chunks.")
        self.embedder = embedder
        self.backend = backend
        self.embedding_model = embedding_model
        # E5 was trained with explicit query / passage prefixes, even for non-English input.
        self.passage_prefix = "passage: " if embedding_model == E5_EMBEDDING_MODEL else ""
        self.query_prefix = "query: " if embedding_model == E5_EMBEDDING_MODEL else ""
        self.embeddings = normalize_vectors(embedder.encode(
            [self.passage_prefix + c.text for c in self.chunks], batch_size=32, convert_to_numpy=True))
        if len(self.embeddings) != len(self.chunks):
            raise ValueError("Embedding count mismatch.")
        if backend == "faiss":
            import faiss
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)
        elif backend != "numpy":
            raise ValueError("backend must be faiss or numpy.")

    def search(self, query, k=10):
        if not query.strip() or not isinstance(k, int) or k < 1:
            raise ValueError("Provide a nonempty query and positive integer k.")
        k = min(k, len(self.chunks))
        q = normalize_vectors(self.embedder.encode([self.query_prefix + query], convert_to_numpy=True))
        if q.shape != (1, self.embeddings.shape[1]):
            raise ValueError("Query embedding dimension mismatch.")
        if self.backend == "faiss":
            scores, indices = self.index.search(q, k)
            scores, indices = scores[0], indices[0]
        else:
            all_scores = self.embeddings @ q[0]
            indices = np.argsort(-all_scores, kind="stable")[:k]
            scores = all_scores[indices]
        return [Candidate(self.chunks[int(i)], float(s)) for i, s in zip(indices, scores)]


def rerank(query, candidates, cross_encoder, k=3):
    if not query.strip() or not isinstance(k, int) or k < 1 or not candidates:
        raise ValueError("Provide a query, nonempty candidates and positive integer k.")
    pairs = [(query, c.chunk.text) for c in candidates]
    scores = np.asarray(cross_encoder.predict(pairs), dtype=float).reshape(-1)
    if len(scores) != len(candidates) or not np.isfinite(scores).all():
        raise ValueError("Invalid reranker scores.")
    ranked = [replace(c, rerank_score=float(s)) for c, s in zip(candidates, scores)]
    return sorted(ranked, key=lambda c: c.rerank_score, reverse=True)[:k]


def build_models(embedding_model=EMBEDDING_MODEL):
    from sentence_transformers import SentenceTransformer, CrossEncoder
    return SentenceTransformer(embedding_model), CrossEncoder(RERANKER_MODEL, max_length=512)
