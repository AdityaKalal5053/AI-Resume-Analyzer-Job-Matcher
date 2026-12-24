"""Pretrained deep-learning semantic embedding wrappers."""

from resume_matcher.embeddings.chunking import (
    DEFAULT_CHUNK_WORDS,
    DEFAULT_MAX_CHUNKS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TOKEN_SAFETY_MARGIN,
    TextChunk,
    chunk_text,
    chunk_text_by_tokens,
)
from resume_matcher.embeddings.encoder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MAX_CACHE_SIZE,
    EmbeddingEncoder,
    EmbeddingError,
    ModelNotAvailableError,
    cosine_similarity_matrix,
    cosine_similarity_vectors,
    normalize_model_name,
)

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CHUNK_WORDS",
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_MAX_CACHE_SIZE",
    "DEFAULT_MAX_CHUNKS",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_OVERLAP_TOKENS",
    "DEFAULT_OVERLAP_WORDS",
    "DEFAULT_TOKEN_SAFETY_MARGIN",
    "EmbeddingEncoder",
    "EmbeddingError",
    "ModelNotAvailableError",
    "TextChunk",
    "chunk_text",
    "chunk_text_by_tokens",
    "cosine_similarity_matrix",
    "cosine_similarity_vectors",
    "normalize_model_name",
]
