"""Lazy, CPU-only, batched Sentence-Transformer embedding wrapper with LRU cache.

Privacy invariants:
- In-memory LRU cache is keyed strictly by SHA-256 hash of input text (never raw text).
- Neither raw resume text nor embedding vectors are ever written to disk.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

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

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_CACHE_SIZE = 512

_SHORT_NAME_PREFIXES: dict[str, str] = {
    "all-minilm-l6-v2": "sentence-transformers/all-MiniLM-L6-v2",
}

_CacheKey = tuple[str, str, str, str, int, int, int, int | None]


class EmbeddingError(RuntimeError):
    """Base error raised for embedding encoding or validation failures."""


class ModelNotAvailableError(EmbeddingError):
    """Raised when the embedding model cannot be loaded (e.g. missing local cache)."""


class _EncodeBackend(Protocol):
    """Minimal protocol satisfied by SentenceTransformer and offline test fakes."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = ...,
        device: str = ...,
        convert_to_numpy: bool = ...,
        normalize_embeddings: bool = ...,
        show_progress_bar: bool = ...,
    ) -> np.ndarray: ...


ModelLoader = Callable[[str, str, bool, str | None], _EncodeBackend]


def normalize_model_name(model_name: str) -> str:
    """Canonicalize short Sentence-Transformer names for consistent cache keys."""
    cleaned = model_name.strip()
    if not cleaned:
        raise ValueError("embedding model_name must not be empty.")
    lower = cleaned.lower()
    if lower in _SHORT_NAME_PREFIXES:
        return _SHORT_NAME_PREFIXES[lower]
    if "/" not in cleaned:
        return f"sentence-transformers/{cleaned}"
    return cleaned


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """Defensively L2-normalize rows of a 2D float32 array, leaving zero rows zero."""
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = np.where(norms > 1e-12, arr / safe_norms, 0.0)
    return normalized.astype(np.float32, copy=False)


def _default_model_loader(
    model_name: str,
    device: str,
    local_files_only: bool,
    cache_folder: str | None,
) -> _EncodeBackend:
    """Lazily import sentence_transformers and load model on CPU without eager global import."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ModelNotAvailableError(
            "sentence-transformers is not installed in this environment."
        ) from exc

    kwargs: dict[str, Any] = {"device": device}
    if cache_folder is not None:
        kwargs["cache_folder"] = cache_folder
    if local_files_only:
        kwargs["local_files_only"] = True

    try:
        return SentenceTransformer(model_name, **kwargs)
    except Exception as exc:  # pragma: no cover - exercised via injected failing loader
        cache_hint = cache_folder or "default Hugging Face cache"
        raise ModelNotAvailableError(
            f"Unable to load embedding model {model_name!r} on {device!r} "
            f"(local_files_only={local_files_only}, cache={cache_hint}): {exc}"
        ) from exc


def cosine_similarity_vectors(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors (returns 0.0 for zero vectors)."""
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Vector shape mismatch: {a.shape} vs {b.shape}")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(sim, -1.0, 1.0))


def cosine_similarity_matrix(matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix between two 2D embedding matrices."""
    a = np.asarray(matrix_a, dtype=np.float32)
    b = np.asarray(matrix_b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got shapes {a.shape} and {b.shape}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Embedding dim mismatch: {a.shape[1]} vs {b.shape[1]}")
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.empty((a.shape[0], b.shape[0]), dtype=np.float32)
    norm_a = _l2_normalize_matrix(a)
    norm_b = _l2_normalize_matrix(b)
    return np.clip(norm_a @ norm_b.T, -1.0, 1.0).astype(np.float32, copy=False)


class EmbeddingEncoder:
    """CPU-only semantic embedding encoder with lazy loading, chunking, and SHA-256 LRU cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = DEFAULT_BATCH_SIZE,
        chunk_words: int = DEFAULT_CHUNK_WORDS,
        overlap_words: int = DEFAULT_OVERLAP_WORDS,
        max_chunks: int | None = DEFAULT_MAX_CHUNKS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
        token_safety_margin: int = DEFAULT_TOKEN_SAFETY_MARGIN,
        use_tokenizer_chunking: bool = True,
        max_cache_size: int = DEFAULT_MAX_CACHE_SIZE,
        embedding_dim: int | None = DEFAULT_EMBEDDING_DIM,
        local_files_only: bool = False,
        cache_folder: str | Path | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        if device.strip().lower() != "cpu":
            raise ValueError(f"Only CPU inference ('cpu') is supported, got {device!r}.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if chunk_words <= 0:
            raise ValueError(f"chunk_words must be > 0, got {chunk_words}")
        if overlap_words < 0 or overlap_words >= chunk_words:
            raise ValueError(
                f"overlap_words must satisfy 0 <= overlap_words < chunk_words, "
                f"got overlap_words={overlap_words}, chunk_words={chunk_words}"
            )
        if max_chunks is not None and max_chunks <= 0:
            raise ValueError(f"max_chunks must be > 0 or None, got {max_chunks}")
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be > 0, got {max_tokens}")
        if token_safety_margin < 0:
            raise ValueError(f"token_safety_margin must be >= 0, got {token_safety_margin}")
        if overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError(
                f"overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens, "
                f"got overlap_tokens={overlap_tokens}, max_tokens={max_tokens}"
            )
        if max_cache_size < 0:
            raise ValueError(f"max_cache_size must be >= 0, got {max_cache_size}")
        if embedding_dim is not None and embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0 or None, got {embedding_dim}")

        self.model_name = normalize_model_name(model_name)
        self.device = "cpu"
        self.batch_size = batch_size
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.max_chunks = max_chunks
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.token_safety_margin = token_safety_margin
        self.use_tokenizer_chunking = use_tokenizer_chunking
        self.max_cache_size = max_cache_size
        self.embedding_dim = embedding_dim
        self.local_files_only = local_files_only
        self.cache_folder = str(cache_folder) if cache_folder is not None else None
        self._model_loader: ModelLoader = model_loader or _default_model_loader
        self._model: _EncodeBackend | None = None

        self._cache: OrderedDict[_CacheKey, np.ndarray] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying model backend has been loaded."""
        return self._model is not None

    def load(self) -> None:
        """Explicitly load the embedding model once (lazy-called on first encode)."""
        if self._model is not None:
            return
        try:
            self._model = self._model_loader(
                self.model_name,
                self.device,
                self.local_files_only,
                self.cache_folder,
            )
        except ModelNotAvailableError:
            raise
        except Exception as exc:
            raise ModelNotAvailableError(
                f"Failed to load embedding model {self.model_name!r}: {exc}"
            ) from exc

    def _effective_max_tokens(self) -> int:
        """Cap configured max_tokens by model.max_seq_length (never tokenizer.model_max_length)."""
        model_max = getattr(self._model, "max_seq_length", None)
        if isinstance(model_max, int) and model_max > 0:
            return min(self.max_tokens, model_max)
        return self.max_tokens

    def _chunk_document(self, normalized_text: str) -> list[TextChunk]:
        """Chunk using model tokenizer when available; fall back to 120/24 word chunking."""
        tokenizer = getattr(self._model, "tokenizer", None) if self.use_tokenizer_chunking else None
        if tokenizer is not None:
            eff_max = self._effective_max_tokens()
            special_fn = getattr(tokenizer, "num_special_tokens_to_add", None)
            num_special = 2
            if callable(special_fn):
                try:
                    num_special = max(int(special_fn(pair=False)), 0)
                except TypeError:
                    num_special = max(int(special_fn()), 0)
            content_budget = eff_max - num_special - self.token_safety_margin
            if content_budget <= 0:
                raise EmbeddingError(
                    f"Effective max_tokens ({eff_max}) leaves no content budget after "
                    f"special tokens ({num_special}) and safety margin ({self.token_safety_margin})."
                )
            eff_overlap = min(self.overlap_tokens, max(0, content_budget - 1))
            return chunk_text_by_tokens(
                normalized_text,
                tokenizer,
                max_tokens=eff_max,
                overlap_tokens=eff_overlap,
                safety_margin=self.token_safety_margin,
                max_chunks=self.max_chunks,
            )

        return chunk_text(
            normalized_text,
            chunk_words=self.chunk_words,
            overlap_words=self.overlap_words,
            max_chunks=self.max_chunks,
        )

    def _make_document_cache_key(self, text_hash: str) -> _CacheKey:
        if self.use_tokenizer_chunking:
            return (
                self.model_name,
                "document",
                text_hash,
                "tok",
                self.max_tokens,
                self.overlap_tokens,
                self.token_safety_margin,
                self.max_chunks,
            )
        return (
            self.model_name,
            "document",
            text_hash,
            "word",
            self.chunk_words,
            self.overlap_words,
            0,
            self.max_chunks,
        )

    def _get_cached(self, key: _CacheKey) -> np.ndarray | None:
        if self.max_cache_size == 0:
            self._cache_misses += 1
            return None
        cached = self._cache.get(key)
        if cached is None:
            self._cache_misses += 1
            return None
        self._cache.move_to_end(key)
        self._cache_hits += 1
        return cached.copy()

    def _set_cached(self, key: _CacheKey, vector: np.ndarray) -> None:
        if self.max_cache_size == 0:
            return
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = vector.astype(np.float32, copy=True)
        while len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        """Clear all in-memory cached embeddings and reset hit/miss counters."""
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def cache_info(self) -> dict[str, int]:
        """Return non-sensitive cache statistics (no text or hash keys exposed)."""
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "size": len(self._cache),
            "maxsize": self.max_cache_size,
        }

    def _encode_raw_batch(self, strings: list[str]) -> np.ndarray:
        """Run a single batched backend encode call with strict validation and L2 norm."""
        self.load()
        assert self._model is not None

        raw = self._model.encode(
            strings,
            batch_size=self.batch_size,
            device=self.device,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(strings):
            raise EmbeddingError(
                f"Expected 2D embedding array with {len(strings)} rows, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise EmbeddingError("Embedding backend returned non-finite (NaN/Inf) values.")
        if self.embedding_dim is not None and arr.shape[1] != self.embedding_dim:
            raise EmbeddingError(
                f"Expected embedding dimension {self.embedding_dim}, got {arr.shape[1]}."
            )
        if self.embedding_dim is None:
            self.embedding_dim = int(arr.shape[1])
        return _l2_normalize_matrix(arr)

    def _zero_vector(self) -> np.ndarray:
        if self.embedding_dim is None:
            raise EmbeddingError("embedding_dim must be known before producing a zero vector.")
        return np.zeros((self.embedding_dim,), dtype=np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode short texts/snippets without chunking (batched + SHA-256 cached)."""
        if not texts:
            dim = self.embedding_dim or 0
            return np.empty((0, dim), dtype=np.float32)

        keys: list[_CacheKey] = []
        outputs: list[np.ndarray | None] = []
        missing_order: list[_CacheKey] = []
        missing_texts: dict[_CacheKey, str] = {}

        for text in texts:
            normalized = " ".join(text.split())
            if not normalized:
                keys.append((self.model_name, "empty", "", "", 0, 0, 0, None))
                outputs.append(self._zero_vector())
                continue
            key: _CacheKey = (self.model_name, "snippet", _hash_text(normalized), "none", 0, 0, 0, None)
            keys.append(key)
            cached = self._get_cached(key)
            if cached is not None:
                outputs.append(cached)
            else:
                outputs.append(None)
                if key not in missing_texts:
                    missing_texts[key] = normalized
                    missing_order.append(key)

        if missing_order:
            batch_inputs = [missing_texts[k] for k in missing_order]
            encoded = self._encode_raw_batch(batch_inputs)
            for key, vec in zip(missing_order, encoded, strict=True):
                self._set_cached(key, vec)
            for idx, existing in enumerate(outputs):
                if existing is None:
                    outputs[idx] = self._cache[keys[idx]].copy()

        resolved = [vec for vec in outputs if vec is not None]
        return np.vstack(resolved).astype(np.float32, copy=False)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode full resumes/JDs with overlapping chunking and weighted mean pooling."""
        if not texts:
            dim = self.embedding_dim or 0
            return np.empty((0, dim), dtype=np.float32)

        keys: list[_CacheKey] = []
        outputs: list[np.ndarray | None] = []
        missing_order: list[_CacheKey] = []
        missing_texts: dict[_CacheKey, str] = {}

        for text in texts:
            normalized = " ".join(text.split())
            if not normalized:
                keys.append((self.model_name, "empty", "", "", 0, 0, 0, None))
                outputs.append(self._zero_vector())
                continue

            key = self._make_document_cache_key(_hash_text(normalized))
            keys.append(key)
            cached = self._get_cached(key)
            if cached is not None:
                outputs.append(cached)
            else:
                outputs.append(None)
                if key not in missing_texts:
                    missing_texts[key] = normalized
                    missing_order.append(key)

        if missing_order:
            # Lazily load only on cache miss so tokenizer-aware chunking stays lazy.
            self.load()
            flat_texts: list[str] = []
            doc_slices: list[tuple[_CacheKey, int, int, list[int]]] = []
            for key in missing_order:
                chunks = self._chunk_document(missing_texts[key])
                start_idx = len(flat_texts)
                weights: list[int] = []
                for chunk in chunks:
                    flat_texts.append(chunk.text)
                    weights.append(chunk.word_count)
                doc_slices.append((key, start_idx, len(flat_texts), weights))

            encoded_chunks = self._encode_raw_batch(flat_texts)
            for key, start_idx, end_idx, weights in doc_slices:
                chunk_vecs = encoded_chunks[start_idx:end_idx]
                if chunk_vecs.shape[0] == 1:
                    pooled = chunk_vecs[0]
                else:
                    w = np.asarray(weights, dtype=np.float32)[:, None]
                    weighted_mean = np.sum(chunk_vecs * w, axis=0, keepdims=True) / np.sum(w)
                    pooled = _l2_normalize_matrix(weighted_mean)[0]
                self._set_cached(key, pooled)

            for idx, existing in enumerate(outputs):
                if existing is None:
                    outputs[idx] = self._cache[keys[idx]].copy()

        resolved = [vec for vec in outputs if vec is not None]
        return np.vstack(resolved).astype(np.float32, copy=False)

    def encode_document(self, text: str) -> np.ndarray:
        """Encode a single document string returning a (dim,) L2-normalized float32 vector."""
        return self.encode_documents([text])[0]
