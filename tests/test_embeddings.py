"""Offline unit/integration tests and gated live smoke tests for Phase 3D embeddings."""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from resume_matcher.config import SAMPLES_DIR
from resume_matcher.embeddings import (
    DEFAULT_CHUNK_WORDS,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MAX_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TOKEN_SAFETY_MARGIN,
    EmbeddingEncoder,
    EmbeddingError,
    ModelNotAvailableError,
    chunk_text,
    chunk_text_by_tokens,
    cosine_similarity_matrix,
    cosine_similarity_vectors,
    normalize_model_name,
)
from resume_matcher.nlp import enrich_parsed_resume, parse_job_description
from resume_matcher.parsers import parse_resume_file


class _FakeTokenizer:
    """Deterministic offline tokenizer fake supporting special tokens & subword expansion."""

    model_max_length = 512  # Intentionally larger than encoder max_seq_length=256.

    def __init__(self, *, tokens_per_word: dict[str, int] | None = None) -> None:
        self.tokens_per_word = tokens_per_word or {}
        self._id_to_piece: dict[int, str] = {}
        self._piece_to_id: dict[str, int] = {}
        self._next_id = 10

    def _intern(self, piece: str) -> int:
        if piece not in self._piece_to_id:
            self._piece_to_id[piece] = self._next_id
            self._id_to_piece[self._next_id] = piece
            self._next_id += 1
        return self._piece_to_id[piece]

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 3 if pair else 2

    def _tokenize_word(self, word: str) -> list[int]:
        if word in self.tokens_per_word:
            n = self.tokens_per_word[word]
            return [self._intern(f"{word}#{i}") for i in range(n)]
        # Approximate punctuation-heavy words expanding into multiple pieces.
        if any(ch in word for ch in "/+-@#.:"):
            return [self._intern(f"{word}#{i}") for i in range(3)]
        return [self._intern(word)]

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
    ) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            ids.extend(self._tokenize_word(word))
        if add_special_tokens:
            return [101, *ids, 102]
        return ids

    def __call__(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
    ) -> dict[str, list[list[int]]]:
        return {
            "input_ids": [
                self.encode(t, add_special_tokens=add_special_tokens, truncation=truncation)
                for t in texts
            ]
        }

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        pieces = [self._id_to_piece[i] for i in ids if i in self._id_to_piece]
        return " ".join(pieces)


class _FakeSentenceTransformer:
    """Deterministic offline encoder fake returning unnormalized 384-d vectors."""

    def __init__(
        self,
        dim: int = DEFAULT_EMBEDDING_DIM,
        *,
        tokenizer: _FakeTokenizer | None = None,
        max_seq_length: int = 256,
    ) -> None:
        self.dim = dim
        if tokenizer is not None:
            self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.calls: list[list[str]] = []
        self.batch_sizes: list[int] = []
        self.devices: list[str] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        device: str = "cpu",
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        assert convert_to_numpy is True
        assert normalize_embeddings is True
        assert show_progress_bar is False
        self.calls.append(list(sentences))
        self.batch_sizes.append(batch_size)
        self.devices.append(device)

        rows: list[np.ndarray] = []
        for text in sentences:
            vec = np.zeros((self.dim,), dtype=np.float32)
            lower = text.lower()
            if "python" in lower or "scikit" in lower or "machine learning" in lower:
                vec[0] += 3.0
            if "sql" in lower or "data" in lower:
                vec[1] += 2.0
            if "marketing" in lower or "campaign" in lower or "brand" in lower:
                vec[2] += 4.0
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            for i in range(3, 19):
                vec[i] = (digest[i] / 255.0) * 0.25
            rows.append(vec)
        return np.vstack(rows)


def _make_fake_loader(
    backend: _FakeSentenceTransformer,
) -> tuple[object, list[tuple[str, str, bool, str | None]]]:
    load_events: list[tuple[str, str, bool, str | None]] = []

    def _loader(model_name: str, device: str, local_files_only: bool, cache_folder: str | None):
        load_events.append((model_name, device, local_files_only, cache_folder))
        return backend

    return _loader, load_events


def test_normalize_model_name_and_defaults() -> None:
    assert DEFAULT_CHUNK_WORDS == 120
    assert DEFAULT_OVERLAP_WORDS == 24
    assert DEFAULT_MAX_TOKENS == 256
    assert DEFAULT_OVERLAP_TOKENS == 48
    assert DEFAULT_TOKEN_SAFETY_MARGIN == 6

    assert normalize_model_name("all-MiniLM-L6-v2") == "sentence-transformers/all-MiniLM-L6-v2"
    assert (
        normalize_model_name("sentence-transformers/all-MiniLM-L6-v2")
        == "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert normalize_model_name(" custom-model ") == "sentence-transformers/custom-model"
    assert normalize_model_name("org/my-model") == "org/my-model"
    with pytest.raises(ValueError):
        normalize_model_name("   ")


def test_chunk_text_word_defaults_and_edge_cases() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []

    # Default fallback is now 120 words / 24 overlap (stride 96).
    default_sample = " ".join(f"w{i}" for i in range(250))
    def_chunks = chunk_text(default_sample)
    assert len(def_chunks) == 3
    assert def_chunks[0].start_word == 0 and def_chunks[0].end_word == 120
    assert def_chunks[1].start_word == 96 and def_chunks[1].end_word == 216
    assert def_chunks[0].text.split()[-24:] == def_chunks[1].text.split()[:24]
    assert def_chunks[0].token_count is None

    # Explicit 160 / 32 still supported for backwards compatibility.
    medium = " ".join(f"w{i}" for i in range(350))
    med_chunks = chunk_text(medium, chunk_words=160, overlap_words=32)
    assert len(med_chunks) == 3
    assert med_chunks[0].end_word == 160
    assert med_chunks[1].start_word == 128

    # Tiny leftover tail (< overlap_words // 2 = 16) folds into previous chunk.
    tail_text = " ".join(f"w{i}" for i in range(170))
    tail_chunks = chunk_text(tail_text, chunk_words=160, overlap_words=32)
    assert len(tail_chunks) == 1
    assert tail_chunks[0].word_count == 170

    # Hard max_chunks cap.
    huge = " ".join(f"w{i}" for i in range(5200))
    assert len(chunk_text(huge, chunk_words=120, overlap_words=24, max_chunks=4)) == 4

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_words=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_words=100, overlap_words=100)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_words=100, overlap_words=-1)
    with pytest.raises(ValueError):
        chunk_text("hello", max_chunks=0)


def test_chunk_text_by_tokens_budget_overlap_and_giant_token() -> None:
    tok = _FakeTokenizer()
    assert chunk_text_by_tokens("", tok) == []
    assert chunk_text_by_tokens("   \t\n ", tok) == []

    # Dense punctuation-heavy words (3 tokens/word in fake tokenizer) must stay <= 248 content tokens.
    dense = " ".join(f"skill/{i}+net" for i in range(200))
    chunks = chunk_text_by_tokens(dense, tok, max_tokens=256, overlap_tokens=48, safety_margin=6)
    assert len(chunks) > 2
    for idx, ch in enumerate(chunks):
        assert ch.index == idx
        total_with_special = len(tok.encode(ch.text, add_special_tokens=True, truncation=False))
        assert total_with_special <= 256
        assert ch.token_count is not None
        assert ch.token_count <= 248

    # Giant single unbroken token (> 248 tokens) must split cleanly without truncation/hang.
    giant_tok = _FakeTokenizer(tokens_per_word={"SUPERLONGURL": 600})
    giant_chunks = chunk_text_by_tokens(
        "intro SUPERLONGURL outro",
        giant_tok,
        max_tokens=256,
        overlap_tokens=48,
        safety_margin=6,
    )
    assert len(giant_chunks) >= 3
    for ch in giant_chunks:
        actual_total = len(giant_tok.encode(ch.text, add_special_tokens=True, truncation=False))
        assert actual_total <= 256

    # Invalid parameter validation.
    with pytest.raises(ValueError):
        chunk_text_by_tokens("hi", tok, max_tokens=0)
    with pytest.raises(ValueError):
        chunk_text_by_tokens("hi", tok, max_tokens=8, safety_margin=8)
    with pytest.raises(ValueError):
        chunk_text_by_tokens("hi", tok, max_tokens=256, overlap_tokens=250, safety_margin=6)
    with pytest.raises(ValueError):
        chunk_text_by_tokens("hi", tok, max_chunks=0)


def test_chunk_text_by_tokens_tiny_tail_never_overflows() -> None:
    tok = _FakeTokenizer()
    # 247 normal words + 5 normal words = 252 tokens (> 248 budget); tail must NOT overflow chunk 0.
    text = " ".join(f"w{i}" for i in range(252))
    chunks = chunk_text_by_tokens(text, tok, max_tokens=256, overlap_tokens=48, safety_margin=6)
    assert len(chunks) == 2
    for ch in chunks:
        assert len(tok.encode(ch.text, add_special_tokens=True, truncation=False)) <= 256

    # If the tail fits within remaining slack, it folds cleanly into chunk 0.
    fit_text = " ".join(f"w{i}" for i in range(245))
    fit_chunks = chunk_text_by_tokens(fit_text, tok, max_tokens=256, overlap_tokens=48, safety_margin=6)
    assert len(fit_chunks) == 1
    assert fit_chunks[0].token_count == 245


def test_encoder_uses_tokenizer_chunking_and_respects_max_seq_length() -> None:
    tok = _FakeTokenizer()
    backend = _FakeSentenceTransformer(tokenizer=tok, max_seq_length=256)
    loader, events = _make_fake_loader(backend)
    encoder = EmbeddingEncoder(
        model_name="all-MiniLM-L6-v2",
        max_tokens=512,  # Intentionally larger than backend.max_seq_length=256.
        overlap_tokens=48,
        token_safety_margin=6,
        model_loader=loader,  # type: ignore[arg-type]
    )
    assert not encoder.is_loaded
    assert events == []

    dense_resume = " ".join(f"tech/{i}+api" for i in range(180))  # 540 tokens in fake tokenizer
    vec = encoder.encode_document(dense_resume)
    assert encoder.is_loaded
    assert len(events) == 1
    assert vec.shape == (DEFAULT_EMBEDDING_DIM,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    # Every chunk sent to backend.encode must respect backend.max_seq_length=256, not 512.
    sent_chunks = backend.calls[0]
    assert len(sent_chunks) >= 3
    for chunk_str in sent_chunks:
        assert len(tok.encode(chunk_str, add_special_tokens=True, truncation=False)) <= 256

    # Repeat call hits cache without reloading or re-encoding.
    encoder.encode_document(dense_resume)
    assert len(backend.calls) == 1
    assert encoder.cache_info()["hits"] == 1


def test_lazy_loading_batching_and_word_fallback_without_tokenizer() -> None:
    backend = _FakeSentenceTransformer()  # No .tokenizer attribute -> fallback to 120/24 words.
    loader, events = _make_fake_loader(backend)
    encoder = EmbeddingEncoder(
        model_name="all-MiniLM-L6-v2",
        batch_size=16,
        chunk_words=120,
        overlap_words=24,
        local_files_only=True,
        model_loader=loader,  # type: ignore[arg-type]
    )
    assert not encoder.is_loaded
    assert events == []

    doc_short = "Python scikit-learn machine learning pipelines and SQL analytics"
    doc_long = " ".join(["python data engineering"] * 120)  # 360 words -> multiple chunks
    result = encoder.encode_documents([doc_short, doc_long])

    assert encoder.is_loaded
    assert len(events) == 1
    assert events[0][0] == "sentence-transformers/all-MiniLM-L6-v2"
    assert events[0][1] == "cpu"
    assert events[0][2] is True
    assert result.shape == (2, DEFAULT_EMBEDDING_DIM)
    assert result.dtype == np.float32
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=1e-5)
    assert len(backend.calls) == 1
    assert len(backend.calls[0]) > 2
    assert backend.batch_sizes == [16]
    assert backend.devices == ["cpu"]


def test_lru_cache_sha256_keys_isolation_and_no_disk_writes(tmp_path: Path) -> None:
    backend = _FakeSentenceTransformer()
    loader, _ = _make_fake_loader(backend)
    encoder = EmbeddingEncoder(
        model_name="all-MiniLM-L6-v2",
        max_cache_size=2,
        cache_folder=tmp_path,
        model_loader=loader,  # type: ignore[arg-type]
    )

    secret_text = "Confidential candidate resume text with Python and SQL"
    v1 = encoder.encode_document(secret_text)
    v2 = encoder.encode_document(secret_text)
    assert np.allclose(v1, v2)
    assert len(backend.calls) == 1
    assert encoder.cache_info() == {"hits": 1, "misses": 1, "size": 1, "maxsize": 2}

    for key in encoder._cache:
        assert secret_text not in repr(key)
        assert "Confidential" not in repr(key)

    v1[0] = 999.0
    assert not np.isclose(encoder.encode_document(secret_text)[0], 999.0)

    encoder.encode_document("Second distinct document about marketing")
    encoder.encode_document("Third distinct document about finance")
    assert encoder.cache_info()["size"] == 2
    assert list(tmp_path.iterdir()) == []

    encoder.clear_cache()
    assert encoder.cache_info() == {"hits": 0, "misses": 0, "size": 0, "maxsize": 2}

    # Verify token-mode and word-mode keys never collide.
    k_tok = encoder._make_document_cache_key("abc")
    word_enc = EmbeddingEncoder(use_tokenizer_chunking=False, model_loader=loader)  # type: ignore[arg-type]
    k_word = word_enc._make_document_cache_key("abc")
    assert k_tok != k_word


def test_encode_texts_empty_and_cosine_helpers() -> None:
    backend = _FakeSentenceTransformer()
    loader, _ = _make_fake_loader(backend)
    encoder = EmbeddingEncoder(model_loader=loader)  # type: ignore[arg-type]

    assert encoder.encode_texts([]).shape == (0, DEFAULT_EMBEDDING_DIM)
    assert encoder.encode_documents([]).shape == (0, DEFAULT_EMBEDDING_DIM)

    zero_vec = encoder.encode_document("   ")
    assert zero_vec.shape == (DEFAULT_EMBEDDING_DIM,)
    assert np.allclose(zero_vec, 0.0)
    assert cosine_similarity_vectors(zero_vec, np.ones((DEFAULT_EMBEDDING_DIM,))) == 0.0

    vecs = encoder.encode_texts(["Python SQL", "Python SQL", "Marketing campaign"])
    assert vecs.shape == (3, DEFAULT_EMBEDDING_DIM)
    assert len(backend.calls[0]) == 2

    sim_mat = cosine_similarity_matrix(vecs, vecs)
    assert sim_mat.shape == (3, 3)
    assert np.allclose(np.diag(sim_mat), 1.0, atol=1e-5)
    assert sim_mat[0, 1] == pytest.approx(1.0, abs=1e-5)


def test_error_handling_and_parameter_validation() -> None:
    def _failing_loader(model_name: str, device: str, local_files_only: bool, cache_folder: str | None):
        raise OSError("model not cached locally")

    offline_enc = EmbeddingEncoder(local_files_only=True, model_loader=_failing_loader)
    with pytest.raises(ModelNotAvailableError, match="not cached locally"):
        offline_enc.encode_document("hello world")

    class _BadDimBackend:
        def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
            return np.ones((len(sentences), 16), dtype=np.float32)

    bad_dim_enc = EmbeddingEncoder(
        embedding_dim=DEFAULT_EMBEDDING_DIM,
        model_loader=lambda *args: _BadDimBackend(),
    )
    with pytest.raises(EmbeddingError, match="dimension 384"):
        bad_dim_enc.encode_document("hello")

    class _NanBackend:
        def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
            out = np.ones((len(sentences), DEFAULT_EMBEDDING_DIM), dtype=np.float32)
            out[0, 0] = np.nan
            return out

    nan_enc = EmbeddingEncoder(model_loader=lambda *args: _NanBackend())
    with pytest.raises(EmbeddingError, match="non-finite"):
        nan_enc.encode_document("hello")

    with pytest.raises(ValueError, match="CPU"):
        EmbeddingEncoder(device="cuda")
    with pytest.raises(ValueError):
        EmbeddingEncoder(batch_size=0)
    with pytest.raises(ValueError):
        EmbeddingEncoder(max_cache_size=-1)
    with pytest.raises(ValueError):
        EmbeddingEncoder(max_tokens=0)
    with pytest.raises(ValueError):
        EmbeddingEncoder(overlap_tokens=256, max_tokens=256)
    with pytest.raises(ValueError):
        EmbeddingEncoder(token_safety_margin=-1)


def test_pipeline_integration_mocked_encoder_on_synthetic_samples() -> None:
    backend = _FakeSentenceTransformer(tokenizer=_FakeTokenizer(), max_seq_length=256)
    loader, _ = _make_fake_loader(backend)
    encoder = EmbeddingEncoder(model_loader=loader)  # type: ignore[arg-type]

    res_ml = enrich_parsed_resume(
        parse_resume_file(SAMPLES_DIR / "resumes" / "01_data_scientist_strong.txt")
    )
    res_mkt = enrich_parsed_resume(
        parse_resume_file(SAMPLES_DIR / "resumes" / "08_marketing_mismatch_with_fictional_pii.txt")
    )
    jd_ml = parse_job_description(
        (SAMPLES_DIR / "jobs" / "01_ml_engineer.txt").read_text(encoding="utf-8")
    )

    v_res_ml, v_res_mkt, v_jd = encoder.encode_documents(
        [res_ml.clean_text, res_mkt.clean_text, jd_ml.clean_text]
    )
    assert cosine_similarity_vectors(v_res_ml, v_jd) > cosine_similarity_vectors(v_res_mkt, v_jd)


@pytest.mark.slow
@pytest.mark.skipif(
    os.getenv("RUN_SLOW_EMBEDDING_TESTS") != "1",
    reason="Live all-MiniLM-L6-v2 smoke test requires RUN_SLOW_EMBEDDING_TESTS=1 and local cache.",
)
def test_live_minilm_tokenizer_chunking_and_zero_truncation() -> None:
    """Verify all 8 synthetic resumes and dense skills/URL stress samples stay <= 256 tokens."""
    encoder = EmbeddingEncoder(model_name="all-MiniLM-L6-v2", device="cpu", local_files_only=True)
    encoder.load()
    tok = encoder._model.tokenizer  # type: ignore[union-attr]
    max_seq = encoder._model.max_seq_length  # type: ignore[union-attr]
    assert max_seq == 256

    # Check all 8 synthetic resumes + dense technical skills/URL stress text.
    sample_texts: list[tuple[str, str]] = [
        (p.name, parse_resume_file(p).clean_text)
        for p in sorted((SAMPLES_DIR / "resumes").glob("*.txt"))
    ]
    dense_skills = (
        "scikit-learn, all-MiniLM-L6-v2, PostgreSQL, C++, C#, .NET, Node.js, "
        "Next.js, CI/CD, TLS/SSL, TCP/IP, PyTorch, NDCG@5, https://example.com/a/b/c "
    ) * 20
    sample_texts.append(("dense_skills_stress", dense_skills))
    giant_url = "prefix " + ("a/b/c/d/" * 120) + " suffix"
    sample_texts.append(("giant_unbroken_url", giant_url))

    for label, text in sample_texts:
        chunks = chunk_text_by_tokens(
            text,
            tok,
            max_tokens=max_seq,
            overlap_tokens=DEFAULT_OVERLAP_TOKENS,
            safety_margin=DEFAULT_TOKEN_SAFETY_MARGIN,
        )
        assert chunks, f"No chunks produced for {label}"
        for ch in chunks:
            encoded_len = len(tok.encode(ch.text, add_special_tokens=True, truncation=False))
            assert encoded_len <= max_seq, (
                f"{label} chunk {ch.index} exceeded {max_seq} tokens: {encoded_len}"
            )

    # Encode synthetic pair + stress texts and assert zero truncation warnings.
    res_ml = parse_resume_file(SAMPLES_DIR / "resumes" / "01_data_scientist_strong.txt")
    res_mkt = parse_resume_file(
        SAMPLES_DIR / "resumes" / "08_marketing_mismatch_with_fictional_pii.txt"
    )
    jd_ml = parse_job_description(
        (SAMPLES_DIR / "jobs" / "01_ml_engineer.txt").read_text(encoding="utf-8")
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vecs = encoder.encode_documents(
            [res_ml.clean_text, res_mkt.clean_text, jd_ml.clean_text, dense_skills, giant_url]
        )
    trunc_warnings = [
        str(w.message) for w in caught if "longer than the specified maximum sequence length" in str(w.message)
    ]
    assert trunc_warnings == [], f"Unexpected truncation warnings: {trunc_warnings}"
    assert vecs.shape == (5, 384)
    assert np.all(np.isfinite(vecs))
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert cosine_similarity_vectors(vecs[0], vecs[2]) > cosine_similarity_vectors(
        vecs[1], vecs[2]
    )
