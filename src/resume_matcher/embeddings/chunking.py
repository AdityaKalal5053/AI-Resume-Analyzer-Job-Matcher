"""Deterministic word-based and tokenizer-aware chunking for token-limited encoders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_CHUNK_WORDS = 120
DEFAULT_OVERLAP_WORDS = 24
DEFAULT_MAX_CHUNKS = 64

DEFAULT_MAX_TOKENS = 256
DEFAULT_OVERLAP_TOKENS = 48
DEFAULT_TOKEN_SAFETY_MARGIN = 6


@dataclass(frozen=True)
class TextChunk:
    """Single chunk preserving original word offsets and optional exact token count."""

    index: int
    text: str
    word_count: int
    start_word: int
    end_word: int
    token_count: int | None = None


def chunk_text(
    text: str,
    *,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    max_chunks: int | None = DEFAULT_MAX_CHUNKS,
) -> list[TextChunk]:
    """Split text into overlapping word chunks (fallback when no tokenizer is available).

    Args:
        text: Normalized text string (e.g. ParsedResume.clean_text).
        chunk_words: Target maximum words per chunk (default 120).
        overlap_words: Overlapping words shared between consecutive chunks (default 24).
        max_chunks: Optional hard cap on chunks per document.

    Returns:
        Ordered list of non-empty TextChunk instances ([] for blank input).
    """
    if chunk_words <= 0:
        raise ValueError(f"chunk_words must be > 0, got {chunk_words}")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError(
            f"overlap_words must satisfy 0 <= overlap_words < chunk_words, "
            f"got overlap_words={overlap_words}, chunk_words={chunk_words}"
        )
    if max_chunks is not None and max_chunks <= 0:
        raise ValueError(f"max_chunks must be > 0 or None, got {max_chunks}")

    words = text.split()
    total_words = len(words)
    if total_words == 0:
        return []

    if total_words <= chunk_words:
        return [
            TextChunk(
                index=0,
                text=" ".join(words),
                word_count=total_words,
                start_word=0,
                end_word=total_words,
            )
        ]

    stride = chunk_words - overlap_words
    merge_tail_threshold = max(1, overlap_words // 2) if overlap_words > 0 else 0
    chunks: list[TextChunk] = []
    start = 0

    while start < total_words:
        if max_chunks is not None and len(chunks) >= max_chunks:
            break

        end = min(start + chunk_words, total_words)
        tail_remaining = total_words - end
        # Fold a very small leftover tail into the current chunk to avoid orphan snippets.
        if 0 < tail_remaining < merge_tail_threshold:
            end = total_words

        chunk_slice = words[start:end]
        chunks.append(
            TextChunk(
                index=len(chunks),
                text=" ".join(chunk_slice),
                word_count=len(chunk_slice),
                start_word=start,
                end_word=end,
            )
        )
        if end >= total_words:
            break
        start += stride

    return chunks


def _get_num_special_tokens(tokenizer: Any) -> int:
    fn = getattr(tokenizer, "num_special_tokens_to_add", None)
    if callable(fn):
        try:
            count = int(fn(pair=False))
            return max(count, 0)
        except TypeError:
            count = int(fn())
            return max(count, 0)
    return 2


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False, truncation=False))


def _batch_encode_words(tokenizer: Any, words: list[str]) -> list[list[int]]:
    if callable(tokenizer):
        try:
            encoded = tokenizer(words, add_special_tokens=False, truncation=False)
            if isinstance(encoded, dict) or hasattr(encoded, "get"):
                input_ids = encoded.get("input_ids")
                if input_ids is not None and len(input_ids) == len(words):
                    return [list(ids) for ids in input_ids]
        except TypeError:
            pass
    return [_encode_no_special(tokenizer, w) for w in words]


def _split_oversized_token_ids(
    tokenizer: Any,
    token_ids: list[int],
    content_budget: int,
) -> list[tuple[str, int]]:
    """Split an unbroken token sequence into decoded pieces guaranteed <= content_budget.

    Re-tokenizes every decoded piece to catch any WordPiece expansion after decoding,
    shrinking the slice step-by-step if needed so nothing is ever silently truncated.
    """
    pieces: list[tuple[str, int]] = []
    pos = 0
    total = len(token_ids)

    while pos < total:
        end = min(pos + content_budget, total)
        decoded = ""
        actual_len = 0

        while end > pos:
            candidate = tokenizer.decode(token_ids[pos:end], skip_special_tokens=True).strip()
            if not candidate:
                # Skip non-printable / empty-decoding token slice without hanging.
                break
            re_ids = _encode_no_special(tokenizer, candidate)
            if len(re_ids) <= content_budget:
                decoded = candidate
                actual_len = len(re_ids)
                break
            # Shrink slice proportionally (at least 1 token) when decode->re-encode expands.
            overflow = len(re_ids) - content_budget
            step_back = max(1, overflow)
            end = max(pos + 1, end - step_back)
            if end == pos + 1:
                single = tokenizer.decode(token_ids[pos : pos + 1], skip_special_tokens=True).strip()
                single_ids = _encode_no_special(tokenizer, single) if single else []
                if single and len(single_ids) <= content_budget:
                    decoded = single
                    actual_len = len(single_ids)
                    break
                raise ValueError(
                    "Unable to split oversized token without exceeding content_budget "
                    f"({content_budget})."
                )

        if decoded:
            pieces.append((decoded, actual_len))
        pos = max(end, pos + 1)

    return pieces


def chunk_text_by_tokens(
    text: str,
    tokenizer: Any,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    safety_margin: int = DEFAULT_TOKEN_SAFETY_MARGIN,
    max_chunks: int | None = DEFAULT_MAX_CHUNKS,
) -> list[TextChunk]:
    """Split text into deterministic, word-aligned chunks strictly within max_tokens.

    Accounts for model special tokens (`[CLS]`/`[SEP]`) and a safety margin,
    handles dense technical text (high tokens/word ratio) and giant unbroken tokens
    via re-tokenized slice verification, and performs budget-safe tiny-tail merging.
    """
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be > 0, got {max_tokens}")
    if safety_margin < 0:
        raise ValueError(f"safety_margin must be >= 0, got {safety_margin}")
    if overlap_tokens < 0:
        raise ValueError(f"overlap_tokens must be >= 0, got {overlap_tokens}")
    if max_chunks is not None and max_chunks <= 0:
        raise ValueError(f"max_chunks must be > 0 or None, got {max_chunks}")

    num_special = _get_num_special_tokens(tokenizer)
    content_budget = max_tokens - num_special - safety_margin
    if content_budget <= 0:
        raise ValueError(
            f"max_tokens ({max_tokens}) minus special tokens ({num_special}) and "
            f"safety_margin ({safety_margin}) must be > 0."
        )
    if overlap_tokens >= content_budget:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be < content_budget ({content_budget})."
        )

    words = text.split()
    if not words:
        return []

    word_id_lists = _batch_encode_words(tokenizer, words)

    # Expand into verified atomic pieces (each piece guaranteed <= content_budget tokens).
    # Each tuple is (piece_text, word_count, orig_start_word, orig_end_word, approx_tok_len).
    units: list[tuple[str, int, int, int, int]] = []
    for word_idx, (word, ids) in enumerate(zip(words, word_id_lists, strict=True)):
        tok_len = len(ids)
        if tok_len <= content_budget:
            units.append((word, 1, word_idx, word_idx + 1, tok_len))
        else:
            for sub_text, sub_len in _split_oversized_token_ids(tokenizer, ids, content_budget):
                units.append((sub_text, 1, word_idx, word_idx + 1, sub_len))

    if not units:
        return []

    # Fast path: entire text fits inside the content budget as a single chunk.
    total_approx = sum(u[4] for u in units)
    if total_approx <= content_budget:
        joined = " ".join(u[0] for u in units)
        actual_len = len(_encode_no_special(tokenizer, joined))
        if actual_len <= content_budget:
            return [
                TextChunk(
                    index=0,
                    text=joined,
                    word_count=sum(u[1] for u in units),
                    start_word=units[0][2],
                    end_word=units[-1][3],
                    token_count=actual_len,
                )
            ]

    chunks: list[TextChunk] = []
    n_units = len(units)
    start = 0

    while start < n_units:
        if max_chunks is not None and len(chunks) >= max_chunks:
            break

        tok_sum = 0
        end = start
        while end < n_units:
            unit_tok = units[end][4]
            if end > start and tok_sum + unit_tok > content_budget:
                break
            tok_sum += unit_tok
            end += 1

        # Verify actual re-tokenized length on the joined chunk; shrink if WordPiece expands.
        while end > start:
            candidate_text = " ".join(u[0] for u in units[start:end])
            actual_len = len(_encode_no_special(tokenizer, candidate_text))
            if actual_len <= content_budget:
                break
            if end - start == 1:
                raise ValueError(
                    f"Single atomic unit exceeds content_budget ({actual_len} > {content_budget})."
                )
            end -= 1

        chunk_units = units[start:end]
        chunk_text_str = " ".join(u[0] for u in chunk_units)
        actual_len = len(_encode_no_special(tokenizer, chunk_text_str))

        # Budget-safe tiny-tail merge: if this chunk is strictly the last piece and fits
        # cleanly into the previous chunk under content_budget, merge instead of emitting.
        if end == n_units and chunks:
            prev = chunks[-1]
            # Merge using non-overlapping tail only if total still fits <= content_budget.
            prev_last_end = prev.end_word
            tail_units = [u for u in chunk_units if u[2] >= prev_last_end]
            tail_approx = sum(u[4] for u in tail_units)
            if (
                tail_units
                and prev.token_count is not None
                and prev.token_count + tail_approx <= content_budget
            ):
                merged_text = prev.text + " " + " ".join(u[0] for u in tail_units)
                merged_len = len(_encode_no_special(tokenizer, merged_text))
                if merged_len <= content_budget:
                    chunks[-1] = TextChunk(
                        index=prev.index,
                        text=merged_text,
                        word_count=prev.word_count + sum(u[1] for u in tail_units),
                        start_word=prev.start_word,
                        end_word=tail_units[-1][3],
                        token_count=merged_len,
                    )
                    break

        chunks.append(
            TextChunk(
                index=len(chunks),
                text=chunk_text_str,
                word_count=sum(u[1] for u in chunk_units),
                start_word=chunk_units[0][2],
                end_word=chunk_units[-1][3],
                token_count=actual_len,
            )
        )

        if end >= n_units:
            break

        # Carry back trailing units whose token sum fits <= overlap_tokens while guaranteeing progress.
        if overlap_tokens == 0:
            next_start = end
        else:
            ov_sum = 0
            next_start = end
            while next_start > start + 1:
                prev_tok = units[next_start - 1][4]
                if ov_sum + prev_tok > overlap_tokens:
                    break
                ov_sum += prev_tok
                next_start -= 1
            if next_start <= start:
                next_start = end

        start = next_start

    return chunks
