"""Bounded, fail-closed Djinni sample fetcher using HF Datasets Server /rows (Option B).

INTEGRITY DISCLOSURE:
This script uses Option B: the public Hugging Face Datasets Server ``/rows`` API
bracketed by pre-fetch and post-fetch ``HfApi.dataset_info()`` SHA checks. It is
NOT cryptographically linked to the pinned Git LFS Parquet SHA-256 digests.
Reproducibility of the retrieved sample is anchored by the SHA-256 checksums of
the saved private ``.jsonl`` files recorded in ``fetch_manifest.json``.

SAFETY INVARIANTS:
- Refuses to perform ANY network request unless ``--execute`` is explicitly passed.
- Writes strictly inside gitignored ``data/benchmark/private/``.
- Enforces hard request cap (14 ``/rows`` requests: 8 CV + 6 JD pages of 100 rows).
- Validates pre/post repo SHAs, response revision headers (when present),
  ``num_rows_total``, required feature names, pagination indices, language, and
  ``truncated_cells``.
- Uses atomic ``.tmp`` writes and deletes all partials on any failure.
- Never prints raw CV or job-description text to stdout or logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT

ROWS_API_URL = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "ai-resume-matcher-local-benchmark/1.0 (academic evaluation)"
PRIVATE_BENCHMARK_DIR = BENCHMARK_DIR / "private"
DEFAULT_OUTPUT_DIR = PRIVATE_BENCHMARK_DIR / "raw_candidates"

INTEGRITY_DISCLOSURE = (
    "Option B: Sampled from Hugging Face Datasets Server /rows API (main snapshot) "
    "with pre-fetch and post-fetch HfApi.dataset_info() SHA checks. NOT cryptographically "
    "linked to the pinned Git LFS Parquet SHA-256 digests. Reproducibility is anchored "
    "by the SHA-256 checksums of the saved private JSONL slices."
)

PAGE_LENGTH = 100
MAX_ROWS_REQUESTS = 14
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap per /rows HTTP response
REQUEST_TIMEOUT_SEC = 20.0
REQUEST_DELAY_SEC = 1.0
MAX_RETRIES = 2
RETRYABLE_HTTP_CODES = frozenset({429, 502, 503, 504})
MAX_RETRY_AFTER_SEC = 15.0
BACKOFF_SCHEDULE_SEC: tuple[float, ...] = (2.0, 5.0)


@dataclass(frozen=True)
class DatasetFetchSpec:
    """Immutable specification for one bounded Djinni /rows retrieval."""

    key: str
    repo_id: str
    expected_sha: str
    expected_num_rows: int
    offsets: tuple[int, ...]
    required_features: tuple[str, ...]
    text_field: str
    lang_field: str
    expected_lang: str
    output_filename: str
    config: str = "default"
    split: str = "train"
    length: int = PAGE_LENGTH


RESUMES_SPEC = DatasetFetchSpec(
    key="resumes",
    repo_id="lang-uk/recruitment-dataset-candidate-profiles-english",
    expected_sha="86255174c6c378a2b52cd7e81d79002c64d899a6",
    expected_num_rows=210250,
    offsets=(0, 26000, 52000, 78000, 104000, 130000, 156000, 182000),
    required_features=("id", "Position", "CV", "CV_lang", "Experience Years"),
    text_field="CV",
    lang_field="CV_lang",
    expected_lang="en",
    output_filename="djinni_resumes_raw_sample.jsonl",
)

JDS_SPEC = DatasetFetchSpec(
    key="jds",
    repo_id="lang-uk/recruitment-dataset-job-descriptions-english",
    expected_sha="b56a6054c10f1266a141e37c8df66c79ff2863af",
    expected_num_rows=141897,
    offsets=(0, 24000, 48000, 72000, 96000, 120000),
    required_features=("id", "Position", "Long Description", "Long Description_lang", "Exp Years"),
    text_field="Long Description",
    lang_field="Long Description_lang",
    expected_lang="en",
    output_filename="djinni_jds_raw_sample.jsonl",
)

DEFAULT_SPECS: tuple[DatasetFetchSpec, ...] = (RESUMES_SPEC, JDS_SPEC)

# Injectable callables for offline testing.
InfoFetcher = Callable[[str], str]
HttpGetter = Callable[[str, float], tuple[int, Mapping[str, str], bytes]]
SleepFn = Callable[[float], None]


def _assert_private_output_dir(output_dir: Path) -> None:
    resolved = output_dir.resolve()
    private_root = PRIVATE_BENCHMARK_DIR.resolve()
    if resolved != private_root and not resolved.is_relative_to(private_root):
        raise ValueError(
            "Output directory must reside strictly inside data/benchmark/private/ "
            "to keep raw real-world text gitignored."
        )


def _display_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_info_fetcher(repo_id: str) -> str:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo_id)
    sha = str(getattr(info, "sha", "") or "").strip()
    if not sha:
        raise RuntimeError(f"HF dataset_info returned empty SHA for {repo_id}.")
    return sha


def _read_bounded_body(stream: Any, max_bytes: int = MAX_RESPONSE_BYTES) -> bytes:
    data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise RuntimeError(
            f"HTTP response body exceeded maximum allowed size ({max_bytes} bytes)."
        )
    return data


def _default_http_getter(url: str, timeout: float) -> tuple[int, Mapping[str, str], bytes]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), headers, _read_bounded_body(resp)
    except urllib.error.HTTPError as exc:
        headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        body = _read_bounded_body(exc) if exc.fp is not None else b""
        return int(exc.code), headers, body


def build_rows_url(spec: DatasetFetchSpec, offset: int) -> str:
    """Build the exact Hugging Face Datasets Server /rows query URL."""
    if spec.length <= 0 or spec.length > PAGE_LENGTH:
        raise ValueError(f"Invalid page length {spec.length}; must be in [1, {PAGE_LENGTH}].")
    if offset < 0:
        raise ValueError(f"Invalid negative offset {offset}.")
    params = urllib.parse.urlencode(
        {
            "dataset": spec.repo_id,
            "config": spec.config,
            "split": spec.split,
            "offset": str(offset),
            "length": str(spec.length),
        }
    )
    return f"{ROWS_API_URL}?{params}"


def _parse_retry_after(headers: Mapping[str, str], fallback: float) -> float:
    raw = headers.get("retry-after", "").strip()
    if raw:
        try:
            val = float(raw)
            if val >= 0.0:
                return min(val, MAX_RETRY_AFTER_SEC)
        except ValueError:
            pass
    return fallback


def _get_json_with_retries(
    url: str,
    *,
    http_getter: HttpGetter,
    sleep_fn: SleepFn,
    timeout: float = REQUEST_TIMEOUT_SEC,
    max_retries: int = MAX_RETRIES,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
) -> tuple[Mapping[str, str], dict[str, Any]]:
    last_status: int | None = None
    for attempt in range(max_retries + 1):
        try:
            status, headers, body = http_getter(url, timeout)
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < max_retries:
                fallback = BACKOFF_SCHEDULE_SEC[min(attempt, len(BACKOFF_SCHEDULE_SEC) - 1)]
                sleep_fn(fallback)
                continue
            raise RuntimeError(f"Transient network error persisted after retries: {type(exc).__name__}.") from exc

        if len(body) > max_response_bytes:
            raise RuntimeError(
                f"HTTP response body exceeded maximum allowed size ({max_response_bytes} bytes)."
            )

        last_status = status
        lower_headers = {k.lower(): str(v) for k, v in headers.items()}

        if status == 200:
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Invalid JSON response from /rows API: {exc}") from exc
            if not isinstance(payload, dict):
                raise RuntimeError("Unexpected non-object JSON payload from /rows API.")
            return lower_headers, payload

        if status in RETRYABLE_HTTP_CODES and attempt < max_retries:
            fallback = BACKOFF_SCHEDULE_SEC[min(attempt, len(BACKOFF_SCHEDULE_SEC) - 1)]
            wait_sec = _parse_retry_after(lower_headers, fallback)
            sleep_fn(wait_sec)
            continue

        raise RuntimeError(f"Non-retryable or exhausted HTTP status {status} from /rows API.")

    raise RuntimeError(f"Exhausted retries (last status={last_status}).")


def _validate_and_extract_page(
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    spec: DatasetFetchSpec,
    offset: int,
) -> tuple[list[dict[str, Any]], dict[str, int], list[str], str | None]:
    """Validate response headers, schema, count, indices, language, and truncation."""
    observed_revs: list[str] = []
    for hdr_name in ("x-repo-commit", "x-revision"):
        raw_rev = headers.get(hdr_name)
        if raw_rev is not None:
            rev_val = raw_rev.strip()
            if rev_val != spec.expected_sha:
                raise RuntimeError(
                    f"Revision header mismatch ({hdr_name}) for {spec.repo_id}: "
                    f"got {rev_val!r}, expected {spec.expected_sha!r}."
                )
            if rev_val not in observed_revs:
                observed_revs.append(rev_val)
    etag = headers.get("etag")

    features = payload.get("features")
    rows = payload.get("rows")
    if not isinstance(features, list) or not isinstance(rows, list):
        raise RuntimeError(f"Missing 'features' or 'rows' list in /rows response for {spec.repo_id}.")

    feature_names = {
        str(item.get("name", "")) for item in features if isinstance(item, Mapping)
    }
    missing_features = [col for col in spec.required_features if col not in feature_names]
    if missing_features:
        raise RuntimeError(
            f"Missing required features for {spec.repo_id}: {missing_features}."
        )

    num_rows_total = payload.get("num_rows_total")
    if (
        not isinstance(num_rows_total, int)
        or isinstance(num_rows_total, bool)
        or num_rows_total != spec.expected_num_rows
    ):
        raise RuntimeError(
            f"num_rows_total mismatch for {spec.repo_id}: "
            f"got {num_rows_total!r}, expected {spec.expected_num_rows}."
        )

    if len(rows) != spec.length:
        raise RuntimeError(
            f"Incomplete page for {spec.repo_id} offset={offset}: "
            f"got {len(rows)} rows, expected {spec.length}."
        )

    kept: list[dict[str, Any]] = []
    counts = {
        "rows_raw": 0,
        "rows_kept": 0,
        "skipped_non_en": 0,
        "skipped_truncated_cells": 0,
        "skipped_missing_text": 0,
    }
    truncation_checked_fields = {"id", "Position", spec.text_field, spec.lang_field}

    for idx, entry in enumerate(rows):
        if not isinstance(entry, Mapping):
            raise RuntimeError(f"Malformed row entry at offset={offset} idx={idx}.")
        row_idx = entry.get("row_idx")
        expected_idx = offset + idx
        if not isinstance(row_idx, int) or isinstance(row_idx, bool) or row_idx != expected_idx:
            raise RuntimeError(
                f"Pagination row_idx mismatch for {spec.repo_id}: "
                f"got {row_idx!r}, expected {expected_idx}."
            )
        row_data = entry.get("row")
        if not isinstance(row_data, Mapping):
            raise RuntimeError(f"Malformed 'row' dict at row_idx={row_idx}.")

        counts["rows_raw"] += 1
        truncated = entry.get("truncated_cells", [])
        if not isinstance(truncated, list) or not all(isinstance(c, str) for c in truncated):
            raise RuntimeError(f"Malformed 'truncated_cells' at row_idx={row_idx}.")
        if truncation_checked_fields & set(truncated):
            counts["skipped_truncated_cells"] += 1
            continue

        lang_val = str(row_data.get(spec.lang_field, "") or "").strip().lower()
        if lang_val != spec.expected_lang:
            counts["skipped_non_en"] += 1
            continue

        text_val = str(row_data.get(spec.text_field, "") or "").strip()
        if not text_val:
            counts["skipped_missing_text"] += 1
            continue

        kept.append(dict(row_data))
        counts["rows_kept"] += 1

    return kept, counts, observed_revs, etag


def fetch_djinni_samples(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    specs: Sequence[DatasetFetchSpec] = DEFAULT_SPECS,
    info_fetcher: InfoFetcher = _default_info_fetcher,
    http_getter: HttpGetter = _default_http_getter,
    sleep_fn: SleepFn = time.sleep,
    request_delay_sec: float = REQUEST_DELAY_SEC,
    max_requests: int = MAX_ROWS_REQUESTS,
) -> dict[str, Any]:
    """Execute bounded Option B retrieval with pre/post SHA checks and atomic writes."""
    _assert_private_output_dir(output_dir)

    total_planned = sum(len(s.offsets) for s in specs)
    if total_planned > max_requests:
        raise ValueError(
            f"Planned request count ({total_planned}) exceeds hard cap ({max_requests})."
        )

    # 1. Pre-fetch SHA verification for all specs before any /rows call.
    pre_shas: dict[str, str] = {}
    for spec in specs:
        live_sha = info_fetcher(spec.repo_id).strip()
        if live_sha != spec.expected_sha:
            raise RuntimeError(
                f"Pre-fetch SHA mismatch for {spec.repo_id}: "
                f"got {live_sha!r}, expected {spec.expected_sha!r}."
            )
        pre_shas[spec.key] = live_sha

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_files: list[Path] = []
    staged_outputs: list[tuple[DatasetFetchSpec, Path, Path, dict[str, Any]]] = []
    requests_sent = 0

    try:
        for spec in specs:
            tmp_path = output_dir / f"{spec.output_filename}.tmp"
            final_path = output_dir / spec.output_filename
            tmp_files.append(tmp_path)

            totals = {
                "rows_raw": 0,
                "rows_kept": 0,
                "skipped_non_en": 0,
                "skipped_truncated_cells": 0,
                "skipped_missing_text": 0,
            }
            observed_headers: list[str] = []
            observed_etags: list[str] = []
            page_count = 0

            with tmp_path.open("w", encoding="utf-8", newline="\n") as out_f:
                for offset in spec.offsets:
                    if requests_sent > 0 and request_delay_sec > 0.0:
                        sleep_fn(request_delay_sec)
                    url = build_rows_url(spec, offset)
                    headers, payload = _get_json_with_retries(
                        url,
                        http_getter=http_getter,
                        sleep_fn=sleep_fn,
                    )
                    requests_sent += 1
                    page_count += 1

                    kept_rows, page_counts, rev_hdrs, etag = _validate_and_extract_page(
                        payload,
                        headers,
                        spec,
                        offset,
                    )
                    for rev_hdr in rev_hdrs:
                        if rev_hdr not in observed_headers:
                            observed_headers.append(rev_hdr)
                    if etag and etag not in observed_etags:
                        observed_etags.append(etag)
                    for k, v in page_counts.items():
                        totals[k] += v
                    for row in kept_rows:
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")

            staged_outputs.append(
                (
                    spec,
                    tmp_path,
                    final_path,
                    {
                        "repo_id": spec.repo_id,
                        "expected_sha": spec.expected_sha,
                        "pre_fetch_sha": pre_shas[spec.key],
                        "observed_revision_headers": observed_headers,
                        "observed_etags": observed_etags,
                        "num_rows_total_verified": spec.expected_num_rows,
                        "offsets": list(spec.offsets),
                        "length": spec.length,
                        "requests_succeeded": page_count,
                        **totals,
                    },
                )
            )

        # 2. Post-fetch SHA verification before promoting any temporary file.
        post_shas: dict[str, str] = {}
        for spec in specs:
            post_sha = info_fetcher(spec.repo_id).strip()
            if post_sha != spec.expected_sha or post_sha != pre_shas[spec.key]:
                raise RuntimeError(
                    f"Post-fetch SHA mismatch for {spec.repo_id}: "
                    f"got {post_sha!r}, expected {spec.expected_sha!r}."
                )
            post_shas[spec.key] = post_sha

        # 3. Compute hashes on staged temp files and write manifest_tmp BEFORE promotion.
        datasets_manifest: dict[str, Any] = {}
        for spec, tmp_path, final_path, meta in staged_outputs:
            datasets_manifest[spec.key] = {
                **meta,
                "post_fetch_sha": post_shas[spec.key],
                "output_filename": _display_repo_path(final_path),
                "output_bytes": tmp_path.stat().st_size,
                "output_sha256": _sha256_file(tmp_path),
            }

        manifest: dict[str, Any] = {
            "fetched_utc": datetime.now(UTC).isoformat(),
            "retrieval_method": "hf_datasets_server_rows_api",
            "cryptographically_linked_to_lfs_parquet": False,
            "integrity_disclosure": INTEGRITY_DISCLOSURE,
            "total_rows_requests": requests_sent,
            "datasets": datasets_manifest,
        }
        manifest_tmp = output_dir / "fetch_manifest.json.tmp"
        manifest_final = output_dir / "fetch_manifest.json"
        tmp_files.append(manifest_tmp)
        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        # 4. Transactionally promote all staged files; roll back any prior promotion on error.
        promotions = [(tmp_path, final_path) for _, tmp_path, final_path, _ in staged_outputs]
        promotions.append((manifest_tmp, manifest_final))
        promoted: list[tuple[Path, Path | None]] = []
        pending_restore: tuple[Path, Path] | None = None
        backup_files: list[Path] = []
        try:
            for src_tmp, dst_final in promotions:
                backup_path: Path | None = None
                if dst_final.exists():
                    backup_path = output_dir / f"{dst_final.name}.bak"
                    dst_final.replace(backup_path)
                    backup_files.append(backup_path)
                    pending_restore = (dst_final, backup_path)
                src_tmp.replace(dst_final)
                pending_restore = None
                promoted.append((dst_final, backup_path))
        except Exception:
            if pending_restore is not None:
                dst_final, bkp_path = pending_restore
                if bkp_path.exists():
                    bkp_path.replace(dst_final)
            for dst_final, bkp_path in reversed(promoted):
                if bkp_path is not None and bkp_path.exists():
                    bkp_path.replace(dst_final)
                elif dst_final.exists():
                    dst_final.unlink()
            for bkp in backup_files:
                if bkp.exists():
                    bkp.unlink()
            raise
        for bkp in backup_files:
            if bkp.exists():
                bkp.unlink()
        return manifest

    except Exception:
        for path in tmp_files:
            if path.exists():
                path.unlink()
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Bounded Option B Djinni sample fetcher (HF Datasets Server /rows API). "
            "Requires explicit --execute flag; writes strictly to data/benchmark/private/."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Private output directory (must reside inside data/benchmark/private/).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicit opt-in required to execute live HTTP requests.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _assert_private_output_dir(args.output_dir)

    if not args.execute:
        raise ValueError(
            "Refusing to make network requests without explicit --execute flag. "
            "Pass --execute only after separate download approval."
        )

    manifest = fetch_djinni_samples(output_dir=args.output_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
