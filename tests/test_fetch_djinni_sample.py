"""Offline mocked tests for scripts/fetch_djinni_sample.py (Option B fetcher)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT

SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def _import_fetcher():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import fetch_djinni_sample as fetcher

    return fetcher


def _make_fake_spec(fetcher, *, key: str = "resumes", offsets=(0, 2), length: int = 2):
    return fetcher.DatasetFetchSpec(
        key=key,
        repo_id="lang-uk/mock-resumes",
        expected_sha="a" * 40,
        expected_num_rows=10,
        offsets=offsets,
        required_features=("id", "Position", "CV", "CV_lang", "Experience Years"),
        text_field="CV",
        lang_field="CV_lang",
        expected_lang="en",
        output_filename=f"mock_{key}.jsonl",
        length=length,
    )


def _make_rows_payload(spec, offset: int, *, truncated_idx: int | None = None, non_en_idx: int | None = None):
    features = [{"name": col, "type": {"dtype": "string", "_type": "Value"}} for col in spec.required_features]
    rows = []
    for i in range(spec.length):
        row_idx = offset + i
        lang = "uk" if non_en_idx == i else "en"
        truncated = ["CV"] if truncated_idx == i else []
        rows.append(
            {
                "row_idx": row_idx,
                "row": {
                    "id": f"id-{row_idx}",
                    "Position": "Python Developer",
                    "CV": f"Synthetic mock profile number {row_idx} for offline fetcher testing.",
                    "CV_lang": lang,
                    "Experience Years": 3.0,
                },
                "truncated_cells": truncated,
            }
        )
    return {
        "features": features,
        "rows": rows,
        "num_rows_total": spec.expected_num_rows,
    }


def test_cli_refuses_without_execute_and_enforces_private_output() -> None:
    fetcher = _import_fetcher()
    assert len(fetcher.RESUMES_SPEC.offsets) == 8
    assert len(fetcher.JDS_SPEC.offsets) == 6
    assert (
        len(fetcher.RESUMES_SPEC.offsets) + len(fetcher.JDS_SPEC.offsets)
        == fetcher.MAX_ROWS_REQUESTS
        == 14
    )

    with pytest.raises(ValueError, match="--execute"):
        fetcher.main([])

    for forbidden in (
        BENCHMARK_DIR,
        PROJECT_ROOT / "data" / "public_synthetic",
        PROJECT_ROOT / "models",
    ):
        with pytest.raises(ValueError, match="data/benchmark/private"):
            fetcher.main(["--output-dir", str(forbidden), "--execute"])


def test_fetch_djinni_samples_success_manifest_truncation_and_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetcher = _import_fetcher()
    # Redirect PRIVATE_BENCHMARK_DIR to tmp_path so tests never touch repo private dir.
    fake_private = tmp_path / "private"
    monkeypatch.setattr(fetcher, "PRIVATE_BENCHMARK_DIR", fake_private)
    out_dir = fake_private / "raw_candidates"

    spec = _make_fake_spec(fetcher, offsets=(0, 2), length=2)
    calls: list[str] = []
    sleeps: list[float] = []

    def fake_info(repo_id: str) -> str:
        return spec.expected_sha

    def fake_http(url: str, timeout: float):
        calls.append(url)
        if "offset=0" in url:
            payload = _make_rows_payload(spec, 0, truncated_idx=1)
        else:
            payload = _make_rows_payload(spec, 2, non_en_idx=0)
        headers = {"x-repo-commit": spec.expected_sha, "etag": '"etag-mock"'}
        return 200, headers, json.dumps(payload).encode("utf-8")

    manifest = fetcher.fetch_djinni_samples(
        output_dir=out_dir,
        specs=(spec,),
        info_fetcher=fake_info,
        http_getter=fake_http,
        sleep_fn=sleeps.append,
        request_delay_sec=1.0,
    )

    assert len(calls) == 2
    assert sleeps == [1.0]
    assert manifest["cryptographically_linked_to_lfs_parquet"] is False
    assert "NOT cryptographically linked" in manifest["integrity_disclosure"]
    assert manifest["total_rows_requests"] == 2

    ds = manifest["datasets"]["resumes"]
    assert ds["pre_fetch_sha"] == spec.expected_sha
    assert ds["post_fetch_sha"] == spec.expected_sha
    assert ds["observed_revision_headers"] == [spec.expected_sha]
    assert ds["observed_etags"] == ['"etag-mock"']
    assert ds["rows_raw"] == 4
    assert ds["rows_kept"] == 2
    assert ds["skipped_truncated_cells"] == 1
    assert ds["skipped_non_en"] == 1

    saved_file = out_dir / spec.output_filename
    assert saved_file.exists()
    assert hashlib.sha256(saved_file.read_bytes()).hexdigest() == ds["output_sha256"]
    assert ds["output_bytes"] == saved_file.stat().st_size

    # Manifest must not contain raw CV text.
    manifest_text = (out_dir / "fetch_manifest.json").read_text(encoding="utf-8")
    assert "Synthetic mock profile" not in manifest_text
    assert not list(out_dir.glob("*.tmp"))


def test_fetch_retries_on_429_and_honors_retry_after() -> None:
    fetcher = _import_fetcher()
    sleeps: list[float] = []
    attempts = {"n": 0}

    def fake_http(url: str, timeout: float):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 429, {"Retry-After": "3"}, b""
        if attempts["n"] == 2:
            return 503, {"Retry-After": "999"}, b""
        return 200, {"etag": '"ok"'}, json.dumps({"features": [], "rows": []}).encode("utf-8")

    headers, payload = fetcher._get_json_with_retries(
        "https://datasets-server.huggingface.co/rows",
        http_getter=fake_http,
        sleep_fn=sleeps.append,
    )
    assert attempts["n"] == 3
    assert sleeps == [3.0, fetcher.MAX_RETRY_AFTER_SEC]
    assert headers["etag"] == '"ok"'
    assert payload == {"features": [], "rows": []}


def test_fetch_aborts_cleanly_on_sha_header_mismatch_and_bad_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetcher = _import_fetcher()
    fake_private = tmp_path / "private"
    monkeypatch.setattr(fetcher, "PRIVATE_BENCHMARK_DIR", fake_private)
    out_dir = fake_private / "raw_candidates"
    spec = _make_fake_spec(fetcher, offsets=(0,), length=2)

    # 1. Pre-fetch SHA mismatch
    with pytest.raises(RuntimeError, match="Pre-fetch SHA mismatch"):
        fetcher.fetch_djinni_samples(
            output_dir=out_dir,
            specs=(spec,),
            info_fetcher=lambda _: "b" * 40,
            http_getter=lambda *_: pytest.fail("HTTP must not be called on pre-fetch mismatch"),
            sleep_fn=lambda _: None,
        )

    # 2. X-Repo-Commit header mismatch must delete .tmp files
    def bad_header_http(url: str, timeout: float):
        return 200, {"x-repo-commit": "c" * 40}, json.dumps(_make_rows_payload(spec, 0)).encode("utf-8")

    with pytest.raises(RuntimeError, match="Revision header mismatch"):
        fetcher.fetch_djinni_samples(
            output_dir=out_dir,
            specs=(spec,),
            info_fetcher=lambda _: spec.expected_sha,
            http_getter=bad_header_http,
            sleep_fn=lambda _: None,
        )
    assert not list(out_dir.glob("*.tmp"))
    assert not (out_dir / spec.output_filename).exists()

    # 3. Post-fetch SHA drift must discard .tmp files and leave no final output
    seq = iter([spec.expected_sha, "d" * 40])

    def good_http(url: str, timeout: float):
        return 200, {}, json.dumps(_make_rows_payload(spec, 0)).encode("utf-8")

    with pytest.raises(RuntimeError, match="Post-fetch SHA mismatch"):
        fetcher.fetch_djinni_samples(
            output_dir=out_dir,
            specs=(spec,),
            info_fetcher=lambda _: next(seq),
            http_getter=good_http,
            sleep_fn=lambda _: None,
        )
    assert not list(out_dir.glob("*.tmp"))
    assert not (out_dir / spec.output_filename).exists()

    # 4. Incomplete page length & num_rows_total mismatch
    bad_count = _make_rows_payload(spec, 0)
    bad_count["num_rows_total"] = 999
    with pytest.raises(RuntimeError, match="num_rows_total mismatch"):
        fetcher._validate_and_extract_page(bad_count, {}, spec, 0)

    short_page = _make_rows_payload(spec, 0)
    short_page["rows"] = short_page["rows"][:1]
    with pytest.raises(RuntimeError, match="Incomplete page"):
        fetcher._validate_and_extract_page(short_page, {}, spec, 0)

    # 5. Request cap enforced
    over_spec = _make_fake_spec(fetcher, offsets=tuple(range(16)), length=2)
    with pytest.raises(ValueError, match="exceeds hard cap"):
        fetcher.fetch_djinni_samples(
            output_dir=out_dir,
            specs=(over_spec,),
            info_fetcher=lambda _: spec.expected_sha,
            http_getter=good_http,
            sleep_fn=lambda _: None,
        )


def test_strict_validation_headers_bounds_retries_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error

    fetcher = _import_fetcher()
    spec = _make_fake_spec(fetcher, offsets=(0,), length=2)

    # 1. Strict num_rows_total rejects missing, None, bool, and non-int strings.
    for bad_val in ("missing", None, True, "10", 9.5):
        payload = _make_rows_payload(spec, 0)
        if bad_val == "missing":
            del payload["num_rows_total"]
        else:
            payload["num_rows_total"] = bad_val
        with pytest.raises(RuntimeError, match="num_rows_total mismatch"):
            fetcher._validate_and_extract_page(payload, {}, spec, 0)

    # 2. Strict truncated_cells type check & required-field truncation filtering.
    bad_trunc_type = _make_rows_payload(spec, 0)
    bad_trunc_type["rows"][0]["truncated_cells"] = "CV"
    with pytest.raises(RuntimeError, match="truncated_cells"):
        fetcher._validate_and_extract_page(bad_trunc_type, {}, spec, 0)

    bad_trunc_elem = _make_rows_payload(spec, 0)
    bad_trunc_elem["rows"][0]["truncated_cells"] = [123]
    with pytest.raises(RuntimeError, match="truncated_cells"):
        fetcher._validate_and_extract_page(bad_trunc_elem, {}, spec, 0)

    trunc_meta = _make_rows_payload(spec, 0)
    trunc_meta["rows"][0]["truncated_cells"] = ["Position"]
    trunc_meta["rows"][1]["truncated_cells"] = ["CV_lang"]
    kept, counts, _, _ = fetcher._validate_and_extract_page(trunc_meta, {}, spec, 0)
    assert kept == []
    assert counts["skipped_truncated_cells"] == 2

    # 3. Missing text counted properly.
    missing_text = _make_rows_payload(spec, 0)
    missing_text["rows"][0]["row"]["CV"] = "   "
    kept_mt, counts_mt, _, _ = fetcher._validate_and_extract_page(missing_text, {}, spec, 0)
    assert len(kept_mt) == 1
    assert counts_mt["skipped_missing_text"] == 1

    # 4. Both x-repo-commit and x-revision validated independently.
    both_conflict = {"x-repo-commit": spec.expected_sha, "x-revision": "f" * 40}
    with pytest.raises(RuntimeError, match=r"Revision header mismatch \(x-revision\)"):
        fetcher._validate_and_extract_page(_make_rows_payload(spec, 0), both_conflict, spec, 0)

    # 5. Row index mismatch & missing required feature.
    bad_idx = _make_rows_payload(spec, 0)
    bad_idx["rows"][1]["row_idx"] = 99
    with pytest.raises(RuntimeError, match="row_idx mismatch"):
        fetcher._validate_and_extract_page(bad_idx, {}, spec, 0)

    missing_feat = _make_rows_payload(spec, 0)
    missing_feat["features"] = [{"name": "id"}]
    with pytest.raises(RuntimeError, match="Missing required features"):
        fetcher._validate_and_extract_page(missing_feat, {}, spec, 0)

    # 6. build_rows_url bounds.
    with pytest.raises(ValueError, match="negative offset"):
        fetcher.build_rows_url(spec, -1)
    with pytest.raises(ValueError, match="page length"):
        fetcher.build_rows_url(_make_fake_spec(fetcher, offsets=(0,), length=101), 0)

    # 7. Response body size cap, transient URLError retry, 404 fail-fast, 502 exhausted, bad JSON.
    with pytest.raises(RuntimeError, match="maximum allowed size"):
        fetcher._get_json_with_retries(
            "https://datasets-server.huggingface.co/rows",
            http_getter=lambda *_: (200, {}, b"x" * 1025),
            sleep_fn=lambda _: None,
            max_response_bytes=1024,
        )

    url_attempts = {"n": 0}

    def flaky_url(url: str, timeout: float):
        url_attempts["n"] += 1
        if url_attempts["n"] == 1:
            raise urllib.error.URLError("temporary reset")
        return 200, {}, json.dumps({"features": [], "rows": []}).encode("utf-8")

    sleeps: list[float] = []
    fetcher._get_json_with_retries(
        "https://datasets-server.huggingface.co/rows",
        http_getter=flaky_url,
        sleep_fn=sleeps.append,
    )
    assert url_attempts["n"] == 2
    assert sleeps == [fetcher.BACKOFF_SCHEDULE_SEC[0]]

    with pytest.raises(RuntimeError, match="HTTP status 404"):
        fetcher._get_json_with_retries(
            "https://datasets-server.huggingface.co/rows",
            http_getter=lambda *_: (404, {}, b""),
            sleep_fn=lambda _: pytest.fail("404 must not retry"),
        )

    with pytest.raises(RuntimeError, match="HTTP status 502"):
        fetcher._get_json_with_retries(
            "https://datasets-server.huggingface.co/rows",
            http_getter=lambda *_: (502, {}, b""),
            sleep_fn=lambda _: None,
            max_retries=2,
        )

    with pytest.raises(RuntimeError, match="Invalid JSON"):
        fetcher._get_json_with_retries(
            "https://datasets-server.huggingface.co/rows",
            http_getter=lambda *_: (200, {}, b"{bad json"),
            sleep_fn=lambda _: None,
        )

    # 8. Transactional rollback restores pre-existing files & removes new files on manifest promotion error.
    fake_private = tmp_path / "private_tx"
    monkeypatch.setattr(fetcher, "PRIVATE_BENCHMARK_DIR", fake_private)
    out_dir = fake_private / "raw_candidates"
    out_dir.mkdir(parents=True)
    spec_res = _make_fake_spec(fetcher, key="resumes", offsets=(0,), length=2)
    spec_jd = _make_fake_spec(fetcher, key="jds", offsets=(0,), length=2)

    preexisting = out_dir / spec_res.output_filename
    preexisting.write_text("OLD_CONTENT\n", encoding="utf-8")

    orig_replace = Path.replace

    def fail_on_manifest_replace(self: Path, target: Path):
        if target.name == "fetch_manifest.json":
            raise OSError("Simulated disk failure during manifest promotion")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_on_manifest_replace)
    with pytest.raises(OSError, match="Simulated disk failure"):
        fetcher.fetch_djinni_samples(
            output_dir=out_dir,
            specs=(spec_res, spec_jd),
            info_fetcher=lambda _: spec_res.expected_sha,
            http_getter=lambda *_: (200, {}, json.dumps(_make_rows_payload(spec_res, 0)).encode("utf-8")),
            sleep_fn=lambda _: None,
        )

    # Pre-existing resumes file restored; new jds file & manifest absent; no .tmp/.bak leftovers.
    assert preexisting.read_text(encoding="utf-8") == "OLD_CONTENT\n"
    assert not (out_dir / spec_jd.output_filename).exists()
    assert not (out_dir / "fetch_manifest.json").exists()
    assert not list(out_dir.glob("*.tmp"))
    assert not list(out_dir.glob("*.bak"))
