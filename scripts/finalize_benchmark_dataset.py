"""Deterministic grade-locking and benchmark finalization utilities (Phase 3-BM2-C3-A).

PRIVACY & SAFETY INVARIANTS:
- Strictly offline; ZERO network, model, embedding, or matching imports.
- Reads and writes strictly inside gitignored ``data/benchmark/private/``.
- Explicitly records and distinguishes ``inter_annotator`` vs ``intra_annotator``
  modes — never conflates them.
- Validates every finalized pair strictly against ``data/benchmark/benchmark_schema.json``
  v1 and every skill-audit record strictly against ``data/benchmark/skill_audit_schema.json``
  without modifying either schema.
- Preserves the Option B retrieval integrity disclosure verbatim.
- Prints aggregate-only JSON summaries — never prints raw CV/JD text or rationales.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT
from resume_matcher.security.pii import detect_pii_counts

PRIVATE_BENCHMARK_DIR = BENCHMARK_DIR / "private"
DEFAULT_PAIR_SCHEMA_PATH = BENCHMARK_DIR / "benchmark_schema.json"
DEFAULT_SKILL_AUDIT_SCHEMA_PATH = BENCHMARK_DIR / "skill_audit_schema.json"
VALID_GRADES = (0, 1, 2, 3)
VALID_QC_MODES = ("inter_annotator", "intra_annotator")

OPTION_B_DISCLOSURE = (
    "Option B: Sampled from Hugging Face Datasets Server /rows API (main snapshot) "
    "with pre-fetch, response-header, and post-fetch SHA checks matching pinned commits. "
    "NOT cryptographically linked to pinned Git LFS Parquet SHA-256 digests."
)
DEFAULT_PROVENANCE_NOTE = (
    "Djinni MIT English dataset (lang-uk, UNLP @ LREC-COLING 2024). "
    f"{OPTION_B_DISCLOSURE}"
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _text_sha256(text: str) -> str:
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()


def _pair_dedup_hash(resume_text: str, jd_text: str) -> str:
    payload = f"{_normalize_text(resume_text)}||{_normalize_text(jd_text)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _assert_private_path(path: Path) -> None:
    resolved = path.resolve()
    private_root = PRIVATE_BENCHMARK_DIR.resolve()
    if resolved != private_root and not resolved.is_relative_to(private_root):
        raise ValueError(
            "All benchmark annotation and finalized files must reside strictly inside "
            "data/benchmark/private/."
        )


def _load_jsonl_lf(path: Path) -> list[dict[str, Any]]:
    _assert_private_path(path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Private JSONL file not found: {path.name}")
    with path.open("r", encoding="utf-8", newline="\n") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected JSON objects on every line in {path.name}.")
    return rows


def _write_jsonl_private(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    _assert_private_path(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _validate_against_json_schema(
    row: Mapping[str, Any],
    schema: Mapping[str, Any],
    row_label: str,
) -> None:
    required = set(schema.get("required", ()))
    props: Mapping[str, Mapping[str, Any]] = schema.get("properties", {})

    missing = sorted(required - set(row.keys()))
    if missing:
        raise ValueError(f"{row_label}: missing required schema fields: {missing}")

    if schema.get("additionalProperties") is False:
        extra = sorted(set(row.keys()) - set(props.keys()))
        if extra:
            raise ValueError(f"{row_label}: unexpected extra schema fields: {extra}")

    for key, spec in props.items():
        if key not in row:
            continue
        val = row[key]
        raw_type = spec.get("type")
        allowed_types = raw_type if isinstance(raw_type, list) else [raw_type]

        matched_type = False
        for t in allowed_types:
            if t == "null" and val is None:
                matched_type = True
            elif t == "boolean" and isinstance(val, bool):
                matched_type = True
            elif t == "integer" and isinstance(val, int) and not isinstance(val, bool):
                matched_type = True
            elif t == "number" and isinstance(val, int | float) and not isinstance(val, bool):
                matched_type = True
            elif t == "string" and isinstance(val, str):
                matched_type = True
            elif t == "array" and isinstance(val, list):
                matched_type = True
        if not matched_type:
            raise ValueError(f"{row_label}: field {key!r} failed type check ({allowed_types}).")

        if val is None:
            continue
        if "enum" in spec and val not in spec["enum"]:
            raise ValueError(f"{row_label}: field {key!r} value not in allowed enum.")
        if "pattern" in spec and re.fullmatch(str(spec["pattern"]), str(val)) is None:
            raise ValueError(f"{row_label}: field {key!r} does not match required pattern.")
        if "minLength" in spec and isinstance(val, str) and len(val) < int(spec["minLength"]):
            raise ValueError(f"{row_label}: field {key!r} shorter than minLength {spec['minLength']}.")
        if "minimum" in spec and isinstance(val, int | float) and val < spec["minimum"]:
            raise ValueError(f"{row_label}: field {key!r} below minimum {spec['minimum']}.")
        if "maximum" in spec and isinstance(val, int | float) and val > spec["maximum"]:
            raise ValueError(f"{row_label}: field {key!r} above maximum {spec['maximum']}.")
        if isinstance(val, list) and not all(isinstance(item, str) for item in val):
            raise ValueError(f"{row_label}: field {key!r} must contain strings only.")


def _validate_graded_rows(
    rows: Sequence[Mapping[str, Any]],
    label: str,
    *,
    require_rationale: bool = True,
) -> tuple[dict[str, int], dict[str, str], str]:
    if not rows:
        raise ValueError(f"{label}: graded file contains zero records.")

    grades: dict[str, int] = {}
    pair_hashes: dict[str, str] = {}
    for idx, row in enumerate(rows, start=1):
        pair_id = str(row.get("pair_id", "") or "").strip()
        if not pair_id:
            raise ValueError(f"{label} row {idx}: missing pair_id.")
        if pair_id in grades:
            raise ValueError(f"{label} row {idx}: duplicate pair_id {pair_id!r}.")
        grade = row.get("relevance_grade")
        if not isinstance(grade, int) or isinstance(grade, bool) or grade not in VALID_GRADES:
            raise ValueError(
                f"{label} row {idx} ({pair_id}): relevance_grade must be an integer in 0..3."
            )
        if require_rationale:
            rationale = row.get("annotator_rationale")
            if not isinstance(rationale, str) or len(rationale.strip()) < 10:
                raise ValueError(
                    f"{label} row {idx} ({pair_id}): annotator_rationale must be >= 10 characters."
                )
        grades[pair_id] = grade

        if "resume_text" in row and "jd_text" in row:
            pair_hashes[pair_id] = _pair_dedup_hash(str(row["resume_text"]), str(row["jd_text"]))

    canonical_grades = json.dumps(
        {pid: grades[pid] for pid in sorted(grades)},
        separators=(",", ":"),
        sort_keys=True,
    )
    grades_fingerprint = hashlib.sha256(canonical_grades.encode("utf-8")).hexdigest()
    return grades, pair_hashes, grades_fingerprint


def lock_graded_files(
    annotator_a_path: Path,
    annotator_b_path: Path,
    lock_output_path: Path,
    *,
    qc_mode: str = "inter_annotator",
) -> dict[str, Any]:
    """Validate completeness of both graded files and write deterministic SHA-256 lock."""
    if qc_mode not in VALID_QC_MODES:
        raise ValueError(f"qc_mode must be one of {VALID_QC_MODES}, got {qc_mode!r}.")
    _assert_private_path(lock_output_path)

    rows_a = _load_jsonl_lf(annotator_a_path)
    rows_b = _load_jsonl_lf(annotator_b_path)
    grades_a, hashes_a, fp_a = _validate_graded_rows(rows_a, "annotator_a")
    grades_b, hashes_b, fp_b = _validate_graded_rows(rows_b, "annotator_b")

    if set(grades_a.keys()) != set(grades_b.keys()):
        raise ValueError("pair_id sets do not match between annotator_a and annotator_b.")
    if hashes_a and hashes_b:
        for pid in sorted(hashes_a):
            if pid in hashes_b and hashes_a[pid] != hashes_b[pid]:
                raise ValueError(f"Text hash mismatch between annotator_a and annotator_b for {pid}.")

    lock_doc: dict[str, Any] = {
        "schema_version": "1.0.0",
        "locked_utc": datetime.now(UTC).isoformat(),
        "qc_mode": qc_mode,
        "cryptographically_linked_to_lfs_parquet": False,
        "integrity_disclosure": OPTION_B_DISCLOSURE,
        "pair_count": len(grades_a),
        "annotator_a": {
            "path": _display_repo_path(annotator_a_path),
            "bytes": annotator_a_path.stat().st_size,
            "file_sha256": _file_sha256(annotator_a_path),
            "grades_sha256": fp_a,
        },
        "annotator_b": {
            "path": _display_repo_path(annotator_b_path),
            "bytes": annotator_b_path.stat().st_size,
            "file_sha256": _file_sha256(annotator_b_path),
            "grades_sha256": fp_b,
        },
    }
    lock_output_path.parent.mkdir(parents=True, exist_ok=True)
    lock_output_path.write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
    return lock_doc


def _verify_grade_lock(
    lock_path: Path,
    annotator_a_path: Path,
    annotator_b_path: Path,
    *,
    expected_mode: str,
) -> dict[str, Any]:
    _assert_private_path(lock_path)
    if not lock_path.exists():
        raise FileNotFoundError(f"Grade lock file not found: {lock_path.name}")
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock_doc.get("qc_mode") != expected_mode:
        raise ValueError(
            f"Lock qc_mode mismatch: lock has {lock_doc.get('qc_mode')!r}, expected {expected_mode!r}."
        )
    sha_a = _file_sha256(annotator_a_path)
    sha_b = _file_sha256(annotator_b_path)
    if lock_doc.get("annotator_a", {}).get("file_sha256") != sha_a:
        raise ValueError("annotator_a file SHA-256 no longer matches grade lock.")
    if lock_doc.get("annotator_b", {}).get("file_sha256") != sha_b:
        raise ValueError("annotator_b file SHA-256 no longer matches grade lock.")
    return lock_doc


def finalize_pairs_dataset(
    adjudicated_path: Path,
    provenance_map_path: Path,
    lock_path: Path,
    annotator_a_path: Path,
    annotator_b_path: Path,
    output_path: Path,
    *,
    qc_mode: str = "inter_annotator",
    jd_skills_path: Path | None = None,
    schema_path: Path = DEFAULT_PAIR_SCHEMA_PATH,
    provenance_note: str = DEFAULT_PROVENANCE_NOTE,
) -> dict[str, Any]:
    """Join adjudicated grades with provenance and validate strictly against v1 schema."""
    if qc_mode not in VALID_QC_MODES:
        raise ValueError(f"qc_mode must be one of {VALID_QC_MODES}, got {qc_mode!r}.")
    _assert_private_path(adjudicated_path)
    _assert_private_path(provenance_map_path)
    _assert_private_path(output_path)

    _verify_grade_lock(lock_path, annotator_a_path, annotator_b_path, expected_mode=qc_mode)
    adj_rows = _load_jsonl_lf(adjudicated_path)
    prov_doc = json.loads(provenance_map_path.read_text(encoding="utf-8"))
    prov_pairs: Mapping[str, Mapping[str, Any]] = prov_doc.get("pairs", {})
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    jd_skills_map: dict[str, Mapping[str, Sequence[str]]] = {}
    if jd_skills_path is not None:
        _assert_private_path(jd_skills_path)
        jd_skills_map = json.loads(jd_skills_path.read_text(encoding="utf-8"))

    if not adj_rows:
        raise ValueError("Adjudicated file contains zero records.")

    # Validate completeness and uniqueness before assembly.
    adj_by_id: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(adj_rows, start=1):
        pid = str(row.get("pair_id", "") or "").strip()
        if not pid or pid in adj_by_id:
            raise ValueError(f"adjudicated row {idx}: missing or duplicate pair_id {pid!r}.")
        adj_by_id[pid] = row

    if set(adj_by_id.keys()) != set(prov_pairs.keys()):
        raise ValueError("pair_id set mismatch between adjudicated records and provenance map.")

    final_records: list[dict[str, Any]] = []
    grade_counts: Counter[int] = Counter()
    family_counts: Counter[str] = Counter()

    for pid in sorted(adj_by_id):
        row = adj_by_id[pid]
        meta = prov_pairs[pid]
        res_text = str(row.get("resume_text", ""))
        jd_text = str(row.get("jd_text", ""))

        if _text_sha256(res_text) != meta["resume_text_sha256"]:
            raise ValueError(f"{pid}: resume_text hash does not match provenance map.")
        if _text_sha256(jd_text) != meta["jd_text_sha256"]:
            raise ValueError(f"{pid}: jd_text hash does not match provenance map.")
        dedup_hash = _pair_dedup_hash(res_text, jd_text)
        if dedup_hash != meta["dedup_hash"]:
            raise ValueError(f"{pid}: pair dedup_hash does not match provenance map.")

        pii_hits = Counter(detect_pii_counts(res_text)) + Counter(detect_pii_counts(jd_text))
        if pii_hits:
            raise ValueError(
                f"{pid}: detectable PII found ({dict(sorted(pii_hits.items()))}); scrub before finalizing."
            )

        jd_id = str(meta["jd_id"])
        skills_entry = jd_skills_map.get(jd_id, {})
        req_skills = [str(s) for s in skills_entry.get("required", ())]
        pref_skills = [str(s) for s in skills_entry.get("preferred", ())]

        record: dict[str, Any] = {
            "pair_id": pid,
            "resume_id": str(meta["resume_id"]),
            "jd_id": jd_id,
            "role_family": str(meta["role_family"]),
            "resume_text": res_text,
            "jd_text": jd_text,
            "jd_required_skills": req_skills,
            "jd_preferred_skills": pref_skills,
            "relevance_grade": row.get("relevance_grade"),
            "annotator_rationale": str(row.get("annotator_rationale", "")).strip(),
            "source_type": "public_anonymized",
            "synthetic": False,
            "is_template": False,
            "provenance_note": provenance_note,
            "pii_checked": True,
            "dedup_hash": dedup_hash,
        }
        _validate_against_json_schema(record, schema, pid)
        final_records.append(record)
        grade_counts[int(record["relevance_grade"])] += 1
        family_counts[str(record["role_family"])] += 1

    _write_jsonl_private(final_records, output_path)
    return {
        "valid": True,
        "qc_mode": qc_mode,
        "cryptographically_linked_to_lfs_parquet": False,
        "integrity_disclosure": OPTION_B_DISCLOSURE,
        "record_count": len(final_records),
        "grade_counts": {str(k): int(grade_counts[k]) for k in sorted(grade_counts)},
        "role_family_counts": {k: int(family_counts[k]) for k in sorted(family_counts)},
        "output_path": _display_repo_path(output_path),
        "output_sha256": _file_sha256(output_path),
    }


def finalize_skill_audit_dataset(
    annotated_path: Path,
    resumes_pool_path: Path,
    jds_pool_path: Path,
    output_path: Path,
    *,
    schema_path: Path = DEFAULT_SKILL_AUDIT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Attach pool provenance metadata and validate strictly against skill_audit_schema.json."""
    _assert_private_path(annotated_path)
    _assert_private_path(resumes_pool_path)
    _assert_private_path(jds_pool_path)
    _assert_private_path(output_path)

    annotated_rows = _load_jsonl_lf(annotated_path)
    res_pool = _load_jsonl_lf(resumes_pool_path)
    jd_pool = _load_jsonl_lf(jds_pool_path)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    if not annotated_rows:
        raise ValueError("Annotated skill-audit file contains zero records.")

    pool_index: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in res_pool:
        h = str(row.get("text_sha256") or _text_sha256(str(row["text"])))
        pool_index[("resume", h)] = row
    for row in jd_pool:
        h = str(row.get("text_sha256") or _text_sha256(str(row["text"])))
        pool_index[("jd", h)] = row

    final_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    doc_type_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()

    for idx, row in enumerate(annotated_rows, start=1):
        item_id = str(row.get("item_id", "") or "").strip()
        if not item_id or item_id in seen_ids:
            raise ValueError(f"skill_audit row {idx}: missing or duplicate item_id {item_id!r}.")
        doc_type = str(row.get("doc_type", "") or "").strip()
        text = str(row.get("text", ""))
        text_hash = _text_sha256(text)
        if text_hash in seen_hashes:
            raise ValueError(f"{item_id}: duplicate skill-audit text detected.")

        pool_match = pool_index.get((doc_type, text_hash))
        if pool_match is None:
            raise ValueError(
                f"{item_id} ({doc_type}): text hash not found in matching private pool."
            )

        pii_hits = detect_pii_counts(text)
        if pii_hits:
            raise ValueError(
                f"{item_id}: detectable PII found ({dict(sorted(pii_hits.items()))})."
            )

        record: dict[str, Any] = {
            "item_id": item_id,
            "doc_type": doc_type,
            "source_id": str(pool_match["candidate_id"]),
            "role_family": str(pool_match["role_family"]),
            "text": text,
            "expected_skills": list(row.get("expected_skills", [])),
            "expected_years": row.get("expected_years"),
            "notes": str(row.get("notes", "")),
            "source_type": "public_anonymized",
            "synthetic": False,
            "pii_checked": True,
            "dedup_hash": text_hash,
        }
        _validate_against_json_schema(record, schema, item_id)
        seen_ids.add(item_id)
        seen_hashes.add(text_hash)
        final_rows.append(record)
        doc_type_counts[doc_type] += 1
        family_counts[str(record["role_family"])] += 1

    _write_jsonl_private(final_rows, output_path)
    return {
        "valid": True,
        "cryptographically_linked_to_lfs_parquet": False,
        "integrity_disclosure": OPTION_B_DISCLOSURE,
        "record_count": len(final_rows),
        "doc_type_counts": dict(sorted(doc_type_counts.items())),
        "role_family_counts": {k: int(family_counts[k]) for k in sorted(family_counts)},
        "output_path": _display_repo_path(output_path),
        "output_sha256": _file_sha256(output_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic grade-lock and finalization CLI (private paths only)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lock = sub.add_parser("lock", help="Lock completed annotator A/B files via SHA-256.")
    p_lock.add_argument("--annotator-a", type=Path, required=True)
    p_lock.add_argument("--annotator-b", type=Path, required=True)
    p_lock.add_argument("--mode", choices=VALID_QC_MODES, required=True)
    p_lock.add_argument("--output", type=Path, required=True)

    p_pairs = sub.add_parser("finalize-pairs", help="Validate and write final v1 benchmark JSONL.")
    p_pairs.add_argument("--adjudicated", type=Path, required=True)
    p_pairs.add_argument("--provenance-map", type=Path, required=True)
    p_pairs.add_argument("--lock-file", type=Path, required=True)
    p_pairs.add_argument("--annotator-a", type=Path, required=True)
    p_pairs.add_argument("--annotator-b", type=Path, required=True)
    p_pairs.add_argument("--mode", choices=VALID_QC_MODES, required=True)
    p_pairs.add_argument("--jd-skills", type=Path, default=None)
    p_pairs.add_argument("--output", type=Path, required=True)

    p_sa = sub.add_parser("finalize-skill-audit", help="Complete and validate skill-audit JSONL.")
    p_sa.add_argument("--annotated", type=Path, required=True)
    p_sa.add_argument("--resumes-pool", type=Path, required=True)
    p_sa.add_argument("--jds-pool", type=Path, required=True)
    p_sa.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "lock":
        result = lock_graded_files(
            args.annotator_a,
            args.annotator_b,
            args.output,
            qc_mode=args.mode,
        )
    elif args.command == "finalize-pairs":
        result = finalize_pairs_dataset(
            args.adjudicated,
            args.provenance_map,
            args.lock_file,
            args.annotator_a,
            args.annotator_b,
            args.output,
            qc_mode=args.mode,
            jd_skills_path=args.jd_skills,
        )
    else:
        result = finalize_skill_audit_dataset(
            args.annotated,
            args.resumes_pool,
            args.jds_pool,
            args.output,
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
