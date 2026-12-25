"""Leakage-safe benchmark validation and matching evaluation metrics.

Pure offline utilities for validating JSONL resume-JD relevance benchmarks
against ``data/benchmark/benchmark_schema.json`` and computing aggregate ranking,
ordinal-agreement, calibration, and component-ablation metrics.

Privacy & safety invariants:
- Never returns or serializes raw ``resume_text`` or ``jd_text`` in reports.
- Automatically flags any dataset containing ``synthetic=True`` or
  ``is_template=True`` rows as synthetic pipeline-validation data.
- Never modifies ``DEFAULT_MATCH_WEIGHTS`` or production matching behavior.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr

from resume_matcher.config import BENCHMARK_DIR, DEFAULT_MATCH_WEIGHTS, PROJECT_ROOT
from resume_matcher.embeddings.encoder import EmbeddingEncoder
from resume_matcher.matching.engine import match_resume_to_job_detailed
from resume_matcher.nlp.profile import build_enriched_profile, parse_job_description
from resume_matcher.nlp.taxonomy import SkillTaxonomy, get_default_taxonomy
from resume_matcher.parsers.cleaning import clean_resume_text
from resume_matcher.parsers.sections import segment_sections
from resume_matcher.schemas import JobSpec, ParsedResume
from resume_matcher.security.pii import detect_pii_counts, redact_pii

DEFAULT_BENCHMARK_SCHEMA_PATH = BENCHMARK_DIR / "benchmark_schema.json"
SYNTHETIC_WARNING = (
    "SYNTHETIC PIPELINE-VALIDATION RESULTS ONLY — NOT REAL-WORLD PERFORMANCE. "
    "Do not cite metrics on synthetic or template rows as real-world hiring accuracy."
)
REAL_WORLD_DISCLAIMER = (
    "Aggregate decision-support benchmark metrics only. Never used for automated "
    "hiring, rejection, or candidate disqualification."
)

_SCHEMA_TYPE_MAP: dict[str, type] = {
    "string": str,
    "integer": int,
    "boolean": bool,
    "array": list,
}


@dataclass(frozen=True)
class BenchmarkRecord:
    """Validated benchmark record representing one graded resume-JD pair."""

    pair_id: str
    resume_id: str
    jd_id: str
    role_family: str
    resume_text: str
    jd_text: str
    jd_required_skills: tuple[str, ...]
    jd_preferred_skills: tuple[str, ...]
    relevance_grade: int
    annotator_rationale: str
    source_type: str
    synthetic: bool
    is_template: bool
    provenance_note: str
    pii_checked: bool
    dedup_hash: str


@dataclass(frozen=True)
class BenchmarkValidationReport:
    """Aggregate-only validation summary for a benchmark JSONL file."""

    valid: bool
    path: str
    record_count: int
    dataset_classification: str
    grade_counts: dict[str, int]
    role_family_counts: dict[str, int]
    unique_resumes: int
    unique_jds: int
    pii_flagged_records: int
    pii_pattern_totals: dict[str, int]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "path": self.path,
            "record_count": self.record_count,
            "dataset_classification": self.dataset_classification,
            "grade_counts": dict(self.grade_counts),
            "role_family_counts": dict(self.role_family_counts),
            "unique_resumes": self.unique_resumes,
            "unique_jds": self.unique_jds,
            "pii_flagged_records": self.pii_flagged_records,
            "pii_pattern_totals": dict(self.pii_pattern_totals),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def normalize_benchmark_text(text: str) -> str:
    """Lowercase and collapse whitespace to match benchmark dedup_hash spec."""
    return re.sub(r"\s+", " ", text.strip().lower())


def compute_pair_dedup_hash(resume_text: str, jd_text: str) -> str:
    """Compute SHA-256 hash using ``sha256(norm(resume) + '||' + norm(jd))``."""
    payload = f"{normalize_benchmark_text(resume_text)}||{normalize_benchmark_text(jd_text)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_benchmark_text(text).encode("utf-8")).hexdigest()


def _display_benchmark_path(path: Path) -> str:
    """Return a repo-relative POSIX path when inside PROJECT_ROOT, else basename."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _classify_records(records: Sequence[BenchmarkRecord]) -> str:
    if not records:
        return "empty"
    if all(r.synthetic or r.is_template for r in records):
        return "synthetic_only"
    if any(r.synthetic or r.is_template for r in records):
        return "mixed"
    return "real_world_anonymized"


def _validate_row_against_schema(
    row: Mapping[str, Any],
    schema: Mapping[str, Any],
    row_label: str,
) -> list[str]:
    errors: list[str] = []
    required = set(schema.get("required", ()))
    props: Mapping[str, Mapping[str, Any]] = schema.get("properties", {})

    missing = sorted(required - set(row.keys()))
    if missing:
        errors.append(f"{row_label}: missing required fields: {missing}")

    if schema.get("additionalProperties") is False:
        extra = sorted(set(row.keys()) - set(props.keys()))
        if extra:
            errors.append(f"{row_label}: unexpected extra fields: {extra}")

    for key, spec in props.items():
        if key not in row:
            continue
        val = row[key]
        expected_type = spec.get("type")
        if expected_type == "integer":
            if not isinstance(val, int) or isinstance(val, bool):
                errors.append(f"{row_label}: field {key!r} must be an integer.")
                continue
        elif expected_type in _SCHEMA_TYPE_MAP:
            if not isinstance(val, _SCHEMA_TYPE_MAP[expected_type]):
                errors.append(f"{row_label}: field {key!r} must be of type {expected_type}.")
                continue

        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"{row_label}: field {key!r} value {val!r} not in allowed enum.")
        if "pattern" in spec and re.fullmatch(str(spec["pattern"]), str(val)) is None:
            errors.append(f"{row_label}: field {key!r} does not match required pattern.")
        if "minLength" in spec and isinstance(val, str) and len(val) < int(spec["minLength"]):
            errors.append(f"{row_label}: field {key!r} shorter than minLength {spec['minLength']}.")
        if "minimum" in spec and val < spec["minimum"]:
            errors.append(f"{row_label}: field {key!r} below minimum {spec['minimum']}.")
        if "maximum" in spec and val > spec["maximum"]:
            errors.append(f"{row_label}: field {key!r} above maximum {spec['maximum']}.")
        if expected_type == "array" and isinstance(val, list):
            if not all(isinstance(item, str) for item in val):
                errors.append(f"{row_label}: field {key!r} must contain strings only.")

    return errors


def _row_to_record(row: Mapping[str, Any]) -> BenchmarkRecord:
    return BenchmarkRecord(
        pair_id=str(row["pair_id"]),
        resume_id=str(row["resume_id"]),
        jd_id=str(row["jd_id"]),
        role_family=str(row["role_family"]),
        resume_text=str(row["resume_text"]),
        jd_text=str(row["jd_text"]),
        jd_required_skills=tuple(str(s) for s in row["jd_required_skills"]),
        jd_preferred_skills=tuple(str(s) for s in row["jd_preferred_skills"]),
        relevance_grade=int(row["relevance_grade"]),
        annotator_rationale=str(row["annotator_rationale"]),
        source_type=str(row["source_type"]),
        synthetic=bool(row["synthetic"]),
        is_template=bool(row["is_template"]),
        provenance_note=str(row["provenance_note"]),
        pii_checked=bool(row["pii_checked"]),
        dedup_hash=str(row["dedup_hash"]),
    )


def validate_benchmark_file(
    benchmark_path: Path | str,
    *,
    schema_path: Path | str | None = None,
    strict_real_world: bool = False,
) -> tuple[list[BenchmarkRecord], BenchmarkValidationReport]:
    """Load and validate a benchmark JSONL file without exposing raw text."""
    target = Path(benchmark_path)
    schema_file = Path(schema_path) if schema_path is not None else DEFAULT_BENCHMARK_SCHEMA_PATH

    display_path = _display_benchmark_path(target)
    if not target.exists() or not target.is_file():
        report = BenchmarkValidationReport(
            valid=False,
            path=display_path,
            record_count=0,
            dataset_classification="empty",
            grade_counts={},
            role_family_counts={},
            unique_resumes=0,
            unique_jds=0,
            pii_flagged_records=0,
            pii_pattern_totals={},
            errors=(f"Benchmark file not found: {display_path}",),
            warnings=(),
        )
        return [], report

    if not schema_file.exists() or not schema_file.is_file():
        raise FileNotFoundError(f"Benchmark schema not found: {schema_file.as_posix()}")

    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []
    records: list[BenchmarkRecord] = []

    seen_pair_ids: set[str] = set()
    seen_hashes: set[str] = set()
    resume_text_hashes: dict[str, str] = {}
    jd_text_hashes: dict[str, str] = {}
    grade_counts: Counter[int] = Counter()
    role_counts: Counter[str] = Counter()
    resume_ids: set[str] = set()
    jd_ids: set[str] = set()
    pii_pattern_totals: Counter[str] = Counter()
    pii_flagged_records = 0

    lines = [
        (idx, line.strip())
        for idx, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1)
        if line.strip()
    ]
    if not lines:
        errors.append("Benchmark JSONL file contains zero records.")

    for line_no, raw_line in lines:
        row_label = f"line {line_no}"
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            errors.append(f"{row_label}: invalid JSON ({exc.msg}).")
            continue

        if not isinstance(row, dict):
            errors.append(f"{row_label}: expected a JSON object.")
            continue

        row_errors = _validate_row_against_schema(row, schema, row_label)
        if row_errors:
            errors.extend(row_errors)
            continue

        rec = _row_to_record(row)
        expected_hash = compute_pair_dedup_hash(rec.resume_text, rec.jd_text)
        if rec.dedup_hash != expected_hash:
            errors.append(f"{row_label} ({rec.pair_id}): dedup_hash mismatch.")
        if rec.pair_id in seen_pair_ids:
            errors.append(f"{row_label}: duplicate pair_id {rec.pair_id!r}.")
        if rec.dedup_hash in seen_hashes:
            errors.append(f"{row_label} ({rec.pair_id}): duplicate dedup_hash.")

        res_hash = _text_sha256(rec.resume_text)
        if rec.resume_id in resume_text_hashes and resume_text_hashes[rec.resume_id] != res_hash:
            errors.append(
                f"{row_label} ({rec.pair_id}): resume_id {rec.resume_id!r} reused with inconsistent resume_text."
            )
        else:
            resume_text_hashes.setdefault(rec.resume_id, res_hash)

        jd_hash = _text_sha256(rec.jd_text)
        if rec.jd_id in jd_text_hashes and jd_text_hashes[rec.jd_id] != jd_hash:
            errors.append(
                f"{row_label} ({rec.pair_id}): jd_id {rec.jd_id!r} reused with inconsistent jd_text."
            )
        else:
            jd_text_hashes.setdefault(rec.jd_id, jd_hash)

        if strict_real_world:
            if rec.synthetic:
                errors.append(f"{row_label} ({rec.pair_id}): synthetic=true disallowed in strict real-world mode.")
            if rec.is_template:
                errors.append(f"{row_label} ({rec.pair_id}): is_template=true disallowed in strict real-world mode.")
            if rec.source_type != "public_anonymized":
                errors.append(
                    f"{row_label} ({rec.pair_id}): source_type must be 'public_anonymized', got {rec.source_type!r}."
                )
            if not rec.pii_checked:
                errors.append(f"{row_label} ({rec.pair_id}): pii_checked must be true in strict real-world mode.")

        pii_res = detect_pii_counts(rec.resume_text)
        pii_jd = detect_pii_counts(rec.jd_text)
        combined_pii: Counter[str] = Counter(pii_res) + Counter(pii_jd)
        if combined_pii:
            pii_flagged_records += 1
            pii_pattern_totals.update(combined_pii)
            if strict_real_world:
                errors.append(
                    f"{row_label} ({rec.pair_id}): detectable PII patterns found ({dict(sorted(combined_pii.items()))})."
                )

        seen_pair_ids.add(rec.pair_id)
        seen_hashes.add(rec.dedup_hash)
        grade_counts[rec.relevance_grade] += 1
        role_counts[rec.role_family] += 1
        resume_ids.add(rec.resume_id)
        jd_ids.add(rec.jd_id)
        records.append(rec)

    classification = _classify_records(records)
    if classification in {"synthetic_only", "mixed"}:
        warnings.append(SYNTHETIC_WARNING)
    if pii_flagged_records > 0 and not strict_real_world:
        warnings.append(
            f"Detectable PII patterns found in {pii_flagged_records} record(s); "
            "review before external sharing."
        )

    report = BenchmarkValidationReport(
        valid=not errors,
        path=display_path,
        record_count=len(records),
        dataset_classification=classification,
        grade_counts={str(k): int(grade_counts[k]) for k in sorted(grade_counts)},
        role_family_counts={k: int(role_counts[k]) for k in sorted(role_counts)},
        unique_resumes=len(resume_ids),
        unique_jds=len(jd_ids),
        pii_flagged_records=pii_flagged_records,
        pii_pattern_totals={k: int(pii_pattern_totals[k]) for k in sorted(pii_pattern_totals)},
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
    return records, report


def _safe_float(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return round(f, 4) if math.isfinite(f) else None


def compute_ndcg_at_k(
    y_true: Sequence[int | float],
    y_score: Sequence[float],
    *,
    k: int | None = None,
) -> float | None:
    """Compute exact expected exponential-gain NDCG@k under uniform random tie-breaking.

    Uses the closed-form tie-aware DCG formulation (McSherry & Najork, 2008): items
    sharing an identical score are assigned their group's mean gain across the rank
    positions occupied by the tied group. This is permutation-invariant over ties and
    reduces identically to standard NDCG@k when all scores are distinct.
    """
    if len(y_true) != len(y_score) or not y_true:
        return None
    rels = np.asarray(y_true, dtype=np.float64)
    scores = np.asarray(y_score, dtype=np.float64)
    if not np.all(np.isfinite(rels)) or not np.all(np.isfinite(scores)):
        return None

    limit = len(rels) if k is None else max(1, min(int(k), len(rels)))
    discounts = 1.0 / np.log2(np.arange(2, limit + 2, dtype=np.float64))
    gains = np.power(2.0, rels) - 1.0

    # Group items by exact score in descending order (order-invariant across tied items).
    grouped_gains: dict[float, list[float]] = defaultdict(list)
    for sc, gn in zip(scores.tolist(), gains.tolist(), strict=True):
        grouped_gains[sc].append(gn)

    dcg = 0.0
    pos = 0
    for sc in sorted(grouped_gains, reverse=True):
        if pos >= limit:
            break
        group = grouped_gains[sc]
        m = len(group)
        end = min(limit, pos + m)
        mean_gain = sum(group) / m
        dcg += mean_gain * float(np.sum(discounts[pos:end]))
        pos += m

    ideal_order = np.argsort(-rels, kind="mergesort")[:limit]
    idcg = float(np.sum(gains[ideal_order] * discounts))
    if idcg <= 0.0:
        return None
    return float(dcg / idcg)


def compute_mrr(
    y_true: Sequence[int | float],
    y_score: Sequence[float],
    *,
    relevant_threshold: int = 2,
) -> float | None:
    """Compute reciprocal rank of the highest-scored item with grade >= threshold."""
    if len(y_true) != len(y_score) or not y_true:
        return None
    rels = np.asarray(y_true, dtype=np.float64)
    scores = np.asarray(y_score, dtype=np.float64)
    if not np.any(rels >= relevant_threshold):
        return None

    order = np.argsort(-scores, kind="mergesort")
    for rank, idx in enumerate(order, start=1):
        if rels[idx] >= relevant_threshold:
            return 1.0 / rank
    return 0.0


def compute_pairwise_concordance(
    y_true: Sequence[int | float],
    y_score: Sequence[float],
) -> dict[str, Any]:
    """Compute pairwise ordering agreement across all pairs with distinct grades."""
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have identical lengths.")
    n = len(y_true)
    concordant = 0
    discordant = 0
    tied = 0
    for i in range(n):
        for j in range(i + 1, n):
            diff_y = y_true[i] - y_true[j]
            if diff_y == 0:
                continue
            diff_s = y_score[i] - y_score[j]
            if diff_s == 0:
                tied += 1
            elif (diff_y > 0 and diff_s > 0) or (diff_y < 0 and diff_s < 0):
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant + tied
    if total == 0:
        return {
            "concordance": None,
            "concordant": 0,
            "discordant": 0,
            "ties": 0,
            "total_pairs": 0,
        }
    return {
        "concordance": round((concordant + 0.5 * tied) / total, 4),
        "concordant": concordant,
        "discordant": discordant,
        "ties": tied,
        "total_pairs": total,
    }


def bootstrap_spearman_ci(
    y_true: Sequence[int | float],
    y_score: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | None]:
    """Estimate deterministic percentile bootstrap confidence interval for Spearman rho."""
    if n_boot <= 0 or len(y_true) < 4 or len(y_true) != len(y_score):
        return {"ci_low": None, "ci_high": None, "n_valid_boot": 0}
    rels = np.asarray(y_true, dtype=np.float64)
    scores = np.asarray(y_score, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(rels)
    samples: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = rels[idx]
        s_b = scores[idx]
        if np.all(y_b == y_b[0]) or np.all(s_b == s_b[0]):
            continue
        rho = float(spearmanr(y_b, s_b).statistic)
        if math.isfinite(rho):
            samples.append(rho)
    if not samples:
        return {"ci_low": None, "ci_high": None, "n_valid_boot": 0}
    arr = np.asarray(samples, dtype=np.float64)
    low = float(np.quantile(arr, alpha / 2.0))
    high = float(np.quantile(arr, 1.0 - alpha / 2.0))
    return {"ci_low": round(low, 4), "ci_high": round(high, 4), "n_valid_boot": len(samples)}


def compute_score_by_grade(
    y_true: Sequence[int],
    scores: Sequence[float],
) -> dict[str, dict[str, float | int | None]]:
    """Summarize score distributions per relevance grade (0-3)."""
    buckets: dict[int, list[float]] = defaultdict(list)
    for g, s in zip(y_true, scores, strict=True):
        if math.isfinite(s):
            buckets[int(g)].append(float(s))

    summary: dict[str, dict[str, float | int | None]] = {}
    for grade in sorted(buckets):
        arr = np.asarray(buckets[grade], dtype=np.float64)
        summary[str(grade)] = {
            "n": int(len(arr)),
            "mean": round(float(np.mean(arr)), 2),
            "std": round(float(np.std(arr)), 2),
            "min": round(float(np.min(arr)), 2),
            "median": round(float(np.median(arr)), 2),
            "p90": round(float(np.quantile(arr, 0.90)), 2),
            "max": round(float(np.max(arr)), 2),
        }
    return summary


def compute_set_prf(
    predicted: Sequence[str],
    expected: Sequence[str],
) -> dict[str, float | int]:
    """Compute exact normalized set Precision, Recall, and F1 for skill audits."""
    pred_set = {" ".join(s.strip().lower().split()) for s in predicted if s.strip()}
    exp_set = {" ".join(s.strip().lower().split()) for s in expected if s.strip()}
    tp = len(pred_set & exp_set)
    fp = len(pred_set - exp_set)
    fn = len(exp_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not exp_set else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_ranking_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    group_ids: Sequence[str] | None = None,
    ks: Sequence[int] = (1, 3, 5),
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute global ordinal-agreement and per-JD ranking metrics."""
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have identical lengths.")
    if not y_true:
        return {"n_pairs": 0}

    rels = np.asarray(y_true, dtype=np.float64)
    scores = np.asarray(y_score, dtype=np.float64)
    constant_inputs = bool(np.all(rels == rels[0]) or np.all(scores == scores[0]))

    if constant_inputs or len(y_true) < 2:
        sp_rho: float | None = None
        sp_p: float | None = None
        kt_tau: float | None = None
        kt_p: float | None = None
    else:
        sp = spearmanr(rels, scores)
        kt = kendalltau(rels, scores)
        sp_rho = _safe_float(float(sp.statistic))
        sp_p = _safe_float(float(sp.pvalue))
        kt_tau = _safe_float(float(kt.statistic))
        kt_p = _safe_float(float(kt.pvalue))

    ci = bootstrap_spearman_ci(y_true, y_score, n_boot=n_boot, seed=seed)
    pairwise = compute_pairwise_concordance(y_true, y_score)

    per_group: dict[str, Any] = {}
    if group_ids is not None:
        grouped: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
        for gid, g, s in zip(group_ids, y_true, y_score, strict=True):
            grouped[gid][0].append(int(g))
            grouped[gid][1].append(float(s))

        ndcg_lists: dict[int, list[float]] = {int(k): [] for k in ks}
        mrr_ge2: list[float] = []
        mrr_ge3: list[float] = []
        skipped = 0
        evaluated = 0
        for g_rels, g_scores in grouped.values():
            if len(g_rels) < 2 or max(g_rels) <= 0:
                skipped += 1
                continue
            evaluated += 1
            for k in ks:
                val = compute_ndcg_at_k(g_rels, g_scores, k=int(k))
                if val is not None:
                    ndcg_lists[int(k)].append(val)
            m2 = compute_mrr(g_rels, g_scores, relevant_threshold=2)
            if m2 is not None:
                mrr_ge2.append(m2)
            m3 = compute_mrr(g_rels, g_scores, relevant_threshold=3)
            if m3 is not None:
                mrr_ge3.append(m3)

        per_group = {
            "groups_evaluated": evaluated,
            "groups_skipped": skipped,
            "mean_ndcg": {
                f"@{k}": (_safe_float(float(np.mean(vals))) if vals else None)
                for k, vals in ndcg_lists.items()
            },
            "mean_mrr_grade_ge_2": _safe_float(float(np.mean(mrr_ge2))) if mrr_ge2 else None,
            "mean_mrr_grade_ge_3": _safe_float(float(np.mean(mrr_ge3))) if mrr_ge3 else None,
        }

    return {
        "n_pairs": len(y_true),
        "spearman_rho": sp_rho,
        "spearman_pvalue": sp_p,
        "spearman_bootstrap_ci95": ci,
        "kendall_tau": kt_tau,
        "kendall_pvalue": kt_p,
        "pairwise": pairwise,
        "per_jd_ranking": per_group,
    }


def _build_parsed_resume(resume_id: str, resume_text: str) -> ParsedResume:
    clean = clean_resume_text(resume_text)
    sections, warnings = segment_sections(clean)
    redaction = redact_pii(clean)
    return ParsedResume(
        source_filename=f"{resume_id}.txt",
        file_type="txt",
        page_count=1,
        raw_text=resume_text,
        clean_text=clean,
        redacted_text=redaction.redacted_text,
        sections=sections,
        word_count=len(clean.split()),
        parse_warnings=list(warnings),
        pii_redacted=True,
    )


def _build_job_spec(
    record: BenchmarkRecord,
    *,
    taxonomy: SkillTaxonomy,
    use_curated_jd_skills: bool,
) -> JobSpec:
    parsed_jd = parse_job_description(record.jd_text, title=record.jd_id, taxonomy=taxonomy)
    if not use_curated_jd_skills:
        return parsed_jd
    req = list(record.jd_required_skills)
    pref = list(record.jd_preferred_skills)
    combined = list(dict.fromkeys([*req, *pref]))
    return parsed_jd.model_copy(
        update={
            "required_skills": req,
            "preferred_skills": pref,
            "all_skills": combined,
        }
    )


def evaluate_benchmark(
    records: Sequence[BenchmarkRecord],
    *,
    encoder: EmbeddingEncoder | None = None,
    weight_presets: Mapping[str, Mapping[str, float]] | None = None,
    mode_label: str | None = None,
    taxonomy: SkillTaxonomy | None = None,
    use_curated_jd_skills: bool = False,
    n_boot: int = 500,
    seed: int = 42,
    include_component_ablations: bool = True,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Evaluate the matching engine across validated benchmark records.

    Returns aggregate-only metrics, score-by-grade distributions, role-family
    slices, and optional component ablations. Zero raw resume/JD text is
    included in the returned dictionary.
    """
    if not records:
        raise ValueError("Cannot evaluate an empty benchmark record list.")

    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    classification = _classify_records(records)
    active_mode = mode_label or ("hybrid_with_minilm" if encoder is not None else "lexical_skill_only")

    presets: dict[str, Mapping[str, float]] = (
        dict(weight_presets) if weight_presets is not None else {"default_40_30_15_15": dict(DEFAULT_MATCH_WEIGHTS)}
    )
    primary_preset_name = next(iter(presets))

    # Cache parsed profiles and JDs in memory after verifying consistent ID -> text mapping.
    profile_cache: dict[str, Any] = {}
    profile_hashes: dict[str, str] = {}
    jd_cache: dict[str, JobSpec] = {}
    jd_hashes: dict[str, str] = {}
    for rec in records:
        res_hash = _text_sha256(rec.resume_text)
        if rec.resume_id in profile_hashes:
            if profile_hashes[rec.resume_id] != res_hash:
                raise ValueError(
                    f"resume_id {rec.resume_id!r} reused with inconsistent resume_text ({rec.pair_id})."
                )
        else:
            profile_hashes[rec.resume_id] = res_hash
            parsed = _build_parsed_resume(rec.resume_id, rec.resume_text)
            profile_cache[rec.resume_id] = build_enriched_profile(
                parsed,
                taxonomy=tax,
                reference_date=reference_date,
            )

        jd_hash = _text_sha256(rec.jd_text)
        if rec.jd_id in jd_hashes:
            if jd_hashes[rec.jd_id] != jd_hash:
                raise ValueError(
                    f"jd_id {rec.jd_id!r} reused with inconsistent jd_text ({rec.pair_id})."
                )
        else:
            jd_hashes[rec.jd_id] = jd_hash
            jd_cache[rec.jd_id] = _build_job_spec(
                rec,
                taxonomy=tax,
                use_curated_jd_skills=use_curated_jd_skills,
            )

    y_true = [rec.relevance_grade for rec in records]
    group_ids = [rec.jd_id for rec in records]
    role_families = [rec.role_family for rec in records]

    # Collect component scores once (weights do not alter individual component scores).
    comp_scores: dict[str, list[float]] = {
        "semantic": [],
        "skill": [],
        "lexical": [],
        "experience": [],
    }
    preset_scores: dict[str, list[float]] = {name: [] for name in presets}
    empty_jd_skill_pairs = 0
    missing_exp_pairs = 0

    for rec in records:
        profile = profile_cache[rec.resume_id]
        job_spec = jd_cache[rec.jd_id]
        if not job_spec.all_skills:
            empty_jd_skill_pairs += 1
        if profile.parsed_resume.estimated_years_experience is None:
            missing_exp_pairs += 1

        # Compute base match once using primary preset.
        base_res, _ = match_resume_to_job_detailed(
            profile.parsed_resume,
            job_spec,
            profile=profile,
            encoder=encoder,
            taxonomy=tax,
            weights=presets[primary_preset_name],
            renormalize_missing=True,
            include_ats=False,
        )
        comp_scores["semantic"].append(base_res.semantic_score)
        comp_scores["skill"].append(base_res.skill_score)
        comp_scores["lexical"].append(base_res.lexical_score)
        comp_scores["experience"].append(base_res.experience_score)
        preset_scores[primary_preset_name].append(base_res.overall_score)

        for name, w_map in presets.items():
            if name == primary_preset_name:
                continue
            alt_res, _ = match_resume_to_job_detailed(
                profile.parsed_resume,
                job_spec,
                profile=profile,
                encoder=encoder,
                taxonomy=tax,
                weights=w_map,
                renormalize_missing=True,
                include_ats=False,
            )
            preset_scores[name].append(alt_res.overall_score)

    preset_results: dict[str, Any] = {}
    for name, scores in preset_scores.items():
        preset_results[name] = {
            "weights_config": {k: float(v) for k, v in presets[name].items()},
            "metrics": compute_ranking_metrics(
                y_true,
                scores,
                group_ids=group_ids,
                n_boot=n_boot,
                seed=seed,
            ),
            "score_by_grade": compute_score_by_grade(y_true, scores),
        }

    component_results: dict[str, Any] = {}
    if include_component_ablations:
        for comp_name, c_scores in comp_scores.items():
            if comp_name == "semantic" and encoder is None:
                continue
            component_results[comp_name] = {
                "metrics": compute_ranking_metrics(
                    y_true,
                    c_scores,
                    group_ids=group_ids,
                    n_boot=n_boot,
                    seed=seed,
                ),
                "score_by_grade": compute_score_by_grade(y_true, c_scores),
            }

    # Per-role-family slices using primary preset scores.
    primary_scores = preset_scores[primary_preset_name]
    family_buckets: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    for fam, g, s in zip(role_families, y_true, primary_scores, strict=True):
        family_buckets[fam][0].append(g)
        family_buckets[fam][1].append(s)
    role_slices: dict[str, Any] = {}
    for fam in sorted(family_buckets):
        f_y, f_s = family_buckets[fam]
        slice_metrics = compute_ranking_metrics(f_y, f_s, group_ids=None, n_boot=0, seed=seed)
        role_slices[fam] = {
            "n_pairs": len(f_y),
            "spearman_rho": slice_metrics["spearman_rho"],
            "pairwise_concordance": slice_metrics["pairwise"]["concordance"],
            "mean_score": round(float(np.mean(f_s)), 2),
        }

    grade_counts = Counter(y_true)
    return {
        "dataset_classification": classification,
        "is_synthetic_pipeline_validation": classification in {"synthetic_only", "mixed"},
        "disclaimer": (
            SYNTHETIC_WARNING if classification in {"synthetic_only", "mixed"} else REAL_WORLD_DISCLAIMER
        ),
        "mode": active_mode,
        "encoder_active": encoder is not None,
        "use_curated_jd_skills": use_curated_jd_skills,
        "record_count": len(records),
        "unique_resumes": len(profile_cache),
        "unique_jds": len(jd_cache),
        "grade_counts": {str(k): int(grade_counts[k]) for k in sorted(grade_counts)},
        "data_edge_counts": {
            "empty_jd_skill_pairs": empty_jd_skill_pairs,
            "missing_resume_experience_pairs": missing_exp_pairs,
        },
        "presets": preset_results,
        "component_ablations": component_results,
        "role_family_slices": role_slices,
    }
