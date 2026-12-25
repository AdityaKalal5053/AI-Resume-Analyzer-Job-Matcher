"""Compute aggregate inter-annotator or intra-annotator QC metrics (Phase 3-BM2-C).

PRIVACY & SAFETY INVARIANTS:
- Strictly offline; uses existing scikit-learn and SciPy only (zero new packages).
- Explicitly distinguishes ``inter_annotator`` (two independent humans A vs B)
  from ``intra_annotator`` (single-annotator blind re-grade round 1 vs round 2) —
  never conflates the two.
- Outputs aggregate metrics and opaque ``pair_id`` disagreement lists ONLY —
  never outputs raw CV/JD text or annotator rationales.
- Requires graded input files to reside strictly inside gitignored
  ``data/benchmark/private/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from resume_matcher.config import BENCHMARK_DIR

PRIVATE_BENCHMARK_DIR = BENCHMARK_DIR / "private"
DEFAULT_KAPPA_THRESHOLD = 0.75
VALID_GRADES = (0, 1, 2, 3)


def _assert_private_path(path: Path) -> None:
    resolved = path.resolve()
    private_root = PRIVATE_BENCHMARK_DIR.resolve()
    if resolved != private_root and not resolved.is_relative_to(private_root):
        raise ValueError(
            "Input annotation files must reside strictly inside data/benchmark/private/."
        )


def _load_grades_jsonl(path: Path, label: str) -> dict[str, int]:
    _assert_private_path(path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Graded annotation file not found: {path.name}")

    grades: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="\n") as f:
        for line_no, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, Mapping):
                raise ValueError(f"{label} line {line_no}: expected JSON object.")
            pair_id = str(row.get("pair_id", "") or "").strip()
            if not pair_id:
                raise ValueError(f"{label} line {line_no}: missing pair_id.")
            if pair_id in grades:
                raise ValueError(f"{label} line {line_no}: duplicate pair_id {pair_id!r}.")
            grade = row.get("relevance_grade")
            if not isinstance(grade, int) or isinstance(grade, bool) or grade not in VALID_GRADES:
                raise ValueError(
                    f"{label} line {line_no} ({pair_id}): relevance_grade must be an integer in 0..3."
                )
            grades[pair_id] = grade

    if not grades:
        raise ValueError(f"{label}: contains zero graded records.")
    return grades


def compute_qc_metrics(
    grades_a: Mapping[str, int],
    grades_b: Mapping[str, int],
    *,
    qc_mode: str = "inter_annotator",
    kappa_threshold: float = DEFAULT_KAPPA_THRESHOLD,
    family_by_pair_id: Mapping[str, str] | None = None,
    low_n_threshold: int = 5,
) -> dict[str, Any]:
    """Compute quadratic weighted Cohen's kappa and agreement diagnostics."""
    if qc_mode not in {"inter_annotator", "intra_annotator"}:
        raise ValueError("qc_mode must be 'inter_annotator' or 'intra_annotator'.")

    keys_a = set(grades_a.keys())
    keys_b = set(grades_b.keys())
    if keys_a != keys_b:
        missing_in_b = sorted(keys_a - keys_b)[:5]
        missing_in_a = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            f"pair_id mismatch between annotation files "
            f"(missing_in_b={missing_in_b}, missing_in_a={missing_in_a})."
        )

    pair_ids = sorted(keys_a)
    y_a = [int(grades_a[pid]) for pid in pair_ids]
    y_b = [int(grades_b[pid]) for pid in pair_ids]
    n = len(pair_ids)

    arr_a = np.asarray(y_a, dtype=np.int64)
    arr_b = np.asarray(y_b, dtype=np.int64)
    both_constant_equal = bool(np.all(arr_a == arr_a[0]) and np.all(arr_b == arr_b[0]) and arr_a[0] == arr_b[0])

    if both_constant_equal:
        qw_kappa: float | None = None
        meets_threshold: bool | None = None
    else:
        raw_kappa = float(cohen_kappa_score(y_a, y_b, labels=list(VALID_GRADES), weights="quadratic"))
        qw_kappa = round(raw_kappa, 4) if math.isfinite(raw_kappa) else None
        meets_threshold = bool(qw_kappa >= kappa_threshold) if qw_kappa is not None else None

    if np.all(arr_a == arr_a[0]) or np.all(arr_b == arr_b[0]):
        sp_rho: float | None = None
    else:
        raw_sp = float(spearmanr(arr_a, arr_b).statistic)
        sp_rho = round(raw_sp, 4) if math.isfinite(raw_sp) else None

    diffs = [abs(a - b) for a, b in zip(y_a, y_b, strict=True)]
    exact_n = sum(1 for d in diffs if d == 0)
    within_one_n = sum(1 for d in diffs if d <= 1)
    diff_1_ids = [pid for pid, d in zip(pair_ids, diffs, strict=True) if d == 1]
    diff_ge2_ids = [pid for pid, d in zip(pair_ids, diffs, strict=True) if d >= 2]

    matrix = [[0 for _ in VALID_GRADES] for _ in VALID_GRADES]
    for a, b in zip(y_a, y_b, strict=True):
        matrix[a][b] += 1

    margin_a = Counter(y_a)
    margin_b = Counter(y_b)

    per_family: dict[str, dict[str, Any]] = {}
    if family_by_pair_id is not None:
        fam_buckets: dict[str, list[int]] = defaultdict(list)
        for pid, d in zip(pair_ids, diffs, strict=True):
            fam = str(family_by_pair_id.get(pid, "unknown"))
            fam_buckets[fam].append(d)
        for fam in sorted(fam_buckets):
            ds = fam_buckets[fam]
            fn = len(ds)
            per_family[fam] = {
                "n_pairs": fn,
                "exact_agreement": round(sum(1 for d in ds if d == 0) / fn, 4),
                "diff_1_count": sum(1 for d in ds if d == 1),
                "diff_ge_2_count": sum(1 for d in ds if d >= 2),
                "low_n_flag": fn < low_n_threshold,
            }

    return {
        "qc_mode": qc_mode,
        "n_pairs_compared": n,
        "quadratic_weighted_kappa": qw_kappa,
        "kappa_threshold": kappa_threshold,
        "meets_threshold": meets_threshold,
        "exact_agreement_rate": round(exact_n / n, 4),
        "within_one_agreement_rate": round(within_one_n / n, 4),
        "spearman_rho": sp_rho,
        "confusion_matrix_4x4": matrix,
        "confusion_matrix_grades": list(VALID_GRADES),
        "grade_margins": {
            "annotator_a": {str(g): int(margin_a[g]) for g in VALID_GRADES},
            "annotator_b": {str(g): int(margin_b[g]) for g in VALID_GRADES},
        },
        "disagreement_summary": {
            "exact_match_count": exact_n,
            "diff_1_count": len(diff_1_ids),
            "diff_ge_2_count": len(diff_ge2_ids),
            "adjudication_diff_1_pair_ids": diff_1_ids,
            "adjudication_mandatory_diff_ge_2_pair_ids": diff_ge2_ids,
        },
        "per_family_disagreements": per_family,
    }


def _load_family_map(provenance_path: Path) -> dict[str, str]:
    _assert_private_path(provenance_path)
    doc = json.loads(provenance_path.read_text(encoding="utf-8"))
    pairs = doc.get("pairs", {})
    return {str(pid): str(meta.get("role_family", "unknown")) for pid, meta in pairs.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute aggregate-only annotation QC metrics (zero raw text output)."
    )
    parser.add_argument("--annotator-a", type=Path, required=True, help="Graded JSONL for annotator A (or round 1).")
    parser.add_argument("--annotator-b", type=Path, required=True, help="Graded JSONL for annotator B (or round 2).")
    parser.add_argument(
        "--mode",
        choices=("inter_annotator", "intra_annotator"),
        default="inter_annotator",
        help="Explicitly distinguish dual-human A/B vs solo blind re-grade.",
    )
    parser.add_argument("--kappa-threshold", type=float, default=DEFAULT_KAPPA_THRESHOLD)
    parser.add_argument("--provenance-map", type=Path, default=None, help="Optional private pair_provenance_map.json.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save aggregate QC JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    grades_a = _load_grades_jsonl(args.annotator_a, "annotator_a")
    grades_b = _load_grades_jsonl(args.annotator_b, "annotator_b")
    family_map = _load_family_map(args.provenance_map) if args.provenance_map is not None else None

    summary = compute_qc_metrics(
        grades_a,
        grades_b,
        qc_mode=args.mode,
        kappa_threshold=args.kappa_threshold,
        family_by_pair_id=family_map,
    )
    formatted = json.dumps(summary, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
