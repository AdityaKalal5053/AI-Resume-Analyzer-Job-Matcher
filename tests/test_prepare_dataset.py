"""Tests for Phase 1B-3 dataset preparation, PII redaction, grouping, and splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from prepare_dataset import (  # noqa: E402
    DETECTION_PATTERNS,
    RAW_CSV_PATH,
    assign_group_stratified_splits,
    identify_near_duplicate_groups,
    redact_pii,
    sha256_file,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def test_raw_dataset_preserved_unchanged() -> None:
    summary = json.loads((PROCESSED_DIR / "prep_summary.json").read_text(encoding="utf-8"))
    expected_sha = "816a7cd985a9a41e3ce8d1e83cb7e1beb1e854a89c1cf1fd0d75494faaa0559d"
    assert RAW_CSV_PATH.exists()
    assert sha256_file(RAW_CSV_PATH) == expected_sha
    assert summary["raw_file"]["sha256_before"] == expected_sha
    assert summary["raw_file"]["sha256_after"] == expected_sha
    assert summary["raw_file"]["unchanged"] is True


def test_processed_outputs_schema_and_no_html() -> None:
    expected_files = [
        PROCESSED_DIR / "resumes_clean.csv",
        PROCESSED_DIR / "train.csv",
        PROCESSED_DIR / "val.csv",
        PROCESSED_DIR / "test.csv",
        PROCESSED_DIR / "prep_summary.json",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing output: {path}"

    clean_df = pd.read_csv(PROCESSED_DIR / "resumes_clean.csv")
    assert "Resume_html" not in clean_df.columns
    assert "Resume_str" not in clean_df.columns
    assert len(clean_df) == 2481
    assert clean_df["ID"].is_unique
    assert clean_df["text_hash"].is_unique
    assert (clean_df["word_count"] >= 50).all()
    assert clean_df["resume_text"].isna().sum() == 0


def test_split_integrity_no_group_or_hash_leakage() -> None:
    clean_df = pd.read_csv(PROCESSED_DIR / "resumes_clean.csv")
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    assert len(train_df) + len(val_df) + len(test_df) == len(clean_df)
    assert train_df["Category"].nunique() == 24
    assert val_df["Category"].nunique() == 24
    assert test_df["Category"].nunique() == 24

    for col in ("ID", "text_hash", "near_dup_group_id"):
        tr = set(train_df[col])
        va = set(val_df[col])
        te = set(test_df[col])
        assert tr.isdisjoint(va), f"Overlap between train and val on {col}"
        assert tr.isdisjoint(te), f"Overlap between train and test on {col}"
        assert va.isdisjoint(te), f"Overlap between val and test on {col}"


def test_processed_data_has_zero_detectable_residual_pii() -> None:
    clean_df = pd.read_csv(PROCESSED_DIR / "resumes_clean.csv")
    for name, pattern in DETECTION_PATTERNS.items():
        hits = int(
            clean_df["resume_text"].apply(lambda t, p=pattern: bool(p.search(str(t)))).sum()
        )
        assert hits == 0, f"Residual PII pattern {name!r} detected in {hits} rows"


def test_redact_pii_handles_synthetic_examples_and_is_idempotent() -> None:
    sample = (
        "Contact: alex.demo@example.com | Phone: (555) 123-4567 | "
        "LinkedIn: https://linkedin.com/in/alex-demo | "
        "GitHub: github.com/alex-demo | Site: https://example.org/portfolio | "
        "Address: 123 Maple Street, Sampletown | DOB: 12/05/1995 | SSN: 123-45-6789"
    )
    redacted, count = redact_pii(sample)
    assert count >= 6
    for secret in (
        "alex.demo@example.com",
        "123-4567",
        "linkedin.com/in/alex-demo",
        "github.com/alex-demo",
        "https://example.org",
        "123 Maple Street",
        "12/05/1995",
        "123-45-6789",
    ):
        assert secret not in redacted
    # Idempotency check
    redacted_twice, second_count = redact_pii(redacted)
    assert redacted_twice == redacted
    assert second_count == 0


def test_near_duplicate_grouping_retains_all_docs() -> None:
    docs = [
        "python sql machine learning pandas numpy scikit learn docker git model evaluation",
        "python sql machine learning pandas numpy scikit learn docker git model evaluation",
        "digital marketing seo content copywriting email campaigns analytics brand strategy",
    ]
    gids, gsizes, stats = identify_near_duplicate_groups(
        norm_texts=docs,
        ids=[10, 20, 30],
        categories=["IT", "IT", "MARKETING"],
        threshold=0.90,
    )
    assert len(gids) == 3
    assert gids[0] == gids[1]
    assert gids[0] != gids[2]
    assert gsizes == [2, 2, 1]
    assert stats["multi_doc_groups"] == 1
    assert stats["docs_in_multi_doc_groups"] == 2


def test_split_assignment_is_reproducible() -> None:
    clean_df = pd.read_csv(PROCESSED_DIR / "resumes_clean.csv")
    split_a = assign_group_stratified_splits(clean_df, random_state=42)
    split_b = assign_group_stratified_splits(clean_df, random_state=42)
    assert split_a.equals(split_b)
    assert split_a.equals(clean_df["split"])


def test_eda_figures_exist_and_non_empty() -> None:
    for fname in (
        "phase1b_category_distribution.png",
        "phase1b_text_length_distribution.png",
        "phase1b_pii_redaction_summary.png",
    ):
        p = FIGURES_DIR / fname
        assert p.exists(), f"Missing figure: {p}"
        assert p.stat().st_size > 10_000, f"Figure unexpectedly small: {p}"
