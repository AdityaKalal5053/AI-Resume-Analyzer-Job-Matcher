"""Reproducible Phase 1B-3 dataset preparation and EDA for opensporks/resumes.

Strictly preserves data/raw/opensporks_resumes_Resume.csv unchanged.
Outputs:
  - data/processed/resumes_clean.csv
  - data/processed/train.csv
  - data/processed/val.csv
  - data/processed/test.csv
  - data/processed/prep_summary.json
  - reports/figures/phase1b_category_distribution.png
  - reports/figures/phase1b_text_length_distribution.png
  - reports/figures/phase1b_pii_redaction_summary.png

Privacy guarantee: Never prints raw resume text or detected PII values.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "opensporks_resumes_Resume.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

EXPECTED_SOURCE_INFO = {
    "dataset_id": "opensporks/resumes",
    "pinned_revision_sha": "ed4cb5f3fd1ce7e0a0e74e1a09c1a3b702c2c2eb",
    "source_url": (
        "https://huggingface.co/datasets/opensporks/resumes/resolve/"
        "ed4cb5f3fd1ce7e0a0e74e1a09c1a3b702c2c2eb/Resume/Resume.csv"
    ),
    "upstream_kaggle_id": "snehaanbhawal/resume-dataset",
    "upstream_origin": "Scraped mock/sample resumes from livecareer.com",
    "license": "cc0-1.0",
}

MIN_WORD_COUNT = 50
NEAR_DUP_THRESHOLD = 0.90
RANDOM_STATE = 42

# Ordered PII patterns: profile links and URLs first, then emails, phones, addresses, DOB values.
PROFILE_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:linkedin\.com/in/|github\.com/)[A-Za-z0-9._\-/%?=&#]+",
    re.IGNORECASE,
)
PROFILE_LABEL_RE = re.compile(
    r"\b(?:linkedin|github)\s*[:\-]\s*(?!\[PROFILE_URL\])\S+",
    re.IGNORECASE,
)
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s])\d{3}[-.\s]\d{4}")
ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.'\-]+(?:\s+[A-Za-z0-9.'\-]+){0,2}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Way|Parkway|Pkwy)\.?\b",
    re.IGNORECASE,
)
# Redact DOB/date-of-birth when followed by a date-like value or label token
DOB_VALUE_RE = re.compile(
    r"\b(?:date\s+of\s+birth|d\.?\s*o\.?\s*b\.?)\s*[:\-]?\s*"
    r"(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}|"
    r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
    re.IGNORECASE,
)
DOB_KEYWORD_RE = re.compile(r"\b(?:date\s+of\s+birth|d\.o\.b\.?|dob)\b", re.IGNORECASE)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

DETECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": EMAIL_RE,
    "phone_us_like": PHONE_RE,
    "url_http_www": URL_RE,
    "profile_link": PROFILE_URL_RE,
    "profile_label": PROFILE_LABEL_RE,
    "street_address": ADDRESS_RE,
    "dob_with_value": DOB_VALUE_RE,
    "ssn_pattern": SSN_RE,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def redact_pii(text: str) -> tuple[str, int]:
    """Redact detectable PII patterns and return (redacted_text, total_replacements)."""
    total = 0
    for pattern, token in (
        (PROFILE_URL_RE, "[PROFILE_URL]"),
        (PROFILE_LABEL_RE, "[PROFILE_URL]"),
        (URL_RE, "[URL]"),
        (EMAIL_RE, "[EMAIL]"),
        (SSN_RE, "[SSN_REDACTED]"),
        (DOB_VALUE_RE, "[DOB_REDACTED]"),
        (PHONE_RE, "[PHONE]"),
        (ADDRESS_RE, "[ADDRESS]"),
    ):
        text, n = pattern.subn(token, text)
        total += n
    return text, total


def count_pii_rows(series: pd.Series) -> dict[str, int]:
    """Return aggregate count of rows matching each detectable PII pattern."""
    counts: dict[str, int] = {}
    for name, pattern in DETECTION_PATTERNS.items():
        counts[name] = int(series.apply(lambda t, p=pattern: bool(p.search(t))).sum())
    return counts


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def identify_near_duplicate_groups(
    norm_texts: list[str],
    ids: list[int],
    categories: list[str],
    threshold: float = NEAR_DUP_THRESHOLD,
) -> tuple[list[str], list[int], dict[str, int]]:
    """Identify connected components of documents with TF-IDF cosine >= threshold.

    Does NOT delete documents; returns group IDs and sizes for leakage-free splitting.
    """
    n = len(norm_texts)
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    matrix = vectorizer.fit_transform(norm_texts)
    uf = _UnionFind(n)
    edge_count = 0
    cross_category_edges = 0
    block_size = 250

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        sim = linear_kernel(matrix[start:end], matrix)
        for local_i in range(end - start):
            i = start + local_i
            js = np.where(sim[local_i] >= threshold)[0]
            for j in js:
                if j <= i:
                    continue
                uf.union(i, j)
                edge_count += 1
                if categories[i] != categories[j]:
                    cross_category_edges += 1

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        root = uf.find(i)
        clusters.setdefault(root, []).append(i)

    group_ids = [""] * n
    group_sizes = [1] * n
    multi_doc_clusters: list[list[int]] = []
    cross_category_groups = 0

    for members in sorted(clusters.values(), key=lambda m: min(ids[x] for x in m)):
        if len(members) > 1:
            multi_doc_clusters.append(members)
            cats = {categories[x] for x in members}
            if len(cats) > 1:
                cross_category_groups += 1
            gid = f"NDG-{len(multi_doc_clusters):04d}"
        else:
            gid = f"SINGLE-{ids[members[0]]}"
        for idx in members:
            group_ids[idx] = gid
            group_sizes[idx] = len(members)

    stats = {
        "threshold": threshold,
        "near_dup_edges": edge_count,
        "multi_doc_groups": len(multi_doc_clusters),
        "docs_in_multi_doc_groups": sum(len(m) for m in multi_doc_clusters),
        "max_group_size": max((len(m) for m in multi_doc_clusters), default=1),
        "cross_category_edges": cross_category_edges,
        "cross_category_groups": cross_category_groups,
        "total_groups_for_splitting": len(clusters),
    }
    return group_ids, group_sizes, stats


def assign_group_stratified_splits(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> pd.Series:
    """Assign each near-duplicate group entirely to train (70%), val (15%), or test (15%)."""
    group_records = (
        df.groupby("near_dup_group_id", sort=True)["Category"]
        .agg(lambda s: Counter(s).most_common(1)[0][0])
        .reset_index()
        .rename(columns={"Category": "group_category"})
    )
    groups = group_records["near_dup_group_id"].to_numpy()
    y = group_records["group_category"].to_numpy()

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
    train_idx, temp_idx = next(sss1.split(groups, y))

    temp_groups = groups[temp_idx]
    temp_y = y[temp_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    val_rel_idx, test_rel_idx = next(sss2.split(temp_groups, temp_y))

    group_to_split: dict[str, str] = {}
    for g in groups[train_idx]:
        group_to_split[str(g)] = "train"
    for g in temp_groups[val_rel_idx]:
        group_to_split[str(g)] = "val"
    for g in temp_groups[test_rel_idx]:
        group_to_split[str(g)] = "test"

    return df["near_dup_group_id"].map(group_to_split)


def generate_eda_figures(
    clean_df: pd.DataFrame,
    pii_before: dict[str, int],
    pii_after: dict[str, int],
    figures_dir: Path,
) -> list[str]:
    """Generate aggregate-only matplotlib EDA figures (no PII exposed)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Category distribution stacked by split
    ct = pd.crosstab(clean_df["Category"], clean_df["split"])
    for col in ("train", "val", "test"):
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[["train", "val", "test"]]
    ct["total"] = ct.sum(axis=1)
    ct = ct.sort_values("total", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(ct))
    ax.barh(y_pos, ct["train"], color="#1f77b4", label="Train (~70%)")
    ax.barh(y_pos, ct["val"], left=ct["train"], color="#ff7f0e", label="Validation (~15%)")
    ax.barh(
        y_pos,
        ct["test"],
        left=ct["train"] + ct["val"],
        color="#2ca02c",
        label="Test (~15%)",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ct.index, fontsize=9)
    ax.set_xlabel("Number of Cleaned Resumes")
    ax.set_title(f"Cleaned Resume Category Distribution by Group-Stratified Split (n = {len(clean_df)})")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    cat_path = figures_dir / "phase1b_category_distribution.png"
    fig.savefig(cat_path, dpi=150)
    plt.close(fig)
    generated.append(cat_path.relative_to(PROJECT_ROOT).as_posix())

    # 2. Word-count histogram
    wc = clean_df["word_count"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(wc, bins=40, color="#3b82f6", edgecolor="white", alpha=0.88)
    ax.axvline(float(wc.median()), color="#ef4444", linestyle="--", linewidth=1.8, label=f"Median: {int(wc.median())} words")
    ax.axvline(float(wc.mean()), color="#10b981", linestyle="-.", linewidth=1.8, label=f"Mean: {wc.mean():.1f} words")
    ax.set_xlabel("Word Count (PII-Redacted Cleaned Resume Text)")
    ax.set_ylabel("Number of Resumes")
    ax.set_title("Resume Word Count Distribution After Cleaning & PII Redaction")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    wc_path = figures_dir / "phase1b_text_length_distribution.png"
    fig.savefig(wc_path, dpi=150)
    plt.close(fig)
    generated.append(wc_path.relative_to(PROJECT_ROOT).as_posix())

    # 3. PII redaction before vs after (aggregate counts only)
    labels = list(pii_before.keys())
    before_vals = [pii_before[k] for k in labels]
    after_vals = [pii_after[k] for k in labels]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, before_vals, width, color="#e11d48", label="Before Redaction (rows)")
    ax.bar(x + width / 2, after_vals, width, color="#16a34a", label="After Redaction (residual rows)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Matching Rows (Aggregate Count)")
    ax.set_title("Detectable PII Pattern Counts: Before vs After Automated Redaction")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    pii_path = figures_dir / "phase1b_pii_redaction_summary.png"
    fig.savefig(pii_path, dpi=150)
    plt.close(fig)
    generated.append(pii_path.relative_to(PROJECT_ROOT).as_posix())

    return generated


def prepare_dataset(
    raw_csv_path: Path = RAW_CSV_PATH,
    processed_dir: Path = PROCESSED_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, object]:
    """Execute full reproducible cleaning, grouping, PII redaction, splitting, and EDA."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_csv_path}")

    raw_sha_before = sha256_file(raw_csv_path)
    raw_size_bytes = raw_csv_path.stat().st_size

    df = pd.read_csv(raw_csv_path)
    raw_row_count = int(len(df))
    raw_columns = list(df.columns)

    # Drop Resume_html strictly before any processing or export
    df = df[["ID", "Category", "Resume_str"]].copy()
    df["ID"] = df["ID"].astype(int)
    df["Category"] = df["Category"].astype(str).str.strip()
    df["raw_clean_text"] = df["Resume_str"].fillna("").astype(str).apply(clean_whitespace)
    df = df.sort_values("ID", ascending=True).reset_index(drop=True)

    # Remove empty / invalid (< MIN_WORD_COUNT words) rows
    raw_wc = df["raw_clean_text"].apply(lambda t: len(t.split()))
    valid_mask = raw_wc >= MIN_WORD_COUNT
    dropped_empty_or_short = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy().reset_index(drop=True)

    # Exact deduplication using normalized text SHA-256
    df["norm_for_dedup"] = df["raw_clean_text"].apply(normalize_for_dedup)
    df["text_hash"] = df["norm_for_dedup"].apply(sha256_text)
    before_exact = len(df)
    df = df.drop_duplicates(subset=["text_hash"], keep="first").reset_index(drop=True)
    dropped_exact_duplicates = int(before_exact - len(df))

    # Measure pre-redaction PII counts (aggregate only)
    pii_before = count_pii_rows(df["raw_clean_text"])
    dob_keyword_before = int(df["raw_clean_text"].apply(lambda t: bool(DOB_KEYWORD_RE.search(t))).sum())

    # Apply PII redaction
    redacted_pairs = df["raw_clean_text"].apply(redact_pii)
    df["resume_text"] = [pair[0] for pair in redacted_pairs]
    df["pii_redactions_applied"] = [pair[1] for pair in redacted_pairs]
    total_pii_replacements = int(df["pii_redactions_applied"].sum())

    # Verify residual detectable PII counts (aggregate only)
    pii_after = count_pii_rows(df["resume_text"])
    dob_keyword_after = int(df["resume_text"].apply(lambda t: bool(DOB_KEYWORD_RE.search(t))).sum())

    # Recompute lengths on final cleaned text
    df["word_count"] = df["resume_text"].apply(lambda t: len(t.split()))
    df["char_count"] = df["resume_text"].str.len()

    # Identify near-duplicate connected groups (DO NOT DELETE)
    group_ids, group_sizes, near_dup_stats = identify_near_duplicate_groups(
        norm_texts=df["norm_for_dedup"].tolist(),
        ids=df["ID"].tolist(),
        categories=df["Category"].tolist(),
        threshold=NEAR_DUP_THRESHOLD,
    )
    df["near_dup_group_id"] = group_ids
    df["near_dup_group_size"] = group_sizes

    # Group-aware stratified split (70 / 15 / 15)
    df["split"] = assign_group_stratified_splits(df, random_state=RANDOM_STATE)

    # Assert zero leakage across splits
    split_groups = {
        s: set(df.loc[df["split"] == s, "near_dup_group_id"]) for s in ("train", "val", "test")
    }
    split_hashes = {
        s: set(df.loc[df["split"] == s, "text_hash"]) for s in ("train", "val", "test")
    }
    assert split_groups["train"].isdisjoint(split_groups["val"])
    assert split_groups["train"].isdisjoint(split_groups["test"])
    assert split_groups["val"].isdisjoint(split_groups["test"])
    assert split_hashes["train"].isdisjoint(split_hashes["val"])
    assert split_hashes["train"].isdisjoint(split_hashes["test"])
    assert split_hashes["val"].isdisjoint(split_hashes["test"])

    # Final processed columns (Resume_html and raw_clean_text excluded!)
    out_cols = [
        "ID",
        "Category",
        "resume_text",
        "word_count",
        "char_count",
        "text_hash",
        "near_dup_group_id",
        "near_dup_group_size",
        "pii_redactions_applied",
        "split",
    ]
    clean_df = df[out_cols].copy()

    processed_dir.mkdir(parents=True, exist_ok=True)
    clean_path = processed_dir / "resumes_clean.csv"
    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "val.csv"
    test_path = processed_dir / "test.csv"

    clean_df.to_csv(clean_path, index=False, encoding="utf-8")
    clean_df.loc[clean_df["split"] == "train"].to_csv(train_path, index=False, encoding="utf-8")
    clean_df.loc[clean_df["split"] == "val"].to_csv(val_path, index=False, encoding="utf-8")
    clean_df.loc[clean_df["split"] == "test"].to_csv(test_path, index=False, encoding="utf-8")

    # Generate aggregate EDA figures
    figures = generate_eda_figures(clean_df, pii_before, pii_after, figures_dir)

    # Confirm raw file SHA-256 unchanged
    raw_sha_after = sha256_file(raw_csv_path)
    assert raw_sha_before == raw_sha_after, "Raw file checksum changed unexpectedly!"

    # Build per-category split counts
    ct = pd.crosstab(clean_df["Category"], clean_df["split"])
    per_category_splits: dict[str, dict[str, int]] = {}
    for cat in sorted(clean_df["Category"].unique()):
        per_category_splits[str(cat)] = {
            "total": int((clean_df["Category"] == cat).sum()),
            "train": int(ct.loc[cat, "train"]) if "train" in ct.columns else 0,
            "val": int(ct.loc[cat, "val"]) if "val" in ct.columns else 0,
            "test": int(ct.loc[cat, "test"]) if "test" in ct.columns else 0,
        }

    minority_classes = {
        cat: vals for cat, vals in per_category_splits.items() if vals["total"] < 70
    }

    summary: dict[str, object] = {
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "source": EXPECTED_SOURCE_INFO,
        "raw_file": {
            "path": raw_csv_path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": raw_size_bytes,
            "sha256_before": raw_sha_before,
            "sha256_after": raw_sha_after,
            "unchanged": raw_sha_before == raw_sha_after,
            "raw_rows": raw_row_count,
            "raw_columns": raw_columns,
        },
        "cleaning": {
            "dropped_columns": ["Resume_html"],
            "min_word_count_threshold": MIN_WORD_COUNT,
            "dropped_empty_or_short_rows": dropped_empty_or_short,
            "dropped_exact_duplicates": dropped_exact_duplicates,
            "final_clean_rows": int(len(clean_df)),
            "word_count_min": int(clean_df["word_count"].min()),
            "word_count_median": int(clean_df["word_count"].median()),
            "word_count_mean": round(float(clean_df["word_count"].mean()), 1),
            "word_count_max": int(clean_df["word_count"].max()),
        },
        "near_duplicates": {
            "policy": "retain_all_and_group_split_no_auto_delete",
            "method": "TF-IDF (1-2 grams, max_features=20000, sublinear_tf=True, min_df=2) cosine >= 0.90 + Union-Find connected components",
            **near_dup_stats,
        },
        "pii_redaction": {
            "total_regex_replacements": total_pii_replacements,
            "rows_with_redactions": int((clean_df["pii_redactions_applied"] > 0).sum()),
            "matching_rows_before": pii_before,
            "matching_rows_after_residual": pii_after,
            "dob_keyword_rows_before": dob_keyword_before,
            "dob_keyword_rows_after_note": (
                f"{dob_keyword_after} rows still contain standalone DOB/date-of-birth keyword tokens "
                "without matching structured date values (manual spot-check recommended before external sharing)."
            ),
        },
        "splits": {
            "random_state": RANDOM_STATE,
            "strategy": "Group-aware StratifiedShuffleSplit (70% train / 15% val / 15% test)",
            "counts": {
                "train": int((clean_df["split"] == "train").sum()),
                "val": int((clean_df["split"] == "val").sum()),
                "test": int((clean_df["split"] == "test").sum()),
            },
            "categories_total": int(clean_df["Category"].nunique()),
            "categories_in_train": int(clean_df.loc[clean_df["split"] == "train", "Category"].nunique()),
            "categories_in_val": int(clean_df.loc[clean_df["split"] == "val", "Category"].nunique()),
            "categories_in_test": int(clean_df.loc[clean_df["split"] == "test", "Category"].nunique()),
            "cross_split_group_overlap": 0,
            "cross_split_hash_overlap": 0,
            "minority_classes_under_70_rows": minority_classes,
            "per_category_splits": per_category_splits,
        },
        "outputs": {
            "resumes_clean_csv": clean_path.relative_to(PROJECT_ROOT).as_posix(),
            "train_csv": train_path.relative_to(PROJECT_ROOT).as_posix(),
            "val_csv": val_path.relative_to(PROJECT_ROOT).as_posix(),
            "test_csv": test_path.relative_to(PROJECT_ROOT).as_posix(),
            "figures": figures,
        },
    }

    summary_path = processed_dir / "prep_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    summary = prepare_dataset()
    cleaning = summary["cleaning"]
    nd = summary["near_duplicates"]
    pii = summary["pii_redaction"]
    splits = summary["splits"]
    raw_file = summary["raw_file"]

    print("PHASE 1B-3 DATASET PREPARATION: PASSED")
    print(f"Raw SHA-256 unchanged: {raw_file['unchanged']} ({raw_file['sha256_after']})")
    print(f"Raw rows: {raw_file['raw_rows']} -> Clean rows: {cleaning['final_clean_rows']}")
    print(
        f"Dropped empty/short: {cleaning['dropped_empty_or_short_rows']}, "
        f"exact duplicates: {cleaning['dropped_exact_duplicates']}"
    )
    print(
        f"Near-dup groups (>= {nd['threshold']}): {nd['multi_doc_groups']} groups "
        f"({nd['docs_in_multi_doc_groups']} docs, max size {nd['max_group_size']}, "
        f"cross-cat groups {nd['cross_category_groups']})"
    )
    print(
        f"PII replacements: {pii['total_regex_replacements']} across "
        f"{pii['rows_with_redactions']} rows"
    )
    print(f"PII rows before: {pii['matching_rows_before']}")
    print(f"PII rows after (residual): {pii['matching_rows_after_residual']}")
    print(f"Splits: {splits['counts']}")
    print(
        f"Categories present: total={splits['categories_total']}, "
        f"train={splits['categories_in_train']}, val={splits['categories_in_val']}, "
        f"test={splits['categories_in_test']}"
    )
    print(f"Minority classes (<70 rows): {splits['minority_classes_under_70_rows']}")
    print(f"Figures generated: {summary['outputs']['figures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
