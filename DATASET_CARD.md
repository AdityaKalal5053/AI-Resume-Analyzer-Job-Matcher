# Dataset Card — AI Resume Analyzer & Job Matcher

> **Status:** **Phase 1A (local baseline) + Phase 1B-3 (cleaned, PII-redacted, group-stratified public resume corpus) complete.** Phase 3C baseline training (`B0`, `models/role_classifier.joblib`), Option 2 CV experiments, validation comparison, and one-time locked `test.csv` evaluation (`models/phase3c_final_test_metrics.json`: **`E1_soft_50_50` Macro F1 `0.6745`** vs `B0_rf_baseline` `0.6305`) are complete. **`models/role_classifier_e1.joblib` (`E1_soft_50_50`) is promoted as the default optional auxiliary role classifier** (`B0` remains preserved unchanged). Manual auditing of a 30–50 pair resume–JD relevance benchmark and optional O*NET enrichment remain future steps.

## 1. Purpose & Scope
This document records provenance, licensing, schema, cleaning/deduplication rules, PII handling, actual executed statistics, and known limitations for every dataset, taxonomy, benchmark template, and synthetic sample used in this project.

**CRITICAL DISTINCTION:**
- **`opensporks/resumes`** (`data/raw/` → `data/processed/`) is a public corpus of web-scraped resume examples for supervised ML role classification (`24` categories).
- **`data/samples/`** and **`data/benchmark/resume_jd_benchmark_template.jsonl`** are **100% synthetic** (`synthetic: true`), authored locally for UI demos, pipeline tests, and schema validation. They are **NOT** real-world hiring data and **MUST NOT** be reported as real-world evaluation metrics.

## 2. Dataset Inventory & Provenance

| Path | Contents | Source & License | Type | Status |
|---|---|---|---|---|
| `data/raw/opensporks_resumes_Resume.csv` | Raw unmodified CSV (`2,484` rows, `53.67 MB`, gitignored) | [opensporks/resumes](https://huggingface.co/datasets/opensporks/resumes/resolve/ed4cb5f3fd1ce7e0a0e74e1a09c1a3b702c2c2eb/Resume/Resume.csv) (mirror of Kaggle `snehaanbhawal/resume-dataset`; scraped `livecareer.com` examples), **`cc0-1.0`** | Public scraped sample resumes | Verified, immutable |
| `data/processed/resumes_clean.csv`, `train.csv`, `val.csv`, `test.csv`, `prep_summary.json` | Cleaned, exact-deduplicated, PII-redacted, group-stratified corpus (`2,481` rows, no HTML) | Derived reproducibly via `scripts/prepare_dataset.py` (`random_state=42`) | Processed public corpus | Verified (Phase 1B-3) |
| `data/taxonomy/skills_taxonomy.json` & `taxonomy_metadata.json` | `242` canonical skills, `317` aliases, `76` `exact_match_only` guards | Manually curated locally (ESCO/O*NET-style; **not** an official ESCO/O*NET import; `0` external URIs) | Curated local ontology | Verified (Phase 1A) |
| `data/benchmark/ANNOTATION_RUBRIC.md`, `benchmark_schema.json`, `resume_jd_benchmark_template.jsonl` | Rubric (grades `0–3`), JSON Schema, and `4` schema template rows | Authored locally (`synthetic: true`, `is_template: true`) | **Synthetic template only** | Schema verified; real 30–50 pair audit pending |
| `data/samples/` (`8` resumes, `5` JDs, `manifest.json`) | Demo profiles & JDs (`SYN-RES-08` holds strictly fictional PII) | Authored locally (`dataset_synthetic: true`) | **Synthetic demo data only** | Verified (Phase 1A) |
| `data/public_synthetic/` (`synthetic_resumes.csv`, `synthetic_jobs.csv`, `synthetic_resume_jd_pairs.{csv,jsonl}`, `README.md`) | Tabular internship package: `8` resumes (`SYN-RES-08` **redacted only**), `5` JDs, `40` rubric-graded pairs (`0–3`) | Derived deterministically from `data/samples/` via `scripts/build_public_synthetic_dataset.py` | **Synthetic demo/schema package only** (not `E1` training data) | Verified (`tests/test_public_synthetic_dataset.py`) |

## 3. Raw File Integrity (`data/raw/opensporks_resumes_Resume.csv`)
- **Pinned HF Revision SHA:** `ed4cb5f3fd1ce7e0a0e74e1a09c1a3b702c2c2eb`
- **File Size:** `56,273,235` bytes (`53.67 MB`)
- **SHA-256 (Verified Before & After Preparation):** `816a7cd985a9a41e3ce8d1e83cb7e1beb1e854a89c1cf1fd0d75494faaa0559d` (`unchanged: true`)
- **Raw Schema:** `ID` (`int64`), `Resume_str` (`object`), `Resume_html` (`object`), `Category` (`object`) — `2,484` rows, `0` nulls, `2,484` unique IDs.
- **Note:** `data/raw/*` is strictly gitignored (except `.gitkeep`).

## 4. Phase 1B-3 Cleaning, Deduplication & Grouping Statistics (`scripts/prepare_dataset.py`)
- **Dropped column:** `Resume_html` (excluded from all processed outputs to avoid raw HTML markup URLs/links).
- **Empty/short records dropped (`< 50` words):** `1` row.
- **Exact duplicates dropped (normalized SHA-256 `text_hash`, keep lowest `ID`):** `2` rows.
- **Final cleaned rows:** **`2,481`** (word count: min `113`, median `757`, mean `811.6`, max `5,190`).
- **Near-duplicate policy (NO auto-deletion):**
  - Method: TF-IDF (`1–2` grams, `max_features=20000`, `sublinear_tf=True`, `min_df=2`), exact blockwise cosine similarity `>= 0.90`, Union-Find connected components.
  - Multi-doc connected groups: **`10` groups** (`21` total docs, max group size `3`, **`0` cross-category edges/groups**).
  - Total groups for splitting: **`2,470`**. Every connected group is assigned **entirely within one split** to prevent leakage.

## 5. Group-Aware Stratified Split (`random_state=42`)
- **Strategy:** Two-stage group-aware `StratifiedShuffleSplit` (`70%` train / `15%` validation / `15%` test).
- **Counts:** **`train`: `1,738`**, **`val`: `371`**, **`test`: `372`** (sum = `2,481`).
- **Category coverage:** All **`24`** categories present in `train`, `val`, and `test`.
- **Leakage check:** `0` cross-split overlap on `ID`, `text_hash`, and `near_dup_group_id`.
- **Minority-class limitation (`< 70` cleaned rows):**
  - `AGRICULTURE`: `63` total (`44` train / `10` val / `9` test)
  - `AUTOMOBILE`: `36` total (`25` train / `6` val / `5` test)
  - `BPO`: `22` total (`15` train / `4` val / `3` test) — *very small validation/test counts; per-class metrics on `BPO` will have high variance and must be reported transparently alongside Macro F1 and Weighted F1.*
- **Processed CSV columns:** `ID`, `Category`, `resume_text`, `word_count`, `char_count`, `text_hash`, `near_dup_group_id`, `near_dup_group_size`, `pii_redactions_applied`, `split`.

## 6. Privacy & PII Handling
- **Total automated regex replacements:** **`481`** across **`215`** rows.
- **Aggregate matching row counts (zero actual PII printed):**

| Pattern | Before Redaction | After Redaction (Residual) |
|---|---:|---:|
| `email` | `19` | **`0`** |
| `phone_us_like` | `57` | **`0`** |
| `url_http_www` | `99` | **`0`** |
| `profile_link` (`linkedin.com/in/`, `github.com/`) | `21` | **`0`** |
| `profile_label` (`LinkedIn:` / `GitHub:`) | `1` | **`0`** |
| `street_address` | `65` | **`0`** |
| `dob_with_value` | `13` | **`0`** |
| `ssn_pattern` | `0` | **`0`** |

- **Residual DOB keyword caveat:** `45` rows contained `DOB` / `date of birth` keywords pre-redaction; `13` matched structured date values and were redacted to `[DOB_REDACTED]`. **`32` rows** still contain standalone `DOB`/`date-of-birth` keyword tokens without matching structured date patterns (e.g., blank form labels or unconventional formats) — manual spot-check is recommended before any external redistribution.
- **Residual indirect-identifier risk:** Free-text resumes may still contain indirect identifiers (rare school + year + niche employer combinations), non-US phone formats, or unmasked person names outside standard header templates.
- **Synthetic fictional PII sample:** `SYN-RES-08` (`08_marketing_mismatch_with_fictional_pii.txt`) intentionally contains **strictly fictional** placeholder PII (`Jordan Taylor`, `jordan.taylor@example.com`, `+1-555-0199`, `123 Example Street, Sampletown, NY 00001`, `example.com` links, fictional DOB `01/01/1995`) strictly for Phase 2 PII redaction unit testing.

## 7. EDA Figures (`reports/figures/`, Aggregate Only)
- `reports/figures/phase1b_category_distribution.png` — 24-category stacked counts across `train`/`val`/`test`.
- `reports/figures/phase1b_text_length_distribution.png` — cleaned resume word-count histogram with median/mean markers.
- `reports/figures/phase1b_pii_redaction_summary.png` — before vs after detectable PII row counts.

## 8. Phase 1A Baseline Summary & Public Synthetic Package
- **Taxonomy (`scripts/validate_taxonomy.py`):** `242` canonical skills (`tool: 113`, `domain: 79`, `technical: 40`, `soft: 10`), `317` aliases, `76` `exact_match_only` guards, `0` external URIs.
- **Synthetic samples (`scripts/validate_samples.py`):** `8` resumes (`178–267` words), `5` JDs (`141–157` words), `4` synthetic benchmark template rows (`grades {0:1, 1:1, 2:1, 3:1}`).
- **Public synthetic tabular package (`data/public_synthetic/`):** `8` resumes (`SYN-RES-08` stored **redacted only** with zero detectable PII/URLs/emails/phones/addresses/DOB), `5` JDs, and `40` deterministic pairs (`grades {0:15, 1:17, 2:3, 3:5}`) matching `benchmark_schema.json`. Strictly synthetic demonstration/schema data — **not** real-world hiring data and **not** the `E1_soft_50_50` training corpus.

## 9. Known Limitations
- **Scraped upstream provenance:** `opensporks/resumes` originates from `livecareer.com` sample resumes (CC0-1.0 on HF/Kaggle). Its text formatting and template placeholders (`Company Name`, `City, State`) differ from real applicant PDFs; classifier metrics on this dataset reflect performance on this benchmark corpus, not arbitrary real-world hiring pipelines.
- **Class imbalance:** `AGRICULTURE` (`63`), `AUTOMOBILE` (`36`), and `BPO` (`22`) have substantially fewer examples than the remaining `21` categories (`96–120` rows).
- **No audited real-world resume–JD relevance pairs yet:** `resume_jd_benchmark_template.jsonl` holds `4` synthetic schema examples only. A manually audited `30–50` pair benchmark (grades `0–3`) is still required for a future matching/ablation evaluation.
