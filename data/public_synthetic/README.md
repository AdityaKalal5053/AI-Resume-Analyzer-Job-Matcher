# Public Synthetic Dataset Package

> **SYNTHETIC DEMONSTRATION DATA ONLY — NOT REAL-WORLD HIRING DATA.**
> Every record in this folder is derived deterministically from the 13 authored synthetic demo files under `data/samples/` (`8` resumes + `5` job descriptions). It contains **no real personal information** and is **not** the training corpus for `E1_soft_50_50` or `B0_rf_baseline` (which were trained locally on private/gitignored `opensporks/resumes`).

## Contents

| File | Records | Format | Purpose |
|---|---:|---|---|
| `synthetic_resumes.csv` | `8` | CSV (UTF-8) | Structured catalog of `SYN-RES-01`–`SYN-RES-08` (`SYN-RES-08` stored **redacted only**) |
| `synthetic_jobs.csv` | `5` | CSV (UTF-8) | Structured catalog of `SYN-JD-01`–`SYN-JD-05` with curated required/preferred skills |
| `synthetic_resume_jd_pairs.jsonl` | `40` | JSONL | `8 × 5` Cartesian matrix strictly conforming to `data/benchmark/benchmark_schema.json` |
| `synthetic_resume_jd_pairs.csv` | `40` | CSV (UTF-8) | Flat tabular mirror of `synthetic_resume_jd_pairs.jsonl` for Excel/Pandas review |

## Grade Distribution (Rubric: `data/benchmark/ANNOTATION_RUBRIC.md`)

- Grade `3` (Strong Match): **`5`** pairs
- Grade `2` (Partial / Good Match): **`3`** pairs
- Grade `1` (Weak / Adjacent Match): **`17`** pairs
- Grade `0` (Poor / Mismatch): **`15`** pairs
- **Total:** **`40`** unique pairs (`SYN-001`–`SYN-040`)

## Privacy & Provenance Guarantees

- `SYN-RES-08` is derived from `data/samples/resumes/08_marketing_mismatch_with_fictional_pii.txt` with **all fictional header PII stripped/redacted** (`[NAME_REDACTED]`, `[EMAIL_REDACTED]`, `[PHONE_REDACTED]`, `[ADDRESS_REDACTED]`, `[PROFILE_LINK_REDACTED]`, `[DOB_REDACTED]`). Zero email, phone, street address, DOB, or URL values remain in any CSV or JSONL file in this directory.
- Every row in `synthetic_resume_jd_pairs.jsonl` sets `"source_type": "synthetic_authored"`, `"synthetic": true`, `"is_template": false`, and `"pii_checked": true`.
- CSV cells are sanitized against spreadsheet formula injection via `sanitize_csv_cell()`.
- Regenerate deterministically (reads `data/samples/` only — never `data/raw/` or `data/processed/`):
  ```powershell
  $env:PYTHONPATH = "src"
  D:\conda_envs\resume-matcher\python.exe scripts/build_public_synthetic_dataset.py
  ```

## Usage Restrictions

- Use for **internship inspection, UI/pipeline demonstration, schema validation, and offline smoke tests** only.
- Do **not** report metrics on these 40 synthetic pairs as real-world hiring accuracy or ML classifier performance.
- See [../../DATASET_CARD.md](../../DATASET_CARD.md) for full provenance of all datasets, including the private/local `opensporks/resumes` ML training corpus.
