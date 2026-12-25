# Resume–JD Relevance Annotation Rubric

> **Status:** Phase 1A local rubric and template specification. No real-world audited benchmark dataset has been downloaded or finalized yet.

## 1. Purpose
This rubric defines a consistent, transparent 0–3 relevance scale for evaluating resume-to-job-description matching and ranking (for example, Spearman rank correlation and NDCG@k in Phase 7).

All template rows currently stored in `resume_jd_benchmark_template.jsonl` are **synthetic template examples** (`"synthetic": true`, `"is_template": true`) solely to validate the schema. They MUST NOT be reported as real-world evaluation metrics.

## 2. Relevance Grades (0–3)

| Grade | Label | Criteria |
|---|---|---|
| **3** | **Strong Match** | Core role domain clearly aligns; candidate demonstrates **most or all required skills** (generally ≥75% including clearly equivalent skills); experience band meets or exceeds the target level (within ~0.5–1 yr flexibility). |
| **2** | **Partial / Good Match** | Same or closely adjacent role family; candidate has meaningful transferable/core skills (~40–74% of required skills) but lacks 1–3 key required skills, tooling depth, or exact years of experience. |
| **1** | **Weak / Adjacent Match** | Broadly related industry or technical background, but role focus differs significantly and **most required skills are missing** (~10–39% overlap). Would require substantial ramp-up or retraining. |
| **0** | **Poor / Mismatch** | Unrelated role domain and core responsibilities (e.g., non-technical marketing profile vs cloud infrastructure engineering role); negligible or zero relevant required-skill overlap (<10%). |

## 3. Tie-Breaking & Edge Cases
- **Keyword stuffing without evidence:** Do not grant grade `3` when skills only appear in a standalone list without supporting project/work context.
- **Career switchers:** Evaluate transferable projects, coursework, and verified tools realistically; usually grade `1` or `2` unless hands-on experience matches required depth.
- **Freshers / internships:** When JD explicitly requires `3+` years of production ownership, cap a `0`-year profile at grade `1` or `2` depending on project depth.
- **Equivalent terminology:** Treat clearly synonymous skills as matches (e.g., `scikit-learn` ↔ `sklearn`, `PostgreSQL` ↔ `Postgres`, `CI/CD` ↔ `continuous integration/deployment`).
- **Missing education details:** Do not penalize heavily unless the JD explicitly mandates a specific qualification or license.

## 4. Target Audited Benchmark Composition (Future Phase 1B / 7)
- Target size: **30–50 anonymized resume–JD pairs** (recommended: 40 pairs).
- Balanced distribution across grades `0`, `1`, `2`, and `3` (e.g., 10 pairs per grade).
- Strictly **held out** from supervised ML classifier training (zero overlap / group-aware deduplication).
- Separate `skill_audit_subset.jsonl` (15–20 pairs) with manually verified expected skill lists for evaluating skill extraction Precision/Recall/F1.

## 5. Privacy & Provenance Rules
- Every real-world resume added in later phases MUST be verified for license/permission and scrubbed of direct PII (names, emails, phones, URLs, mailing addresses, DOB).
- Every record MUST explicitly record `source_type`, `synthetic` (`true`/`false`), `is_template` (`true`/`false`), `provenance_note`, `pii_checked`, and `dedup_hash`.
- Deduplication hash rule: `sha256(normalize(resume_text) + "||" + normalize(jd_text))` where `normalize(text)` lowercases and collapses whitespace.

## 6. Djinni Structured-Profile Annotation Guidelines (Phase 3-BM2)

> **Scope note:** Intended for independently sourced, MIT-licensed **Djinni** English IT/tech candidate profiles (`lang-uk/recruitment-dataset-candidate-profiles-english`) and English job postings (`lang-uk/recruitment-dataset-job-descriptions-english`). All raw/private benchmark JSONL and CSV files MUST live strictly inside gitignored `data/benchmark/private/`.

### 6.1 Profile Format vs Full PDF Resumes
- Djinni candidate profiles are concise, structured online text summaries rather than multi-column PDF resumes. Do **not** penalize candidates for lacking PDF-style section headings (`SUMMARY`, `CONTACT`, `REFERENCES`).
- Evaluate actual technical depth, tools, project context, and domain alignment described in the profile body.
- Document explicitly in `REAL_BENCHMARK_CARD.md` that this benchmark evaluates **IT/tech text matching**, not non-tech industries (e.g., `AGRICULTURE`, `HEALTHCARE`) or multi-column PDF layout/OCR parsing.

### 6.2 Pre-Annotation Scrubbing Checklist
Before grading or saving any record to `data/benchmark/private/real_world_pairs.jsonl`:
- Strip salary/hourly-rate expectations, relocation/remote/city tags, English-level headers, and messaging handles (`Telegram`, `Skype`, `Discord`, `Viber`, `WhatsApp`).
- Remove recruiter names, company-specific emails, phone numbers, and profile URLs; confirm `detect_pii_counts()` returns zero structured PII (`--strict-real-world`).
- Assign independent IDs (`DW-RES-###`, `DW-JD-###`, `RW-###`) and never reuse an ID with modified text.

### 6.3 Grade-Boundary Examples for Tech Profiles
- **Grade `3` vs `2`:** A Senior Python/FastAPI backend engineer lacking only a minor preferred tool (`Redis`) is grade `3`; one missing a *core* required stack pillar (e.g., no `Kubernetes`/`Terraform` for a DevOps JD requiring both) is grade `2`.
- **Grade `2` vs `1`:** A QA automation engineer with SQL + Python scripting applying to a Data Analyst role with no BI dashboarding (`Power BI`/`Tableau`) is grade `2` if ETL/analytics work is demonstrated, otherwise grade `1`.
- **Grade `1` vs `0`:** A React frontend engineer applying to a backend Python/Django role shares general software-engineering context (grade `1`); a digital marketing/sales profile applying to a Cloud/DevOps role is an unrelated mismatch (grade `0`).
- **Missing experience field:** If years of experience are omitted from a profile, judge seniority cautiously from project scope and tooling depth — never invent exact years.

### 6.4 Blind Annotation & Quality Control
- **No model anchoring:** Annotators MUST grade pairs blind to all model outputs (`overall_score`, `skill_score`, `semantic_score`, `lexical_score`, `experience_score`), heuristic `role_family` labels, and `source_row_id` values. Use `scripts/prepare_blind_annotation_batch.py` to produce independently shuffled blind packets (`seed_a=42`, `seed_b=43`) and keep `pair_provenance_map.json` strictly inside `data/benchmark/private/`.
- **Concise Djinni summaries (`41–120` words):** Do not penalize brevity alone when core required technologies and hands-on responsibilities are clearly stated; distinguish *concise strong match* from *missing required evidence*.
- **Skill-audit subset (`skill_audit_schema.json`):** Select `18–20` stratified records (`SA-001`..`SA-020`) and manually list canonical `expected_skills` plus `expected_years` (`null` whenever omitted or ambiguous in text) to evaluate `extract_skills()` Precision/Recall/F1 separately from match scoring.
- **Preferred — Two-independent-annotator QC (`inter_annotator`):** Annotator A and Annotator B grade independently with zero shared notes before locking initial grades. Compute quadratic weighted Cohen's `κ` via `scripts/compute_annotation_qc.py --mode inter_annotator` (target **`κ ≥ 0.75`**), reported alongside exact agreement %, within-±1 agreement %, `4×4` confusion matrix, grade margins, and per-family disagreement counts (flagging `n < 5` families explicitly).
- **Solo fallback (`intra_annotator`):** If only one human annotator is available, perform a blind re-grade of a shuffled `12–15` pair subset after a 24–48 hour cooldown using `--mode intra_annotator`. **Never conflate intra-annotator `κ` with inter-annotator `κ`.**
- **Disagreement & adjudication protocol:**
  - `|A - B| == 0`: retain agreed grade.
  - `|A - B| == 1`: resolve via joint rationale review against rubric criteria (never blind arithmetic averaging).
  - `|A - B| >= 2`: mandatory formal adjudication with a documented written tie-break rationale.
  - If overall `κ < 0.60`, pause to calibrate rubric boundary examples and re-grade.
- **Integrity disclosure & automated gate:** Preserve the Option B disclosure in `REAL_BENCHMARK_CARD.md` (*HF Datasets Server `/rows` API `main` snapshot with pre/header/post SHA checks matching pinned commits; NOT cryptographically linked to pinned Git LFS Parquet SHA-256 digests*). Every finalized real-world JSONL must pass `scripts/validate_benchmark.py --benchmark data/benchmark/private/adjudicated_real_world_pairs.jsonl --strict-real-world` before Phase 3-BM3 evaluation.
