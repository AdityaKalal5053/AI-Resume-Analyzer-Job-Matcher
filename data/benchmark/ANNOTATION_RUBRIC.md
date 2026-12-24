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
