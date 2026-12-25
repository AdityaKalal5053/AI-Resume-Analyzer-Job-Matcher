# System Architecture — AI Resume Analyzer & Job Matcher

This document describes the implemented Phases 0–8 architecture of **AI Resume Analyzer & Job Matcher**. All modules are designed for **in-memory, explainable, human-in-the-loop** decision support (local-first when self-hosted on `main`; slim hosted lexical/skill-only mode on `deploy-cloud`).

## 1. High-Level Data Flow

```mermaid
flowchart TD
    A["Uploaded Resume (PDF / DOCX / TXT)"] --> B["Phase 2: Security & Parsing"]
    J["Job Description Text"] --> C["Phase 3A: parse_job_description()"]
    B -->|"ParsedResume (raw / clean / redacted / sections)"| D["Phase 3A: build_enriched_profile()"]
    D -->|"skills, experience, education"| E["Phase 4: Hybrid Matching & ATS Engine"]
    C -->|"JobSpec (required / preferred / min exp)"| E
    F["Phase 3D: Local MiniLM Encoder (optional, CPU)"] --> E
    G["Phase 3B/3C: RoleClassifier E1 (optional, auxiliary)"] --> E
    E -->|"MatchResult + ATSReport + SkillGapDetail"| H["Phase 5: Explanation Layer"]
    H -->|"Default: Deterministic Local Fallback"| I["Phase 6: Streamlit UI & Plotly Charts"]
    H -->|"Opt-in + Consent + Key: Gemini (redacted)"| I
    I --> K["In-Memory Exports (JSON / CSV / ReportLab PDF)"]
```

## 2. Package & Module Map

| Path | Responsibility |
|---|---|
| `app.py` | Multi-page Streamlit shell, sidebar navigation, optional engine toggles, Gemini opt-in & consent gate, **Clear Session Data** button, safe `src/` `sys.path` setup |
| `src/resume_matcher/config.py` | Directory constants, `DEFAULT_MATCH_WEIGHTS` (`semantic: 0.40`, `skill: 0.30`, `lexical: 0.15`, `experience: 0.15`), `DEFAULT_ATS_WEIGHTS`, `RuntimeSettings`, `.env` loader |
| `src/resume_matcher/schemas.py` | Shared Pydantic v2 contracts (`ParsedResume`, `JobSpec`, `SkillMatch`, `SkillGapResult`, `ATSCheckItem`, `ATSReport`, `MatchResult`) |
| `src/resume_matcher/security/` | `validation.py` (extension, size, ZIP-safety, filename hygiene) and `pii.py` (idempotent PII detection/redaction, `sanitize_for_external_llm`) |
| `src/resume_matcher/parsers/` | `loaders.py` (`PyMuPDF`, `python-docx`, TXT), `cleaning.py` (normalization), `sections.py` (deterministic heading segmentation), `pipeline.py` (`parse_resume_bytes` / `parse_resume_file`) |
| `src/resume_matcher/nlp/` | `taxonomy.py` (242 canonical skills, 317 aliases), `skills.py` (punctuation-aware, case-sensitive longest-phrase extraction + `spacy.blank("en")` + optional conservative RapidFuzz), `experience.py` (date-range interval merging), `education.py` (ambiguity-guarded degree extraction), `profile.py` (`enrich_parsed_resume`, `build_enriched_profile`, `parse_job_description`) |
| `src/resume_matcher/ml/` | `classifier.py` (`RoleClassifier` joblib wrapper + auxiliary disclaimer; active default `models/role_classifier_e1.joblib`, baseline `B0` preserved) and `train.py` (leakage-safe `StratifiedGroupKFold` CV, sklearn `Pipeline` baselines, Macro/Weighted F1, Top-3 accuracy, low-support flags) |
| `src/resume_matcher/embeddings/` | `chunking.py` (tokenizer-aware word-aligned chunking + `120/24` word fallback) and `encoder.py` (lazy CPU-only `all-MiniLM-L6-v2` wrapper, batched encoding, L2 normalization, word-count-weighted pooling, SHA-256-only in-memory LRU cache) |
| `src/resume_matcher/matching/` | `skill_gap.py` (tiered exact + semantic `>= 0.72` matching with category & section provenance), `scoring.py` (weight validation/renormalization, pair-local TF-IDF lexical similarity, experience relevance, evidence pairs, notes), `engine.py` (`match_resume_to_job`, `rank_resumes`) |
| `src/resume_matcher/ats/` | `checker.py` (transparent 5-category heuristic ATS-readiness checklist, JD-aligned and standalone modes, `ATS_DISCLAIMER`) |
| `src/resume_matcher/genai/` | `fallback.py` (`MatchExplanation`, `build_factual_summary`, `build_local_explanation`), `prompts.py` (XML-style delimiter isolation & PII sanitization), `advisor.py` (optional lazy `google-genai` client, timeout, bounded retry, schema validation, unsafe-verdict filter) |
| `src/resume_matcher/reporting/` | `exports.py` (privacy-safe in-memory JSON, formula-safe UTF-8-SIG CSV & batch CSV, native vector ReportLab PDF without `kaleido`) |
| `src/resume_matcher/ui/` | `charts.py` (5 pure Plotly `go.Figure` builders), `services.py` (local-only loaders, consent-gated single & error-isolated batch orchestration, synthetic demo catalog), `pages/{analyze,batch,about}.py` (modular pages using Markdown tables to avoid `pyarrow`/NumPy 2.x incompatibility) |

## 3. Scripts & Data Directories

- `scripts/validate_taxonomy.py` & `scripts/validate_samples.py` — Phase 1A validation scripts.
- `scripts/prepare_dataset.py` — Reproducible Phase 1B cleaning, PII redaction, and group-aware stratified splitting (`opensporks/resumes`).
- `scripts/train_role_classifier.py` — Phase 3C CLI for baseline training and optional `--eval-test`.
- `scripts/run_phase3c_experiments.py` — Isolated `train.csv`-only 5-fold `StratifiedGroupKFold` ablation script (writes `models/experiments/phase3c_option2_cv_results.json`).
- `scripts/build_public_synthetic_dataset.py` — Deterministic builder for the PII-free 40-pair tabular package in `data/public_synthetic/` (reads `data/samples/` only).
- `scripts/build_final_report_pdf.py` — Reproducible ReportLab generator for `reports/AI_Resume_Analyzer_Final_Report.pdf`.
- `data/taxonomy/` — Manually curated local skill taxonomy JSON & metadata.
- `data/samples/` — 8 synthetic resumes & 5 synthetic JDs (explicitly labeled synthetic demo data).
- `data/public_synthetic/` — PII-free tabular internship package (`8` resumes with `SYN-RES-08` redacted only, `5` JDs, `40` rubric-graded pairs in CSV/JSONL).
- `data/benchmark/` — Relevance annotation rubric (`0–3`), JSON schema, and 4 synthetic template rows.
- `data/raw/` & `data/processed/*.csv` — Local-only datasets (excluded from Git via `.gitignore`; `prep_summary.json` holds aggregate metadata only).
- `deploy-cloud` branch — Slim 15-package Streamlit Community Cloud deployment branch (`torch`, `transformers`, `sentence-transformers`, `huggingface-hub`, `tokenizers`, `matplotlib`, and `google-genai` excluded; `main` retains the full local stack).

## 4. Key Architectural Invariants

1. **In-memory privacy:** Uploaded files, `raw_text`, `clean_text`, embeddings, and exports stay in memory; neither raw resume text nor embeddings are cached to disk or written to logs.
2. **No silent model downloads:** The UI uses `EmbeddingEncoder(local_files_only=True)` and gracefully falls back to lexical/skill-only mode if the local Hugging Face cache is absent.
3. **Immutable factual metrics:** Optional Gemini narratives are validated separately (`MatchExplanation`) and never overwrite `MatchResult` scores or `factual_summary`.
4. **Human-in-the-loop framing:** Neither match scores, ATS heuristics, auxiliary ML role categories, nor GenAI narratives issue automated hiring or rejection decisions.
5. **No `pyarrow` dependency in UI tables:** Streamlit pages render escaped Markdown tables because the installed `pyarrow` wheel requires NumPy 2.0+ while the project pins `numpy==1.26.4`.

## 5. Related Documentation

- [README.md](README.md) — Setup, usage, verified results, troubleshooting, and project status.
- [DATASET_CARD.md](DATASET_CARD.md) — Dataset provenance, splits, PII redaction counts, and limitations.
- [PRIVACY_AND_LIMITATIONS.md](PRIVACY_AND_LIMITATIONS.md) — Privacy controls, known limitations, and GitHub safety checklist.
