# Privacy, Responsible Use & Known Limitations

**AI Resume Analyzer & Job Matcher** is a local-first, human-in-the-loop decision-support application. This document summarizes implemented privacy safeguards, known technical/dataset limitations, and the pre-push GitHub safety checklist.

## 1. Privacy & Security Controls

- **Local-first, in-memory processing:** Resume parsing (`PyMuPDF`, `python-docx`, TXT), NLP extraction, local MiniLM embeddings (`device="cpu"`), hybrid matching, ATS checks, and PDF/CSV/JSON exports all execute locally in memory with no cloud resume storage.
- **PII detection & idempotent redaction:** `src/resume_matcher/security/pii.py` redacts emails, Indian/US/international phone numbers, profile links (`LinkedIn`/`GitHub`/`Portfolio`), generic URLs, SSNs, structured DOB values, labeled names, and street addresses. Only aggregate counts are surfaced — matched raw PII values are never returned or logged.
- **Upload hygiene:** `src/resume_matcher/security/validation.py` enforces allowed extensions (`.pdf`, `.docx`, `.txt`), file size limits (`MAX_UPLOAD_MB=5`), page limits (`MAX_PAGES=15`), DOCX ZIP-safety checks, and filename sanitization.
- **In-memory embedding cache:** `EmbeddingEncoder` keys its `OrderedDict` LRU cache strictly by `(model_name, mode, sha256(text), chunk_params)` — never raw text — and never writes embeddings to disk.
- **Optional Gemini GenAI safeguards:**
  - **Disabled by default** (`ENABLE_GEMINI=false`).
  - Requires toggle **and** explicit user privacy consent checkbox **and** a non-placeholder `GEMINI_API_KEY`.
  - Uses `sanitize_for_external_llm()` on `redacted_text` only (never `raw_text`), length-capped at `4,000` characters per excerpt.
  - Prompt-injection defense-in-depth: XML-style delimiter isolation, closing-tag neutralization, strict Pydantic v2 JSON validation (`extra="forbid"`), and an output filter rejecting automated hiring/rejection verdicts.
  - API keys are kept `repr=False` and never echoed in logs, exceptions, or `fallback_reason`.
- **Privacy-safe exports:**
  - `JSON`: Excludes `raw_text` and `clean_text` unconditionally (`redacted_text` excluded by default).
  - `CSV` (single & batch): UTF-8-SIG encoded and protected against spreadsheet formula injection (prefixes leading `=`, `+`, `-`, `@`, `\t`, `\r` with `'`).
  - `PDF`: Generated in memory via ReportLab with all dynamic text XML-escaped (`xml.sax.saxutils.escape`).
- **Session cleanup:** The **Clear Session Data** button deletes uploaded buffers, parsed objects, and results from `st.session_state` and rotates widget keys. It clears application session state **only** and does **not** claim secure physical RAM erasure.

## 2. Responsible Use

- Designed strictly as **decision support** for human reviewers and job seekers.
- Must **not** be used to automatically accept, reject, rank-gate, or disqualify candidates.
- Auxiliary ML role-category predictions are informational context only and **do not affect match scores**.
- Heuristic ATS-readiness scores reflect common parsing practices — **not** proprietary vendor ATS algorithms (e.g., Workday, Taleo, Greenhouse).

## 3. Known Limitations

### Dataset & ML Role Classifier Limitations
- **Scraped upstream origin:** `opensporks/resumes` originates from public mock/sample resumes scraped from `livecareer.com` (CC0-1.0). Template formatting differs from real applicant PDFs.
- **Residual processed-data privacy risk:** Automated regex redaction removed `481` PII matches across `215` rows, leaving `0` detectable structured patterns. However, **`32` processed rows** retain standalone `DOB`/`date-of-birth` keyword tokens without matching structured date patterns, and free-text resumes can still contain indirect identifiers or unmasked names. **Do not publish `data/raw/*` or `data/processed/*.csv` to public GitHub.**
- **Minority-class scarcity:** `AGRICULTURE` (`44` train / `10` val / `9` test), `AUTOMOBILE` (`25` / `6` / `5`), and `BPO` (`15` / `4` / `3`) are flagged as low-support (`threshold=11`). On validation, `BPO` scored **`0.0000` F1** across all five evaluated candidates; on locked `test.csv`, `BPO` (`support=3`) moved to `0.5000` F1 on just `1/3` correct (high variance) and `AUTOMOBILE` (`support=5`) remained `0.0000`.
- **Genuine domain overlap:** Read-only `train.csv` diagnostics showed **`ARTS ↔ TEACHER` centroid cosine similarity = `0.789`**, with **`43.1%`** of `ARTS` training resumes containing the word `"teacher"`. Similarly, `CONSULTANT ↔ INFORMATION-TECHNOLOGY` = `0.790`.
- **Active model vs preserved baseline:** The default optional auxiliary classifier is now **`E1_soft_50_50`** (`models/role_classifier_e1.joblib`, `71.48 MB`, pre-registered locked test Macro F1 **`0.6745`**). Baseline **`B0_rf_baseline`** (`models/role_classifier.joblib`, `54.83 MB`, locked test Macro F1 `0.6305`) is preserved unchanged on disk; no silent fallback occurs if `E1` is missing or corrupt. One-time locked `test.csv` evaluation is complete (`models/phase3c_final_test_metrics.json`; `0` tuning or test-based selection).

### Scoring, Embeddings & GenAI Limitations
- **Unvalidated heuristic weights:** Initial match weights (`40/30/15/15`) and ATS weights (`20/20/30/15/15`) are configurable defaults and have **not** yet been validated or ablated against a manually audited 30–50 pair real-world resume–JD benchmark.
- **Uncalibrated cosine similarity:** Raw `all-MiniLM-L6-v2` cosine similarities between unrelated English texts commonly fall in `0.25–0.35`, so the semantic component rarely drops to `0.0` on domain mismatches.
- **No OCR / scraping / cloud storage:** Image-only scanned PDFs are detected and warned about but not OCR-processed in the MVP.
- **Offline GenAI verification only:** Gemini integration has been tested exclusively with mocked offline responses; live Google Gemini API calls have **not** been verified in this project.
- **Genuine local screenshots captured (cloud processing caveat):** The Streamlit UI has been verified both via headless `AppTest` and live locally with genuine screenshots under `reports/app_*.png`. When accessed via a hosted **Streamlit Community Cloud** deployment (`deploy-cloud`), uploaded resumes are transmitted to and processed temporarily on the hosted server rather than the user's own machine; use the built-in synthetic demo samples instead of real sensitive resumes.
- **Synthetic demo data:** All files under `data/samples/` (including fictional PII sample `SYN-RES-08`), `data/public_synthetic/` (`40` rubric-graded pairs with `SYN-RES-08` stored redacted only), and `data/benchmark/resume_jd_benchmark_template.jsonl` are 100% synthetic and must never be reported as real-world evaluation metrics.

## 4. Pre-Push Public GitHub Safety Checklist

Before staging or pushing to any remote repository:

- [ ] Confirm `.env` and `.streamlit/secrets.toml` are absent or ignored.
- [ ] Confirm `data/raw/*` (except `.gitkeep`) is ignored.
- [ ] Confirm `data/processed/*.csv` is ignored (only `.gitkeep` and aggregate `prep_summary.json` allowed).
- [ ] Confirm `models/**/*.joblib` and other model weight binaries are ignored (keep only `.gitkeep` and verified aggregate metrics JSON).
- [ ] Confirm local caches (`hf_cache/`, `.cache/`, `.venv/`, `conda_envs/`, `.coverage`, `__pycache__/`) are ignored.
- [ ] Scan staged diffs for accidental API keys, tokens, emails, phone numbers, or local user paths/exports.
- [ ] Review `models/role_classifier_metrics.json`, `models/experiments/phase3c_option2_cv_results.json`, and `models/phase3c_final_test_metrics.json` to confirm aggregate-only content (no raw resume text or PII).
- [ ] Keep `reports/figures/` limited to aggregate diagnostic charts (no screenshots containing real candidate PII).

## 5. Related Documentation

- [README.md](README.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [DATASET_CARD.md](DATASET_CARD.md)
