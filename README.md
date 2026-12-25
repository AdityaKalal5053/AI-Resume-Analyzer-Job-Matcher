# AI Resume Analyzer & Job Matcher

A local-first, explainable, human-in-the-loop AI/ML application that parses resumes (PDF, DOCX, TXT), redacts PII, extracts taxonomy-normalized skills/experience/education, matches candidates to job descriptions using hybrid ML/DL/lexical signals, evaluates transparent ATS-readiness heuristics, optionally generates PII-sanitized explanations via Gemini AI, and exports privacy-safe JSON, CSV, and ReportLab PDF reports.

> **Current Status:** Phases **0–7** are implemented and verified by offline automated tests, Ruff lint checks, and live local Streamlit browser verification with synthetic demo data. Phase 3C one-time locked `test.csv` evaluation is complete (`E1_soft_50_50` Macro F1 **`0.6745`** vs `B0_rf_baseline` `0.6305`), and **`models/role_classifier_e1.joblib` is promoted as the default optional auxiliary role classifier** (with `B0` preserved unchanged on disk). An audited real-world resume–JD relevance benchmark/ablation and live Gemini API verification remain **pending**.

## Implementation Status

| Phase | Scope | Status |
|---|---|---|
| Phase 0–0.7 | Scaffolding, dedicated Conda env (`D:\conda_envs\resume-matcher`), pinned CPU dependencies | **Complete** |
| Phase 1A | Skill taxonomy (`242` canonical skills, `317` aliases, `76` exact-match guards), `8` synthetic resumes, `5` synthetic JDs, benchmark schema & rubric | **Complete** |
| Phase 1B | Dataset preparation (`opensporks/resumes`, `2,481` clean rows, PII redaction, group-aware stratified splits, EDA figures) | **Complete** |
| Phase 2 | File validation, idempotent PII detection/redaction, PDF/DOCX/TXT loaders, section segmentation | **Complete** |
| Phase 3A | Taxonomy-aware punctuation-safe skill extraction (`spacy.blank("en")`), interval-merged experience & ambiguity-guarded education extraction | **Complete** |
| Phase 3B | Leakage-safe 24-class ML role classifier pipeline (`StratifiedGroupKFold`, 6 baselines) & CLI | **Complete** |
| Phase 3C | Baseline training (`B0`), `train.csv` error analysis, Option 2 CV experiments, validation comparison, one-time locked `test.csv` evaluation & `E1_soft_50_50` promotion | **Complete** |
| Phase 3D | Local CPU `all-MiniLM-L6-v2` embeddings (`87.34 MB` at `D:\hf_cache`), tokenizer-aware chunking (`<= 250/256` tokens), SHA-256 LRU cache | **Complete** |
| Phase 4 | Hybrid matching (`40/30/15/15`), tiered exact/semantic (`>= 0.72`) skill gap, evidence pairs, heuristic ATS-readiness checklist | **Complete** |
| Phase 5 | Optional Gemini GenAI explanations (disabled by default, consent-gated, PII-sanitized) + deterministic local fallback | **Complete (offline mocked tests only)** |
| Phase 6 | Multi-page Streamlit UI, 5 Plotly charts, JSON / formula-safe CSV / ReportLab PDF exports, headless `AppTest` & live local screenshot verification (`reports/app_*.png`) | **Complete** |
| Phase 7 | Documentation & `.gitignore` safety audit (`ARCHITECTURE.md`, `PRIVACY_AND_LIMITATIONS.md`, `README.md`, `DATASET_CARD.md`, `.gitignore`) | **Complete** |
| Phase 8 | GitHub publication, live Streamlit verification & screenshots, locked `test.csv` evaluation, `E1` promotion, public synthetic package, 16-page PDF report, slim `deploy-cloud` branch (audited 30–50 pair benchmark & weight ablation pending) | **In progress** |

## Features Implemented

- **Single Resume Analysis & Batch Ranking:** Multi-page Streamlit app (`Analyze Resume`, `Batch Ranking`, `Methodology & Privacy`) with PDF/DOCX/TXT upload (max `5 MB`), per-file error isolation in batch mode, and synthetic demo quick-load.
- **Privacy & Security:** In-memory processing, upload validation, DOCX ZIP-safety checks, idempotent PII redaction, and **Clear Session Data** button (clears `st.session_state`; does not claim physical RAM erasure).
- **NLP Extraction:** Punctuation-aware matching (`C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, `scikit-learn`, etc.), case-sensitive guards, section provenance, experience date-range interval merging, ambiguity-guarded degree extraction (`MS`, `BE`).
- **Semantic Embeddings:** Lazy CPU-only `sentence-transformers/all-MiniLM-L6-v2` (`384`-d L2-normalized), tokenizer-aware word-aligned chunking (`max_tokens=256`, `overlap_tokens=48`, `safety_margin=6`), fallback word chunking (`120 / 24`), SHA-256-only in-memory LRU cache.
- **Hybrid Matching & ATS Heuristics:** Configurable initial weights (`semantic: 0.40`, `skill: 0.30`, `lexical: 0.15`, `experience: 0.15`), exact skill priority over semantic fallback (`>= 0.72`), neutral missing-experience policy (never fabricates years), top-5 evidence pairs, and transparent 5-category ATS-readiness checklist (`parseability: 20%`, `sections: 20%`, `keywords: 30%`, `impact: 15%`, `readability: 15%`).
- **Optional Auxiliary ML Role Classifier:** Lazily loads `models/role_classifier_e1.joblib` (`E1_soft_50_50`, off by default) to predict top-3 role categories strictly as context (does not affect match scores; no silent fallback if missing/corrupt).
- **Optional Gemini AI + Local Fallback:** Off by default; requires toggle, explicit user privacy consent, and `GEMINI_API_KEY`; falls back deterministically on any missing key, rate limit, timeout, schema error, or unsafe hiring-verdict output.
- **Visualizations & Exports:** 5 Plotly charts (gauge, component breakdown, stacked skill gap, ATS categories, batch ranking) plus in-memory JSON, formula-injection-safe UTF-8-SIG CSV (single & batch), and ReportLab vector PDF exports (no `kaleido`).

## Environment Setup (Dedicated Conda Environment)

Target environment: **Python 3.11.18** at `D:\conda_envs\resume-matcher` (do not install into base or unrelated environments).

1. **Install PyTorch CPU first** (explicit CPU index):
   ```powershell
   D:\conda_envs\resume-matcher\python.exe -m pip install --cache-dir D:\pip_cache torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
   ```
2. **Install pinned core dependencies:**
   ```powershell
   D:\conda_envs\resume-matcher\python.exe -m pip install --cache-dir D:\pip_cache -r requirements.txt
   ```
3. **Install dev/test tooling (optional):**
   ```powershell
   D:\conda_envs\resume-matcher\python.exe -m pip install --cache-dir D:\pip_cache -r requirements-dev.txt
   ```
4. **Optional Gemini API:** `google-genai==1.75.0` is kept commented out in `requirements.txt` as optional (note: it is already present in this local environment). Copy `.env.example` to `.env` **only** if enabling Gemini locally; never commit `.env`.

## Running the Streamlit App

Set `HF_HOME` to use the local MiniLM cache (`D:\hf_cache`) without re-downloading:

```powershell
$env:HF_HOME = "D:\hf_cache"
$env:HF_HUB_OFFLINE = "1"
D:\conda_envs\resume-matcher\python.exe -m streamlit run app.py
```

*(Standalone scripts under `scripts/` require `$env:PYTHONPATH = "src"` because the package is not editable-installed.)*

## Verified Phase 3C ML Role Classifier Results

Dataset: `opensporks/resumes` (`24` categories; `train: 1,738`, `val: 371`, `test: 372`; `0` cross-split leakage across `ID`, `text_hash`, and `near_dup_group_id`).

> **Active model status:** **`E1_soft_50_50`** (`models/role_classifier_e1.joblib`, `71.48 MB`) is the **promoted default optional auxiliary role classifier**. Baseline **`B0_rf_baseline`** (`models/role_classifier.joblib`, `54.83 MB`) is preserved unchanged for reproducibility/rollback. Both `.joblib` binaries are gitignored.

### CV & Validation Comparison (Model Selection Split)

| Candidate | 5-Fold CV Macro F1 (`train.csv`) | Val Macro F1 (`val.csv`) | Val Weighted F1 | Val Accuracy | Val Top-3 Acc | Size | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `B0_rf_baseline` (`RandomForest`) | `0.6487 ± 0.0212` | `0.6602` | `0.6914` | `0.7116` | `0.9111` | `54.83 MB` | Reference baseline (preserved) |
| `T2_rf_sw_maxdf80` | `0.6549 ± 0.0187` | `0.6654` | `0.6971` | `0.7197` | `0.9164` | `56.80 MB` | Experiment only |
| `S5_svc_C400` (`Calib. LinearSVC`) | `0.6367 ± 0.0215` | `0.6671` | `0.6948` | `0.6981` | `0.8922` | `14.68 MB` | Experiment only |
| `E2_soft_60_40` (`RF+SVC`) | `0.6573 ± 0.0291` | `0.6842` | `0.7141` | `0.7251` | `0.9137` | `71.47 MB` | Experiment only |
| **`E1_soft_50_50`** (`RF+SVC`) | **`0.6597 ± 0.0326`** | **`0.6919`** | **`0.7219`** | **`0.7305`** | `0.9084` | `71.48 MB` | **Promoted active default** |

### One-Time Locked Final Test Results (`test.csv`, 372 rows)

`E1_soft_50_50` was pre-registered as primary before locked evaluation (`0` tuning, `0` CV, `0` test-based selection; aggregate metrics in `models/phase3c_final_test_metrics.json`).

| Model | Test Macro F1 | Test Weighted F1 | Test Accuracy | Test Top-3 Acc |
|---|---:|---:|---:|---:|
| **`E1_soft_50_50`** (Primary) | **`0.6745`** | **`0.7070`** | **`0.7231`** | **`0.9113`** |
| `B0_rf_baseline` (Reference) | `0.6305` | `0.6794` | `0.7070` | `0.8952` |
| **Delta (`E1 - B0`)** | **`+0.0440`** | **`+0.0276`** | **`+0.0161`** | **`+0.0161`** |

- **Rejected ablation:** Hardcoded template-stoplist removal (`T5`/`T6`) hurt both `RandomForest` (`0.6171 ± 0.0413`) and `LinearSVC` (`0.6219 ± 0.0244`) on CV and was rejected.
- **Known low-support classes (test):** `AGRICULTURE` (`support=9`, F1 `0.5714`), `AUTOMOBILE` (`support=5`, F1 `0.0000`), and `BPO` (`support=3`, F1 `0.5000` on `1/3` correct — high variance). `ARTS ↔ TEACHER` shows major domain overlap (`43.1%` of `ARTS` training resumes contain `"teacher"`).

## Verified Testing, Coverage & Lint Results

Run offline (no downloads, no Gemini calls):

```powershell
$env:HF_HUB_OFFLINE = "1"
D:\conda_envs\resume-matcher\python.exe -m pytest -v --tb=short
D:\conda_envs\resume-matcher\python.exe -m ruff check src tests app.py
```

- **Default offline suite:** **`116 passed, 1 skipped, 19 warnings`** (the skipped test is the gated live MiniLM smoke test).
- **Live offline MiniLM verification (`HF_HOME=D:\hf_cache`, `HF_HUB_OFFLINE=1`, `RUN_SLOW_EMBEDDING_TESTS=1`):** `tests/test_embeddings.py` **`11 passed, 5 warnings`**; all `8` synthetic resumes, dense skills/URL stress text, and giant unbroken URL chunked cleanly to `<= 250` tokens (`<= 256` limit).
- **Module coverage snapshots:** `embeddings/` `89%`, `matching/` + `ats/` `95%`, `genai/` `91%`, `reporting/` + `ui/` `92%`.
- **Ruff:** `src/`, `tests/`, and `app.py` pass cleanly. *(One pre-existing unused import `pathlib.Path` remains in `scripts/run_phase3c_experiments.py:14`.)*
- **Not yet verified:** Live Google Gemini API calls (mocked offline tests only) and an audited 30–50 pair real-world resume–JD relevance benchmark/weight ablation.

## Troubleshooting

- **`ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`:** The installed `pyarrow` wheel targets NumPy 2.x while this project pins `numpy==1.26.4`. UI pages avoid `st.dataframe()` and render escaped Markdown tables instead.
- **`ModuleNotFoundError: No module named 'resume_matcher'` in scripts:** Set `$env:PYTHONPATH = "src"` before running scripts under `scripts/`. (`app.py` adds `src/` automatically.)
- **MiniLM cache not detected:** Set `$env:HF_HOME = "D:\hf_cache"` before launching Streamlit; the app runs cleanly in lexical/skill-only mode if the cache is missing.
- **Windows `huggingface_hub` symlink warning:** Harmless warning when Developer Mode is off; HF falls back to copying files locally.
- **Gemini stays on local fallback:** Confirm the sidebar toggle, privacy consent checkbox, and a non-placeholder `GEMINI_API_KEY` are all set.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture, data flow diagram, and module map.
- [DATASET_CARD.md](DATASET_CARD.md) — Dataset provenance, splits, PII redaction stats, and limitations.
- [PRIVACY_AND_LIMITATIONS.md](PRIVACY_AND_LIMITATIONS.md) — Privacy controls, responsible-use rules, limitations, and GitHub safety checklist.
- [data/public_synthetic/README.md](data/public_synthetic/README.md) — Safe PII-free tabular synthetic package (`8` resumes with `SYN-RES-08` redacted only, `5` JDs, `40` rubric-graded pairs).
- [reports/AI_Resume_Analyzer_Final_Report.pdf](reports/AI_Resume_Analyzer_Final_Report.pdf) — 16-page project report with verified metrics and genuine `reports/app_*.png` screenshots.
- `deploy-cloud` branch — Slim 15-package Streamlit Community Cloud deployment (lexical/skill-only mode; `main` preserves the full local stack with CPU PyTorch, MiniLM, `E1`, and optional Gemini support).
- [data/benchmark/ANNOTATION_RUBRIC.md](data/benchmark/ANNOTATION_RUBRIC.md) — Relevance grading rubric (`0–3`) for future audited evaluation.
