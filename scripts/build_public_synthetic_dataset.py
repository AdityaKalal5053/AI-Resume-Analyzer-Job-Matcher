"""Deterministically build the safe public synthetic dataset package.

Reads strictly from `data/samples/` (8 synthetic resumes + 5 synthetic JDs) and
writes structured, PII-free, clearly labeled synthetic demonstration files to
`data/public_synthetic/`.

NEVER accesses `data/raw/` or `data/processed/`.
NEVER modifies `data/samples/`, `data/benchmark/`, `data/taxonomy/`, or models.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from resume_matcher.reporting.exports import sanitize_csv_cell
from resume_matcher.security.pii import detect_pii_counts, redact_pii

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"
OUT_DIR = PROJECT_ROOT / "data" / "public_synthetic"

PROVENANCE_NOTE = (
    "Deterministically derived from Phase 1A synthetic demo samples in data/samples/. "
    "Not real-world hiring data and not the E1_soft_50_50 training corpus."
)

# Curated required/preferred skill lists grounded strictly in data/samples/jobs/*.txt.
JD_SKILL_SPECS: dict[str, dict[str, list[str]]] = {
    "SYN-JD-01": {
        "required": [
            "python",
            "scikit-learn",
            "pandas",
            "numpy",
            "sql",
            "postgresql",
            "sentence transformers",
            "hugging face transformers",
            "spacy",
            "mlflow",
            "docker",
            "git",
            "feature engineering",
        ],
        "preferred": ["pytorch", "streamlit", "plotly", "a/b testing", "hypothesis testing"],
    },
    "SYN-JD-02": {
        "required": [
            "python",
            "fastapi",
            "django",
            "flask",
            "rest api",
            "sql",
            "postgresql",
            "pydantic",
            "pytest",
            "docker",
            "git",
            "github actions",
        ],
        "preferred": ["redis", "sqlalchemy", "linux", "json"],
    },
    "SYN-JD-03": {
        "required": [
            "react",
            "typescript",
            "javascript",
            "html5",
            "css3",
            "tailwind css",
            "redux",
            "rest api",
            "graphql",
            "node.js",
            "express.js",
            "jest",
            "cypress",
            "playwright",
            "web accessibility",
            "responsive design",
        ],
        "preferred": ["next.js", "vite", "figma"],
    },
    "SYN-JD-04": {
        "required": [
            "sql",
            "postgresql",
            "mysql",
            "power bi",
            "dax",
            "tableau",
            "microsoft excel",
            "etl",
            "data cleaning",
            "stakeholder management",
            "kpi reporting",
        ],
        "preferred": ["python", "pandas", "statistical analysis", "google sheets"],
    },
    "SYN-JD-05": {
        "required": [
            "aws",
            "terraform",
            "docker",
            "kubernetes",
            "helm",
            "ci/cd",
            "github actions",
            "gitlab ci",
            "jenkins",
            "linux",
            "bash",
            "python",
            "prometheus",
            "grafana",
        ],
        "preferred": ["ansible", "nginx", "iam", "vpc", "opentelemetry", "incident management"],
    },
}

# Rubric-aligned synthetic annotations (grades 0-3) per (resume_id, jd_id).
PAIR_ANNOTATIONS: dict[tuple[str, str], tuple[int, str]] = {
    # SYN-RES-01: Data Scientist (3.5 yrs)
    ("SYN-RES-01", "SYN-JD-01"): (3, "Direct alignment across ML/NLP domain, 3.5 yrs experience, Python, scikit-learn, spaCy, Sentence Transformers, MLflow, Docker, and SQL."),
    ("SYN-RES-01", "SYN-JD-02"): (1, "Shares Python, SQL, PostgreSQL, Docker, and Git, but lacks FastAPI/Django/Flask, REST API production work, and pytest."),
    ("SYN-RES-01", "SYN-JD-03"): (0, "No React, TypeScript, JavaScript, HTML5/CSS3, or frontend engineering overlap."),
    ("SYN-RES-01", "SYN-JD-04"): (2, "Strong SQL, PostgreSQL, Python, pandas, statistical evaluation, and KPI dashboarding, but lacks Power BI, Tableau, and Excel BI depth."),
    ("SYN-RES-01", "SYN-JD-05"): (1, "Shares Python and Docker only; missing AWS, Terraform, Kubernetes, Helm, CI/CD, and observability tools."),
    # SYN-RES-02: Junior Python Backend (1.0 yr)
    ("SYN-RES-02", "SYN-JD-01"): (1, "Solid Python, SQL, PostgreSQL, Docker, and Git, but lacks ML/NLP stack and 3+ yrs required experience."),
    ("SYN-RES-02", "SYN-JD-02"): (3, "Strong junior match covering FastAPI, Django, Flask, Pydantic, PostgreSQL, Redis, pytest, Docker, and GitHub Actions."),
    ("SYN-RES-02", "SYN-JD-03"): (0, "Pure backend profile with no React, TypeScript, JavaScript, CSS, or frontend testing experience."),
    ("SYN-RES-02", "SYN-JD-04"): (1, "Shares SQL, PostgreSQL, and Python basics only; lacks BI tools, Excel, ETL reporting, and 2+ yrs."),
    ("SYN-RES-02", "SYN-JD-05"): (1, "Shares Docker, GitHub Actions, Linux, and Python, but lacks AWS, Terraform, Kubernetes, Helm, monitoring, and 4+ yrs."),
    # SYN-RES-03: Mid Frontend/React (4.0 yrs)
    ("SYN-RES-03", "SYN-JD-01"): (0, "Frontend/JS specialization with no Python, SQL, ML, or NLP pipeline skills."),
    ("SYN-RES-03", "SYN-JD-02"): (1, "Has REST/GraphQL API integration, Node.js/Express, and Git, but lacks Python, backend frameworks, SQL, Docker, and pytest."),
    ("SYN-RES-03", "SYN-JD-03"): (3, "Direct match on React, TypeScript, JavaScript, Tailwind, Redux, GraphQL, Node/Express, Jest/Cypress/Playwright, WCAG, and 4 yrs."),
    ("SYN-RES-03", "SYN-JD-04"): (0, "No SQL, BI dashboards, Excel, ETL, or statistical reporting skills."),
    ("SYN-RES-03", "SYN-JD-05"): (0, "No cloud infrastructure, Terraform, Kubernetes, CI/CD, Linux, Bash, Python, or monitoring experience."),
    # SYN-RES-04: Data Analyst BI (2.0 yrs)
    ("SYN-RES-04", "SYN-JD-01"): (1, "Shares Python, pandas, SQL, PostgreSQL, and statistics, but lacks ML/NLP libraries, Docker, Git, MLflow, and 3+ yrs."),
    ("SYN-RES-04", "SYN-JD-02"): (1, "Shares SQL, PostgreSQL, and Python scripting only; lacks FastAPI/Django/Flask, REST APIs, pytest, Docker, and Git."),
    ("SYN-RES-04", "SYN-JD-03"): (0, "BI analytics profile with no React, TypeScript, JavaScript, or frontend web development skills."),
    ("SYN-RES-04", "SYN-JD-04"): (3, "Direct match on SQL, PostgreSQL, MySQL, Power BI/DAX, Tableau, Excel, ETL, KPI reporting, stakeholder mgmt, and 2 yrs."),
    ("SYN-RES-04", "SYN-JD-05"): (0, "No cloud, containerization, IaC, CI/CD, Linux, or observability skills."),
    # SYN-RES-05: Senior Cloud & DevOps (5.0 yrs)
    ("SYN-RES-05", "SYN-JD-01"): (1, "Shares Docker and Python automation only; lacks ML/NLP frameworks, pandas, SQL, and MLflow."),
    ("SYN-RES-05", "SYN-JD-02"): (1, "Shares Docker, GitHub Actions, Linux, and Python, but lacks Python web frameworks, REST API development, and pytest."),
    ("SYN-RES-05", "SYN-JD-03"): (0, "Infrastructure focus with no React, TypeScript, JavaScript, CSS, or frontend testing experience."),
    ("SYN-RES-05", "SYN-JD-04"): (0, "No SQL analytics, BI dashboards, Excel, or stakeholder KPI reporting background."),
    ("SYN-RES-05", "SYN-JD-05"): (3, "Direct match on AWS, Terraform, Kubernetes, Docker, Helm, CI/CD, Linux, Bash, Python, Prometheus, Grafana, and 5 yrs."),
    # SYN-RES-06: CS Graduate Fresher (0.0 yrs)
    ("SYN-RES-06", "SYN-JD-01"): (1, "Academic Python, SQL, scikit-learn, pandas, NumPy, and Git, but 0 yrs full-time vs 3+ and no NLP/MLflow/Docker."),
    ("SYN-RES-06", "SYN-JD-02"): (2, "Foundational Python, Flask, SQL, Git, and unit tests align with a junior band; lacks production ownership, FastAPI, Docker, and CI."),
    ("SYN-RES-06", "SYN-JD-03"): (1, "Has HTML5/CSS3 and CS basics, but lacks React, TypeScript, JS frameworks, Node/Express, testing, and 3+ yrs."),
    ("SYN-RES-06", "SYN-JD-04"): (1, "Academic SQL, Python, and pandas only; lacks Power BI, Tableau, Excel BI, ETL workflows, and 2+ yrs."),
    ("SYN-RES-06", "SYN-JD-05"): (1, "Broadly related CS degree (Python, OS, networks), but lacks cloud/DevOps stack and 4+ yrs required experience."),
    # SYN-RES-07: Career Switcher QA -> Data (3.0 yrs)
    ("SYN-RES-07", "SYN-JD-01"): (1, "Shares SQL, Python, and pandas basics, but lacks ML/NLP frameworks, Docker, Git, MLflow, and modeling depth."),
    ("SYN-RES-07", "SYN-JD-02"): (1, "Has API testing (Postman), SQL, and Python, but lacks backend frameworks, REST API implementation, Docker, pytest, and CI."),
    ("SYN-RES-07", "SYN-JD-03"): (0, "Selenium UI testing only; lacks React, TypeScript, JavaScript, HTML5/CSS3, and frontend architecture skills."),
    ("SYN-RES-07", "SYN-JD-04"): (2, "Transferable SQL, MySQL, ETL validation, Excel, Power BI, Python, and pandas skills with partial BI/Tableau/DAX depth gap."),
    ("SYN-RES-07", "SYN-JD-05"): (0, "QA and analytics transition profile with no cloud, Terraform, Kubernetes, CI/CD, Linux, or monitoring skills."),
    # SYN-RES-08: Digital Marketing Specialist (4.5 yrs, REDACTED)
    ("SYN-RES-08", "SYN-JD-01"): (0, "Unrelated marketing domain with zero required ML, Python, SQL, or NLP engineering skills."),
    ("SYN-RES-08", "SYN-JD-02"): (0, "Unrelated marketing domain with zero required backend, Python, API, or database engineering skills."),
    ("SYN-RES-08", "SYN-JD-03"): (0, "Unrelated marketing domain with zero required React, TypeScript, or frontend engineering skills."),
    ("SYN-RES-08", "SYN-JD-04"): (1, "Shares Google Analytics and executive/stakeholder reporting context, but lacks SQL, BI tools, Excel ETL, and Python."),
    ("SYN-RES-08", "SYN-JD-05"): (0, "Unrelated marketing domain with zero required cloud, container, or DevOps infrastructure skills."),
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _redact_synthetic_text(text: str) -> str:
    """Apply full PII redaction and strip all fictional placeholder header lines."""
    redacted = redact_pii(text).redacted_text
    # Replace header lines completely so no fictional values or labeled_name triggers remain.
    redacted = re.sub(
        r"(?im)^\[CONTAINS STRICTLY FICTIONAL PII[^\]]*\]\s*$",
        "[FICTIONAL PII PLACEHOLDER HEADER REDACTED FOR PUBLIC DATASET]",
        redacted,
    )
    redacted = re.sub(r"(?im)^Name:\s*.*$", "[NAME_REDACTED]", redacted)
    redacted = re.sub(r"(?im)^Email:\s*.*$", "[EMAIL_REDACTED]", redacted)
    redacted = re.sub(r"(?im)^Phone:\s*.*$", "[PHONE_REDACTED]", redacted)
    redacted = re.sub(r"(?im)^Address:\s*.*$", "[ADDRESS_REDACTED]", redacted)
    redacted = re.sub(r"(?im)^LinkedIn:\s*.*$", "[PROFILE_LINK_REDACTED]", redacted)
    redacted = re.sub(r"(?im)^Portfolio:\s*.*$", "[PROFILE_LINK_REDACTED]", redacted)
    redacted = re.sub(r"(?im)^DOB:\s*.*$", "[DOB_REDACTED]", redacted)
    return redacted


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: sanitize_csv_cell(row[k]) for k in fieldnames})


def build_package(
    samples_dir: Path = SAMPLES_DIR,
    manifest_path: Path = MANIFEST_PATH,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Generate the complete public synthetic dataset package deterministically."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    resume_rows: list[dict[str, Any]] = []
    for entry in manifest["resumes"]:
        raw_text = (samples_dir / entry["path"]).read_text(encoding="utf-8").strip()
        is_pii_sample = bool(entry.get("contains_fictional_pii", False))
        stored_text = _redact_synthetic_text(raw_text) if is_pii_sample else raw_text

        counts = detect_pii_counts(stored_text)
        if counts:
            raise ValueError(
                f"{entry['id']} still contains detectable PII patterns after redaction: {counts}"
            )

        demo_scenario = (
            "Domain mismatch for engineering JDs (source fictional PII header redacted for public dataset)."
            if is_pii_sample
            else entry["demo_scenario"]
        )
        rec = {
            "resume_id": entry["id"],
            "role_family": entry["role_family"],
            "experience_years_approx": entry["experience_years_approx"],
            "contains_fictional_pii_in_source": is_pii_sample,
            "stored_redacted": is_pii_sample,
            "synthetic": True,
            "source_type": "synthetic_authored",
            "pii_checked": True,
            "demo_scenario": demo_scenario,
            "resume_text": stored_text,
        }
        resume_rows.append(rec)

    job_rows: list[dict[str, Any]] = []
    job_lookup: dict[str, dict[str, Any]] = {}
    for entry in manifest["jobs"]:
        jd_id = entry["id"]
        jd_text = (samples_dir / entry["path"]).read_text(encoding="utf-8").strip()
        counts = detect_pii_counts(jd_text)
        if counts:
            raise ValueError(f"{jd_id} contains unexpected PII patterns: {counts}")
        skills = JD_SKILL_SPECS[jd_id]
        rec = {
            "jd_id": jd_id,
            "title": entry["title"],
            "role_family": entry["role_family"],
            "min_experience_years": entry["min_experience_years"],
            "required_skills_json": json.dumps(skills["required"], ensure_ascii=False),
            "preferred_skills_json": json.dumps(skills["preferred"], ensure_ascii=False),
            "synthetic": True,
            "source_type": "synthetic_authored",
            "pii_checked": True,
            "jd_text": jd_text,
        }
        job_rows.append(rec)
        job_lookup[jd_id] = {**rec, "required_skills": skills["required"], "preferred_skills": skills["preferred"]}

    jsonl_rows: list[dict[str, Any]] = []
    csv_pair_rows: list[dict[str, Any]] = []
    grade_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    counter = 0
    for r_rec in resume_rows:
        for j_rec in job_rows:
            counter += 1
            key = (r_rec["resume_id"], j_rec["jd_id"])
            if key not in PAIR_ANNOTATIONS:
                raise KeyError(f"Missing synthetic annotation for pair {key}")
            grade, rationale = PAIR_ANNOTATIONS[key]
            grade_counts[grade] += 1
            pair_id = f"SYN-{counter:03d}"
            role_family = (
                "cross_domain"
                if r_rec["resume_id"] == "SYN-RES-08"
                else j_rec["role_family"]
            )
            j_info = job_lookup[j_rec["jd_id"]]
            dedup_hash = sha256_text(
                normalize_text(r_rec["resume_text"]) + "||" + normalize_text(j_rec["jd_text"])
            )
            row = {
                "pair_id": pair_id,
                "resume_id": r_rec["resume_id"],
                "jd_id": j_rec["jd_id"],
                "role_family": role_family,
                "resume_text": r_rec["resume_text"],
                "jd_text": j_rec["jd_text"],
                "jd_required_skills": list(j_info["required_skills"]),
                "jd_preferred_skills": list(j_info["preferred_skills"]),
                "relevance_grade": grade,
                "annotator_rationale": rationale,
                "source_type": "synthetic_authored",
                "synthetic": True,
                "is_template": False,
                "provenance_note": PROVENANCE_NOTE,
                "pii_checked": True,
                "dedup_hash": dedup_hash,
            }
            jsonl_rows.append(row)
            csv_pair_rows.append(
                {
                    "pair_id": pair_id,
                    "resume_id": r_rec["resume_id"],
                    "jd_id": j_rec["jd_id"],
                    "role_family": role_family,
                    "relevance_grade": grade,
                    "annotator_rationale": rationale,
                    "jd_required_skills_json": json.dumps(j_info["required_skills"], ensure_ascii=False),
                    "jd_preferred_skills_json": json.dumps(j_info["preferred_skills"], ensure_ascii=False),
                    "source_type": "synthetic_authored",
                    "synthetic": True,
                    "is_template": False,
                    "pii_checked": True,
                    "dedup_hash": dedup_hash,
                    "provenance_note": PROVENANCE_NOTE,
                }
            )

    _write_csv(
        out_dir / "synthetic_resumes.csv",
        [
            "resume_id",
            "role_family",
            "experience_years_approx",
            "contains_fictional_pii_in_source",
            "stored_redacted",
            "synthetic",
            "source_type",
            "pii_checked",
            "demo_scenario",
            "resume_text",
        ],
        resume_rows,
    )
    _write_csv(
        out_dir / "synthetic_jobs.csv",
        [
            "jd_id",
            "title",
            "role_family",
            "min_experience_years",
            "required_skills_json",
            "preferred_skills_json",
            "synthetic",
            "source_type",
            "pii_checked",
            "jd_text",
        ],
        job_rows,
    )
    _write_csv(
        out_dir / "synthetic_resume_jd_pairs.csv",
        [
            "pair_id",
            "resume_id",
            "jd_id",
            "role_family",
            "relevance_grade",
            "annotator_rationale",
            "jd_required_skills_json",
            "jd_preferred_skills_json",
            "source_type",
            "synthetic",
            "is_template",
            "pii_checked",
            "dedup_hash",
            "provenance_note",
        ],
        csv_pair_rows,
    )
    jsonl_path = out_dir / "synthetic_resume_jd_pairs.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in jsonl_rows) + "\n",
        encoding="utf-8",
    )

    return {
        "resumes": len(resume_rows),
        "jobs": len(job_rows),
        "pairs": len(jsonl_rows),
        "grade_counts": grade_counts,
        "redacted_resumes": [r["resume_id"] for r in resume_rows if r["stored_redacted"]],
    }


def main() -> int:
    stats = build_package()
    print("PUBLIC SYNTHETIC DATASET BUILD: COMPLETE")
    print(f"Resumes: {stats['resumes']} (stored redacted: {stats['redacted_resumes']})")
    print(f"Jobs: {stats['jobs']}")
    print(f"Pairs: {stats['pairs']} | grades: {stats['grade_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
