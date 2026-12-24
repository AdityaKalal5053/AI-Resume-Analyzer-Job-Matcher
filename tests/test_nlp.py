"""Unit and synthetic-sample tests for Phase 3A NLP modules."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from resume_matcher.config import SAMPLES_DIR
from resume_matcher.nlp import (
    enrich_parsed_resume,
    estimate_experience,
    extract_education,
    extract_education_levels,
    extract_skills,
    get_blank_nlp,
    get_default_taxonomy,
    merge_month_intervals,
    parse_experience_intervals,
    parse_jd_min_experience,
    parse_job_description,
)
from resume_matcher.parsers import parse_resume_file


def test_taxonomy_loaded_and_blank_spacy_used() -> None:
    tax = get_default_taxonomy()
    assert len(tax) == 242
    assert sum(1 for e in tax.entries if e.exact_match_only) == 76
    assert sum(1 for e in tax.entries if e.case_sensitive_aliases) == 65
    assert tax.get("python") is not None

    nlp = get_blank_nlp()
    assert nlp.lang == "en"
    assert nlp.pipe_names == []


@pytest.mark.parametrize(
    ("canonical", "sample_text"),
    [
        ("c++", "Proficient in C++ and modern templates."),
        ("c#", "Built APIs with C# for Windows services."),
        (".net", "Developed enterprise web apps in .NET Core and /.NET stack."),
        ("a/b testing", "Designed rigorous A/B testing experiments for conversion."),
        ("scikit-learn", "Trained classifiers using scikit-learn pipelines."),
        ("node.js", "Implemented backend microservices in Node.js."),
        ("express.js", "Created REST endpoints using Express.js."),
        ("next.js", "Built SSR frontend apps with Next.js."),
        ("vue.js", "Maintained interactive dashboards in Vue.js."),
        ("ui/ux design", "Collaborated on UI/UX design wireframes."),
        ("ci/cd", "Automated deployments with CI/CD pipelines."),
        ("tcp/ip", "Strong troubleshooting skills in TCP/IP networking."),
        ("tls/ssl", "Configured TLS/SSL certificate rotation."),
        ("object-oriented programming", "Applied object-oriented programming principles."),
        ("test-driven development", "Practiced test-driven development across sprints."),
        ("behavior-driven development", "Adopted behavior-driven development with QA."),
    ],
)
def test_punctuation_sensitive_skills_match(canonical: str, sample_text: str) -> None:
    matches = extract_skills(sample_text)
    found = {m.canonical_name for m in matches}
    assert canonical in found, f"Expected {canonical!r} in {found}"


def test_short_case_sensitive_and_boundary_guards() -> None:
    # Lowercase "r" and English prose must not trigger R or C; "example.net" must not trigger .NET.
    noisy_text = (
        "Our team can be very happy working with example.net, CSS, "
        "and Objective-C style patterns without mentioning programming letters r or c."
    )
    found_noisy = {m.canonical_name for m in extract_skills(noisy_text)}
    assert "r" not in found_noisy
    assert "c" not in found_noisy
    assert ".net" not in found_noisy
    assert "python" not in found_noisy

    # Explicit uppercase R and standalone C++ must resolve cleanly without spurious C.
    clean_text = "Languages: R, C++, and Python3."
    matches = extract_skills(clean_text)
    by_name = {m.canonical_name: m for m in matches}
    assert "r" in by_name
    assert "c++" in by_name
    assert "c" not in by_name
    assert "python" in by_name
    assert by_name["python"].match_type == "exact_alias"
    assert by_name["python"].matched_surface == "Python3"
    assert by_name["python"].confidence == pytest.approx(0.98)


def test_section_aware_deduplication_and_metadata() -> None:
    sections = {
        "skills": "Python, SQL, scikit-learn",
        "experience": "Built Python3 pipelines and deployed scikit-learn models.",
    }
    matches = extract_skills("", sections=sections)
    by_name = {m.canonical_name: m for m in matches}
    assert by_name["python"].sections_found == ("experience", "skills")
    assert by_name["python"].match_type == "exact_canonical"
    assert by_name["python"].confidence == 1.0
    assert by_name["python"].count == 2
    assert by_name["python"].skill_type == "technical"


def test_fuzzy_matching_conservative_and_respects_guards() -> None:
    # Misspelled long unguarded phrase vs short guarded token.
    text = "Experienced with hyperparametr tuning and pyx scripts."
    exact_only = {m.canonical_name for m in extract_skills(text, enable_fuzzy=False)}
    assert "hyperparameter tuning" not in exact_only

    fuzzy_hits = extract_skills(text, enable_fuzzy=True, fuzzy_threshold=92.0)
    by_name = {m.canonical_name: m for m in fuzzy_hits}
    assert "hyperparameter tuning" in by_name
    assert by_name["hyperparameter tuning"].match_type == "fuzzy"
    assert by_name["hyperparameter tuning"].confidence >= 0.92
    # Guarded short alias "py" must NEVER fuzzy match "pyx".
    assert "python" not in by_name


def test_experience_interval_merging_and_reference_date() -> None:
    ref = date(2025, 6, 1)
    exp_section = (
        "Senior Engineer | Jan 2023 - Present\n"
        "Parallel Consultant | 06/2023 to Current\n"
        "Engineer | Jun 2021 – Dec 2022\n"
        "Intern | 2020 - 2021\n"
        "Freelance | Mar 2019 - Till Date\n"
    )
    intervals = parse_experience_intervals(exp_section, reference_date=ref)
    assert len(intervals) == 5
    merged = merge_month_intervals(intervals)
    # Everything overlaps continuously from Mar 2019 to Jun 2025 (76 months).
    assert len(merged) == 1
    est = estimate_experience(sections={"experience": exp_section}, reference_date=ref)
    assert est.source == "date_ranges"
    assert est.months == 76
    assert est.years == pytest.approx(76 / 12.0, abs=0.02)

    # Ensure "Now" works and education dates are never scanned as work experience.
    now_est = estimate_experience(
        sections={
            "experience": "Analyst | 01/2024 - Now",
            "education": "B.S. Computer Science | 2016 - 2020",
        },
        reference_date=date(2024, 12, 1),
    )
    assert now_est.months == 12
    assert now_est.years == pytest.approx(1.0, abs=0.01)

    edu_only = estimate_experience(
        sections={
            "education": "Bachelor of Technology | 2018 - 2022",
            "projects": "Capstone | 2021 - 2022",
        },
        reference_date=ref,
    )
    assert edu_only.years is None
    assert edu_only.source == "none"

    # Explicit claim fallback when no experience date ranges exist.
    explicit = estimate_experience(
        sections={"summary": "Backend engineer with 4.5 years of experience in Python."},
        reference_date=ref,
    )
    assert explicit.source == "explicit_claim"
    assert explicit.years == pytest.approx(4.5)


@pytest.mark.parametrize(
    ("jd_text", "expected"),
    [
        ("Experience Required: 3+ years", 3.0),
        ("Experience Required: 1–3 years", 1.0),
        ("We require minimum 2 years of SQL experience.", 2.0),
        ("At least 4 years building APIs.", 4.0),
        ("Entry level internship, no minimum stated.", None),
    ],
)
def test_parse_jd_min_experience(jd_text: str, expected: float | None) -> None:
    assert parse_jd_min_experience(jd_text) == expected


def test_education_levels_section_awareness_and_ambiguity_guards() -> None:
    # MS Office / Excel / SQL and verb "be" must never produce false degrees.
    ambiguous_text = (
        "Must be able to work with MS Excel, MS Office, MS Word, MS SQL, "
        "and ms latency targets. Will be responsible for documentation."
    )
    assert extract_education_levels(ambiguous_text) == []

    # Real guarded abbreviations with degree context MUST match + extract field.
    edu_section = (
        "MS in Data Science | Sample University | 2022\n"
        "BE in Electronics Engineering | Regional College | 2020\n"
    )
    records = extract_education("", sections={"education": edu_section})
    levels = [r.level for r in records]
    assert "masters" in levels
    assert "bachelors" in levels
    fields = {r.level: r.field_of_study for r in records}
    assert fields["masters"] == "Data Science"
    assert fields["bachelors"] == "Electronics Engineering"

    # All 6 canonical degree levels recognized.
    all_levels_text = (
        "Ph.D. in AI; Master of Science in CS; Bachelor of Technology in IT; "
        "Associate of Science; Postgraduate Diploma in Analytics; High School Diploma"
    )
    found_levels = extract_education_levels(all_levels_text)
    assert set(found_levels) == {
        "phd",
        "masters",
        "bachelors",
        "associate",
        "diploma",
        "high_school",
    }

    # Section-aware: ignore degree keyword outside education when education heading exists.
    scoped = extract_education_levels(
        text="Summary mentions MBA candidate",
        sections={
            "summary": "Seeking MBA-aligned leadership roles.",
            "education": "Bachelor of Science in Mathematics | 2021",
        },
    )
    assert scoped == ["bachelors"]


def test_enrich_parsed_resume_and_parse_synthetic_samples() -> None:
    resume_path = SAMPLES_DIR / "resumes" / "01_data_scientist_strong.txt"
    parsed_before = parse_resume_file(resume_path)
    original_raw = parsed_before.raw_text
    original_clean = parsed_before.clean_text
    original_redacted = parsed_before.redacted_text
    assert parsed_before.extracted_skills == []

    enriched = enrich_parsed_resume(parsed_before, reference_date=date(2025, 6, 1))
    # Original Phase 2 object must remain untouched (non-mutating copy).
    assert parsed_before.extracted_skills == []
    assert parsed_before.estimated_years_experience is None
    assert parsed_before.education_levels == []

    assert enriched.raw_text == original_raw
    assert enriched.clean_text == original_clean
    assert enriched.redacted_text == original_redacted
    assert "python" in enriched.extracted_skills
    assert "scikit-learn" in enriched.extracted_skills
    assert "a/b testing" in enriched.extracted_skills
    assert enriched.estimated_years_experience is not None
    assert enriched.estimated_years_experience >= 3.0
    assert enriched.education_levels == ["masters", "bachelors"]

    jd_path = Path(SAMPLES_DIR) / "jobs" / "01_ml_engineer.txt"
    jd_spec = parse_job_description(jd_path.read_text(encoding="utf-8"))
    assert "Machine Learning Engineer" in jd_spec.title
    assert jd_spec.company == "Fictional AI Labs"
    assert jd_spec.min_years_experience == 3.0
    assert "python" in jd_spec.required_skills
    assert "scikit-learn" in jd_spec.required_skills
    assert "pytorch" in jd_spec.preferred_skills
    assert "a/b testing" in jd_spec.preferred_skills
    assert set(jd_spec.required_skills).isdisjoint(jd_spec.preferred_skills)
    assert set(jd_spec.required_skills).issubset(set(jd_spec.all_skills))
    assert "masters" in jd_spec.education_requirements
    assert "bachelors" in jd_spec.education_requirements
