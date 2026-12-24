"""Resume profile enrichment and job description parsing built on Phase 3A NLP."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from resume_matcher.nlp.education import (
    EducationRecord,
    extract_education,
    extract_education_levels,
)
from resume_matcher.nlp.experience import (
    ExperienceEstimate,
    estimate_experience,
    parse_jd_min_experience,
)
from resume_matcher.nlp.skills import ExtractedSkillMatch, extract_jd_skills, extract_skills
from resume_matcher.nlp.taxonomy import SkillTaxonomy, get_default_taxonomy
from resume_matcher.parsers.cleaning import clean_resume_text
from resume_matcher.schemas import JobSpec, ParsedResume

_JD_TITLE_RE = re.compile(r"^\s*(?:job\s+title|title|role|position)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_JD_COMPANY_RE = re.compile(r"^\s*(?:company|organization|employer)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class EnrichedResumeProfile:
    """Extended NLP profile keeping detailed match, experience, and education metadata."""

    parsed_resume: ParsedResume
    skill_matches: tuple[ExtractedSkillMatch, ...]
    experience: ExperienceEstimate
    education: tuple[EducationRecord, ...]


def enrich_parsed_resume(
    parsed: ParsedResume,
    *,
    taxonomy: SkillTaxonomy | None = None,
    reference_date: date | None = None,
    enable_fuzzy: bool = False,
) -> ParsedResume:
    """Return a copy of ParsedResume enriched with Phase 3A NLP fields.

    Kept separate from the Phase 2 parsing pipeline so Phase 2 behavior and tests
    remain unchanged. Scans `clean_text` (local-only normalized text) and `sections`.
    """
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    source_text = parsed.clean_text or parsed.raw_text

    skill_matches = extract_skills(
        source_text,
        sections=parsed.sections or None,
        taxonomy=tax,
        enable_fuzzy=enable_fuzzy,
    )
    experience = estimate_experience(
        source_text,
        sections=parsed.sections or None,
        reference_date=reference_date,
    )
    edu_levels = extract_education_levels(
        source_text,
        sections=parsed.sections or None,
    )

    return parsed.model_copy(
        update={
            "extracted_skills": [m.canonical_name for m in skill_matches],
            "estimated_years_experience": experience.years,
            "education_levels": edu_levels,
        }
    )


def build_enriched_profile(
    parsed: ParsedResume,
    *,
    taxonomy: SkillTaxonomy | None = None,
    reference_date: date | None = None,
    enable_fuzzy: bool = False,
) -> EnrichedResumeProfile:
    """Build both the enriched ParsedResume and detailed NLP provenance records."""
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    source_text = parsed.clean_text or parsed.raw_text

    skill_matches = tuple(
        extract_skills(
            source_text,
            sections=parsed.sections or None,
            taxonomy=tax,
            enable_fuzzy=enable_fuzzy,
        )
    )
    experience = estimate_experience(
        source_text,
        sections=parsed.sections or None,
        reference_date=reference_date,
    )
    education = tuple(
        extract_education(
            source_text,
            sections=parsed.sections or None,
        )
    )
    edu_levels = list(dict.fromkeys(rec.level for rec in education))

    enriched_resume = parsed.model_copy(
        update={
            "extracted_skills": [m.canonical_name for m in skill_matches],
            "estimated_years_experience": experience.years,
            "education_levels": edu_levels,
        }
    )
    return EnrichedResumeProfile(
        parsed_resume=enriched_resume,
        skill_matches=skill_matches,
        experience=experience,
        education=education,
    )


def parse_job_description(
    raw_text: str,
    *,
    title: str = "",
    company: str = "",
    taxonomy: SkillTaxonomy | None = None,
    enable_fuzzy: bool = False,
) -> JobSpec:
    """Parse a raw job description into a structured schemas.JobSpec."""
    clean_text = clean_resume_text(raw_text)
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()

    inferred_title = title.strip()
    if not inferred_title:
        m_title = _JD_TITLE_RE.search(clean_text)
        if m_title:
            inferred_title = m_title.group(1).strip()

    inferred_company = company.strip()
    if not inferred_company:
        m_comp = _JD_COMPANY_RE.search(clean_text)
        if m_comp:
            inferred_company = m_comp.group(1).strip()

    required, preferred, all_skills = extract_jd_skills(
        clean_text,
        taxonomy=tax,
        enable_fuzzy=enable_fuzzy,
    )
    min_years = parse_jd_min_experience(clean_text)
    education_reqs = extract_education_levels(clean_text)

    return JobSpec(
        title=inferred_title,
        company=inferred_company,
        raw_text=raw_text,
        clean_text=clean_text,
        required_skills=required,
        preferred_skills=preferred,
        all_skills=all_skills,
        min_years_experience=min_years,
        education_requirements=education_reqs,
    )
