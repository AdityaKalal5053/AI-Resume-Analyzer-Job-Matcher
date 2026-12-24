"""Deterministic resume section heading detection and segmentation.

Guarantees zero silent data loss:
- Text before the first heading is stored under "header".
- If no recognized headings exist, the entire text is stored under "full_text".
- Duplicate section occurrences are concatenated rather than overwritten.
- Unrecognized heading-like lines remain attached to their surrounding content.
"""

from __future__ import annotations

import re

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": (
        "summary",
        "professional summary",
        "executive summary",
        "career summary",
        "objective",
        "career objective",
        "profile",
        "professional profile",
        "about me",
        "about",
    ),
    "skills": (
        "skills",
        "technical skills",
        "core skills",
        "key skills",
        "skills and technologies",
        "tools and technologies",
        "technologies",
        "core competencies",
        "competencies",
        "tech stack",
        "programming languages",
    ),
    "experience": (
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "career history",
        "relevant experience",
        "internships",
        "internship experience",
        "work history",
    ),
    "education": (
        "education",
        "academic background",
        "academic qualifications",
        "educational qualifications",
        "qualifications",
        "education and training",
    ),
    "projects": (
        "projects",
        "academic projects",
        "personal projects",
        "key projects",
        "selected projects",
        "transition projects",
        "major projects",
        "project experience",
    ),
    "certifications": (
        "certifications",
        "certificates",
        "licenses",
        "licenses and certifications",
        "certifications and licenses",
        "training and certifications",
        "courses",
        "courses and certifications",
    ),
    "achievements": (
        "achievements",
        "awards",
        "honors",
        "honors and awards",
        "accomplishments",
        "publications",
        "extracurricular",
        "extracurricular activities",
        "volunteer",
        "volunteering",
        "activities",
    ),
    "contact": (
        "contact",
        "contact info",
        "contact information",
        "personal details",
        "personal information",
    ),
}

# Precomputed normalized lookup map: alias -> canonical section key
_ALIAS_TO_SECTION: dict[str, str] = {
    alias: canonical
    for canonical, aliases in SECTION_ALIASES.items()
    for alias in aliases
}

_NUMBER_PREFIX_RE = re.compile(r"^(?:\d+|[IVXLCDM]+)[.)]\s+", re.IGNORECASE)
_WRAP_DECORATION_RE = re.compile(r"^[\s\-_=*~#*•:]+|[\s\-_=*~#*•:]+$")


def _normalize_heading_candidate(line: str) -> str:
    candidate = line.strip()
    if not candidate or len(candidate) > 60:
        return ""
    candidate = _WRAP_DECORATION_RE.sub("", candidate)
    candidate = _NUMBER_PREFIX_RE.sub("", candidate)
    candidate = _WRAP_DECORATION_RE.sub("", candidate)
    candidate = candidate.replace("&", " and ")
    candidate = re.sub(r"\s+", " ", candidate).strip().lower()
    if len(candidate.split()) > 5:
        return ""
    return candidate


def detect_section_heading(line: str) -> str | None:
    """Return canonical section name if line looks like a recognized heading."""
    norm = _normalize_heading_candidate(line)
    if not norm:
        return None
    return _ALIAS_TO_SECTION.get(norm)


def segment_sections(text: str) -> tuple[dict[str, str], list[str]]:
    """Split cleaned resume text into canonical sections without discarding content.

    Returns (sections_dict, warnings).
    """
    if not text or not text.strip():
        return {}, ["No text available for section segmentation."]

    sections: dict[str, str] = {}
    warnings: list[str] = []
    buffers: list[tuple[str, list[str]]] = []
    current_name = "header"
    current_lines: list[str] = []
    found_any_heading = False

    for line in text.split("\n"):
        detected = detect_section_heading(line)
        if detected is not None:
            found_any_heading = True
            if any(item.strip() for item in current_lines):
                buffers.append((current_name, current_lines))
            current_name = detected
            current_lines = []
        else:
            current_lines.append(line)

    if any(item.strip() for item in current_lines):
        buffers.append((current_name, current_lines))

    if not found_any_heading:
        warnings.append(
            "No standard resume section headings detected; preserved all content under 'full_text'."
        )
        return {"full_text": text.strip()}, warnings

    for name, lines in buffers:
        body = "\n".join(lines).strip()
        if not body:
            continue
        if name in sections:
            sections[name] = f"{sections[name]}\n\n{body}"
        else:
            sections[name] = body

    return sections, warnings
