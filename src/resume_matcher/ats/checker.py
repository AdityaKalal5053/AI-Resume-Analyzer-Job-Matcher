"""Transparent, heuristic ATS-readiness checklist (not a proprietary vendor score)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

from resume_matcher.config import DEFAULT_ATS_WEIGHTS
from resume_matcher.schemas import ATSCheckItem, ATSReport, JobSpec, ParsedResume, SkillGapResult

DEFAULT_ATS_SEMANTIC_CREDIT_FACTOR = 0.70

ATS_DISCLAIMER = (
    "Heuristic ATS-readiness indicator based on common parsing practices, "
    "not a proprietary vendor ATS score."
)

_QUANTIFIED_METRIC_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\$\s?\d[\d,.]*[kKmMbB]?|\b\d+(?:\.\d+)?\s*[x×]\b|"
    r"\b\d[\d,.]*\+?\s*(?:users|customers|clients|records|rows|hours|hrs|days|weeks|"
    r"months|years|ms|seconds|requests|tickets|projects|pipelines|models|endpoints|"
    r"defects|bugs|servers|deployments|teams|engineers|students)\b|"
    r"(?<!\w)\$?\d+(?:\.\d+)?[kKmMbB]\+?(?=\s|[.,;:)!?]|$))",
    re.IGNORECASE,
)

_STRONG_ACTION_VERBS: frozenset[str] = frozenset(
    {
        "accelerated",
        "achieved",
        "architected",
        "automated",
        "built",
        "collaborated",
        "created",
        "delivered",
        "deployed",
        "designed",
        "developed",
        "drove",
        "engineered",
        "established",
        "executed",
        "expanded",
        "generated",
        "implemented",
        "improved",
        "increased",
        "initiated",
        "integrated",
        "launched",
        "led",
        "maintained",
        "managed",
        "mentored",
        "migrated",
        "modeled",
        "optimized",
        "orchestrated",
        "partnered",
        "performed",
        "piloted",
        "reduced",
        "refactored",
        "resolved",
        "scaled",
        "shipped",
        "simplified",
        "spearheaded",
        "streamlined",
        "tracked",
        "trained",
        "validated",
        "visualized",
    }
)

_WEAK_FILLER_RE = re.compile(
    r"\b(?:responsible\s+for|helped\s+with|worked\s+on|assisted\s+in|duties\s+included)\b",
    re.IGNORECASE,
)

_BULLET_LINE_RE = re.compile(r"^\s*[-•*]\s+(.+)$")


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _validate_ats_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    source = dict(DEFAULT_ATS_WEIGHTS) if weights is None else dict(weights)
    if not source:
        raise ValueError("ATS weights must not be empty.")
    cleaned: dict[str, float] = {}
    for k, v in source.items():
        val = float(v)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"ATS weight for {k!r} must be finite and >= 0, got {v!r}")
        cleaned[str(k)] = val
    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError("ATS weights sum must be > 0.")
    return {k: v / total for k, v in cleaned.items()}


def _check_parseability(parsed: ParsedResume) -> tuple[float, list[ATSCheckItem]]:
    clean = parsed.clean_text or ""
    word_count = parsed.word_count if parsed.word_count > 0 else len(clean.split())
    text_ok = word_count >= 100
    text_score = 1.0 if word_count >= 150 else _clamp01(word_count / 150.0)

    bad_chars = sum(1 for ch in clean if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t"))
    bad_ratio = (bad_chars / len(clean)) if clean else 1.0
    encoding_ok = bool(clean) and bad_ratio <= 0.005
    encoding_score = 1.0 if encoding_ok else (0.0 if not clean else _clamp01(1.0 - bad_ratio * 20))

    severe_warnings = [
        w
        for w in parsed.parse_warnings
        if any(tok in w.lower() for tok in ("scanned", "corrupt", "empty", "image-only", "failed"))
    ]
    warn_ok = not severe_warnings
    warn_score = 1.0 if warn_ok else 0.25

    pages = parsed.page_count
    if pages <= 0:
        page_score, page_ok, page_detail = 1.0, True, "Single/text resume (no page-count issue)."
    elif pages <= 2:
        page_score, page_ok, page_detail = 1.0, True, f"{pages} page(s) — standard ATS-friendly length."
    elif pages == 3:
        page_score, page_ok, page_detail = 0.75, True, "3 pages — slightly long for typical screening."
    else:
        page_score, page_ok, page_detail = 0.4, False, f"{pages} pages — consider trimming to 1–2 pages."

    items = [
        ATSCheckItem(
            name="Extractable text length",
            category="parseability",
            passed=text_ok,
            score=round(text_score, 4),
            weight=0.35,
            detail=f"{word_count} extracted words.",
            recommendation="" if text_ok else "Ensure resume uses selectable text (not scanned images).",
        ),
        ATSCheckItem(
            name="Character encoding cleanliness",
            category="parseability",
            passed=encoding_ok,
            score=round(encoding_score, 4),
            weight=0.25,
            detail=f"Garbled/control character ratio: {bad_ratio:.4f}.",
            recommendation="" if encoding_ok else "Export as clean UTF-8 PDF/DOCX without custom symbol fonts.",
        ),
        ATSCheckItem(
            name="Parser warning hygiene",
            category="parseability",
            passed=warn_ok,
            score=round(warn_score, 4),
            weight=0.25,
            detail="No severe parse warnings." if warn_ok else f"{len(severe_warnings)} severe warning(s).",
            recommendation="" if warn_ok else "Simplify layout/tables and avoid embedded image text.",
        ),
        ATSCheckItem(
            name="Page count suitability",
            category="parseability",
            passed=page_ok,
            score=round(page_score, 4),
            weight=0.15,
            detail=page_detail,
            recommendation="" if page_ok else "Condense content to 1–2 focused pages where practical.",
        ),
    ]
    cat_score = sum(item.score * item.weight for item in items) * 100.0
    return round(cat_score, 2), items


def _check_sections(parsed: ParsedResume) -> tuple[float, list[ATSCheckItem]]:
    sections = {k: v.strip() for k, v in (parsed.sections or {}).items() if v and v.strip()}
    core_checks = [
        ("experience", "Experience section present", 0.30, "Add a clearly labeled 'Experience' section."),
        ("education", "Education section present", 0.25, "Add a clearly labeled 'Education' section."),
        ("skills", "Skills section present", 0.25, "Add a 'Technical Skills' or 'Skills' section."),
        ("summary", "Summary/Objective section present", 0.10, "Consider adding a concise Summary section."),
    ]
    items: list[ATSCheckItem] = []
    for key, label, weight, rec in core_checks:
        present = key in sections
        items.append(
            ATSCheckItem(
                name=label,
                category="sections",
                passed=present,
                score=1.0 if present else 0.0,
                weight=weight,
                detail=f"Section '{key}' detected." if present else f"Section '{key}' not detected.",
                recommendation="" if present else rec,
            )
        )

    extra_present = any(k in sections for k in ("projects", "certifications", "achievements"))
    items.append(
        ATSCheckItem(
            name="Supporting section (Projects/Certifications/Achievements)",
            category="sections",
            passed=extra_present,
            score=1.0 if extra_present else 0.4,
            weight=0.10,
            detail="Supporting section detected." if extra_present else "No supporting section found.",
            recommendation="" if extra_present else "Add Projects or Certifications to strengthen evidence.",
        )
    )
    cat_score = sum(item.score * item.weight for item in items) * 100.0
    return round(cat_score, 2), items


def _normalize_skill_set(skills: Sequence[str]) -> set[str]:
    return {" ".join(str(s).strip().lower().split()) for s in skills if str(s).strip()}


def _check_keywords(
    job_spec: JobSpec,
    skill_gap: SkillGapResult | None,
    lexical_score: float | None,
    *,
    semantic_credit_factor: float = DEFAULT_ATS_SEMANTIC_CREDIT_FACTOR,
) -> tuple[float, list[ATSCheckItem]]:
    req_set = _normalize_skill_set(job_spec.required_skills)
    pref_set = _normalize_skill_set(job_spec.preferred_skills) - req_set
    gen_set = _normalize_skill_set(job_spec.all_skills)
    req_total = len(req_set)
    pref_total = len(pref_set)
    gen_total = len(gen_set)

    def _weighted_hits(tier: str | None) -> tuple[float, int]:
        if skill_gap is None:
            return 0.0, 0
        exact_n = sum(1 for m in skill_gap.exact_matches if tier is None or m.tier == tier)
        sem_credit = sum(
            semantic_credit_factor * m.similarity
            for m in skill_gap.semantic_matches
            if tier is None or m.tier == tier
        )
        sem_n = sum(1 for m in skill_gap.semantic_matches if tier is None or m.tier == tier)
        return float(exact_n) + sem_credit, exact_n + sem_n

    if skill_gap is not None and req_total > 0:
        req_credit, req_matched = _weighted_hits("required")
        req_cov = _clamp01(req_credit / req_total)
        req_detail = f"{req_matched}/{req_total} required skills aligned (weighted coverage {req_cov * 100:.1f}%)."
        req_rec = (
            ""
            if not skill_gap.missing_required
            else f"Add genuine evidence for missing required skills: {', '.join(skill_gap.missing_required[:5])}."
        )
    elif skill_gap is not None and gen_total > 0:
        gen_credit, gen_matched = _weighted_hits(None)
        req_cov = _clamp01(gen_credit / gen_total)
        req_detail = f"{gen_matched}/{gen_total} general JD skills aligned (weighted coverage {req_cov * 100:.1f}%)."
        req_rec = "" if req_cov >= 0.7 else "Strengthen alignment with key JD terminology."
    else:
        req_cov = 0.0
        req_detail = "No JD required skills provided."
        req_rec = "Review job description keywords manually."

    if skill_gap is not None and pref_total > 0:
        pref_credit, pref_matched = _weighted_hits("preferred")
        pref_cov = _clamp01(pref_credit / pref_total)
        pref_detail = f"{pref_matched}/{pref_total} preferred skills aligned (weighted coverage {pref_cov * 100:.1f}%)."
        pref_rec = (
            ""
            if not skill_gap.missing_preferred
            else f"Optional boost: {', '.join(skill_gap.missing_preferred[:4])}."
        )
    else:
        pref_cov = req_cov
        pref_detail = "No separate preferred skills list detected in JD."
        pref_rec = ""

    lex_norm = _clamp01((lexical_score or 0.0) / 100.0)
    items = [
        ATSCheckItem(
            name="Required JD skill coverage",
            category="keywords",
            passed=req_cov >= 0.6,
            score=round(req_cov, 4),
            weight=0.55,
            detail=req_detail,
            recommendation=req_rec,
        ),
        ATSCheckItem(
            name="Preferred JD skill coverage",
            category="keywords",
            passed=pref_cov >= 0.4,
            score=round(pref_cov, 4),
            weight=0.20,
            detail=pref_detail,
            recommendation=pref_rec,
        ),
        ATSCheckItem(
            name="JD lexical keyword overlap",
            category="keywords",
            passed=lex_norm >= 0.25,
            score=round(lex_norm, 4),
            weight=0.25,
            detail=f"TF-IDF keyword similarity: {(lexical_score or 0.0):.1f}/100.",
            recommendation="" if lex_norm >= 0.25 else "Mirror relevant domain phrasing naturally in experience bullets.",
        ),
    ]
    cat_score = sum(item.score * item.weight for item in items) * 100.0
    return round(cat_score, 2), items


def _check_impact_language(parsed: ParsedResume) -> tuple[float, list[ATSCheckItem]]:
    sections = parsed.sections or {}
    impact_text = "\n".join(
        sections.get(k, "") for k in ("experience", "projects", "achievements") if sections.get(k)
    ).strip()
    if not impact_text:
        impact_text = parsed.clean_text or ""

    bullets = [
        m.group(1).strip()
        for line in impact_text.splitlines()
        if (m := _BULLET_LINE_RE.match(line))
    ]
    quantified_hits = len(_QUANTIFIED_METRIC_RE.findall(impact_text))
    quant_score = _clamp01(quantified_hits / 4.0)
    quant_ok = quantified_hits >= 2

    if bullets:
        verb_hits = sum(
            1 for b in bullets if b.split()[0].strip(",.:;()").lower() in _STRONG_ACTION_VERBS
        )
        verb_ratio = verb_hits / len(bullets)
    else:
        tokens = {w.strip(",.:;()").lower() for w in impact_text.split()}
        verb_hits = len(tokens & _STRONG_ACTION_VERBS)
        verb_ratio = _clamp01(verb_hits / 6.0)
    verb_ok = verb_ratio >= 0.4

    filler_hits = len(_WEAK_FILLER_RE.findall(impact_text))
    filler_score = 1.0 if filler_hits == 0 else _clamp01(1.0 - 0.25 * filler_hits)
    filler_ok = filler_hits <= 1

    items = [
        ATSCheckItem(
            name="Quantified outcomes/metrics",
            category="impact",
            passed=quant_ok,
            score=round(quant_score, 4),
            weight=0.45,
            detail=f"{quantified_hits} quantified metric token(s) detected.",
            recommendation="" if quant_ok else "Quantify impact (e.g., %, time saved, scale, counts).",
        ),
        ATSCheckItem(
            name="Action-verb bullet phrasing",
            category="impact",
            passed=verb_ok,
            score=round(verb_ratio, 4),
            weight=0.35,
            detail=f"Action-verb ratio: {verb_ratio:.2f} ({verb_hits} hit(s)).",
            recommendation="" if verb_ok else "Start bullets with concrete verbs (Built, Designed, Reduced).",
        ),
        ATSCheckItem(
            name="Low weak-filler phrasing",
            category="impact",
            passed=filler_ok,
            score=round(filler_score, 4),
            weight=0.20,
            detail=f"{filler_hits} weak-filler phrase(s) ('responsible for', 'worked on', etc.).",
            recommendation="" if filler_ok else "Replace passive filler phrases with direct ownership verbs.",
        ),
    ]
    cat_score = sum(item.score * item.weight for item in items) * 100.0
    return round(cat_score, 2), items


def _check_readability(parsed: ParsedResume) -> tuple[float, list[ATSCheckItem]]:
    clean = parsed.clean_text or ""
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    words = clean.split()
    word_count = len(words)

    if 200 <= word_count <= 1000:
        len_score, len_ok, len_detail = 1.0, True, f"{word_count} words (optimal ATS length)."
    elif 120 <= word_count < 200:
        len_score, len_ok, len_detail = 0.7, True, f"{word_count} words (concise; ensure key details included)."
    elif 1000 < word_count <= 1500:
        len_score, len_ok, len_detail = 0.75, True, f"{word_count} words (slightly lengthy)."
    elif word_count < 120:
        len_score = _clamp01(word_count / 120.0) * 0.6
        len_ok, len_detail = False, f"{word_count} words (very short)."
    else:
        len_score, len_ok, len_detail = 0.45, False, f"{word_count} words (consider trimming)."

    bullets = [m.group(1).strip() for ln in lines if (m := _BULLET_LINE_RE.match(ln))]
    bullet_ok = len(bullets) >= 3
    bullet_score = 1.0 if bullet_ok else _clamp01(len(bullets) / 3.0)

    segments = bullets if bullets else lines
    avg_len = (sum(len(s.split()) for s in segments) / len(segments)) if segments else 0.0
    if 0.0 < avg_len <= 30.0:
        seg_score, seg_ok = 1.0, True
    elif avg_len == 0.0:
        seg_score, seg_ok = 0.0, False
    else:
        seg_score, seg_ok = _clamp01(1.0 - (avg_len - 30.0) / 40.0), False

    if lines:
        unique_ratio = len({ln.lower() for ln in lines}) / len(lines)
    else:
        unique_ratio = 0.0
    dup_ok = unique_ratio >= 0.9

    items = [
        ATSCheckItem(
            name="Resume word-count band",
            category="readability",
            passed=len_ok,
            score=round(len_score, 4),
            weight=0.30,
            detail=len_detail,
            recommendation="" if len_ok else "Target roughly 200–1,000 concise, relevant words.",
        ),
        ATSCheckItem(
            name="Structured bullet formatting",
            category="readability",
            passed=bullet_ok,
            score=round(bullet_score, 4),
            weight=0.30,
            detail=f"{len(bullets)} bullet line(s) detected.",
            recommendation="" if bullet_ok else "Use concise bullet points under experience/projects.",
        ),
        ATSCheckItem(
            name="Concise line/bullet length",
            category="readability",
            passed=seg_ok,
            score=round(seg_score, 4),
            weight=0.25,
            detail=f"Average line/bullet length: {avg_len:.1f} words.",
            recommendation="" if seg_ok else "Break long paragraphs into focused <= 30-word bullets.",
        ),
        ATSCheckItem(
            name="Low duplicate-line repetition",
            category="readability",
            passed=dup_ok,
            score=round(unique_ratio, 4),
            weight=0.15,
            detail=f"Unique line ratio: {unique_ratio:.2f}.",
            recommendation="" if dup_ok else "Remove repeated lines or boilerplate text.",
        ),
    ]
    cat_score = sum(item.score * item.weight for item in items) * 100.0
    return round(cat_score, 2), items


def evaluate_ats_readiness(
    parsed: ParsedResume,
    *,
    job_spec: JobSpec | None = None,
    skill_gap: SkillGapResult | None = None,
    lexical_score: float | None = None,
    weights: Mapping[str, float] | None = None,
    semantic_credit_factor: float = DEFAULT_ATS_SEMANTIC_CREDIT_FACTOR,
) -> ATSReport:
    """Evaluate transparent heuristic ATS-readiness (JD-aligned or standalone resume-only)."""
    if not (0.0 <= semantic_credit_factor <= 1.0):
        raise ValueError(
            f"semantic_credit_factor must be in [0, 1], got {semantic_credit_factor}"
        )
    base_weights = _validate_ats_weights(weights)

    parse_score, parse_items = _check_parseability(parsed)
    sec_score, sec_items = _check_sections(parsed)
    impact_score, impact_items = _check_impact_language(parsed)
    read_score, read_items = _check_readability(parsed)

    category_scores: dict[str, float] = {
        "parseability": parse_score,
        "sections": sec_score,
        "impact": impact_score,
        "readability": read_score,
    }
    checks: list[ATSCheckItem] = [*parse_items, *sec_items, *impact_items, *read_items]

    if job_spec is not None:
        kw_score, kw_items = _check_keywords(
            job_spec,
            skill_gap,
            lexical_score,
            semantic_credit_factor=semantic_credit_factor,
        )
        category_scores["keywords"] = kw_score
        checks.extend(kw_items)
        active_weights = base_weights
    else:
        # Standalone mode: redistribute the JD keyword weight cleanly across resume-only checks.
        rem_keys = [k for k in base_weights if k in category_scores and base_weights[k] > 0.0]
        rem_sum = sum(base_weights[k] for k in rem_keys)
        active_weights = {
            k: (base_weights[k] / rem_sum if k in rem_keys and rem_sum > 0 else 0.0)
            for k in base_weights
        }

    overall = sum(
        category_scores[k] * active_weights.get(k, 0.0)
        for k in category_scores
    )
    overall_clamped = round(max(0.0, min(100.0, overall if math.isfinite(overall) else 0.0)), 2)

    return ATSReport(
        overall_score=overall_clamped,
        category_scores=category_scores,
        checks=checks,
        disclaimer=ATS_DISCLAIMER,
    )
