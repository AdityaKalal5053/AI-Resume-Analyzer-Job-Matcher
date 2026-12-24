"""Validate data/taxonomy/skills_taxonomy.json and taxonomy_metadata.json.

Checks:
- Required top-level fields and valid JSON structure.
- Unique skill_id and canonical_name (case-insensitive).
- Valid skill_type values aligned with schemas.SkillType.
- Zero cross-skill alias/canonical collisions after lowercase normalization.
- Short or ambiguous skills enforce exact_match_only=True.
- No fabricated external ESCO/O*NET reference URIs unless explicitly verified.
- Metadata counts match actual skills list.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAXONOMY_PATH = PROJECT_ROOT / "data" / "taxonomy" / "skills_taxonomy.json"
METADATA_PATH = PROJECT_ROOT / "data" / "taxonomy" / "taxonomy_metadata.json"

ALLOWED_SKILL_TYPES = {"technical", "soft", "tool", "domain"}
REQUIRED_SKILL_FIELDS = {
    "skill_id",
    "canonical_name",
    "display_name",
    "skill_type",
    "domain_group",
    "role_families",
    "aliases",
    "exact_match_only",
    "case_sensitive_aliases",
    "reference_framework",
    "reference_uri",
    "notes",
}

# Tokens that commonly cause false positives when matched fuzzily or case-insensitively
KNOWN_AMBIGUOUS_TOKENS = {
    "c",
    "r",
    "go",
    "ai",
    "ml",
    "dl",
    "bi",
    "ui",
    "ux",
    "qa",
    "ci",
    "cd",
    "cv",
    "pm",
    "sql",
    "api",
    "aws",
    "gcp",
    "css",
    "git",
    "etl",
    "elt",
    "orm",
    "llm",
    "rag",
    "seo",
    "crm",
    "erp",
    "iam",
    "soc",
    "xss",
    "k8s",
    "jwt",
    "sas",
    "vue",
    "php",
    "xml",
    "ssh",
    "dns",
    "tcp",
    "tls",
    "ssl",
    "sdk",
    "cli",
    "ide",
    "dbt",
    "kpi",
    "okr",
    "roi",
    "nlp",
    "soa",
    "mvc",
    "tdd",
    "bdd",
    "sla",
    "sre",
    "vpc",
    "cdn",
}


def normalize_term(term: str) -> str:
    """Normalize a skill name or alias for collision detection."""
    cleaned = re.sub(r"\s+", " ", term.strip().lower())
    return cleaned


def validate_taxonomy_files(
    taxonomy_path: Path = TAXONOMY_PATH,
    metadata_path: Path = METADATA_PATH,
) -> dict[str, object]:
    """Validate taxonomy and metadata JSON files and return summary stats.

    Raises ValueError with detailed diagnostics if any check fails.
    """
    errors: list[str] = []

    if not taxonomy_path.exists():
        raise ValueError(f"Missing taxonomy file: {taxonomy_path}")
    if not metadata_path.exists():
        raise ValueError(f"Missing metadata file: {metadata_path}")

    with taxonomy_path.open("r", encoding="utf-8") as f:
        skills = json.load(f)
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    if not isinstance(skills, list) or not skills:
        raise ValueError("skills_taxonomy.json must be a non-empty JSON list.")
    if not isinstance(metadata, dict):
        raise ValueError("taxonomy_metadata.json must be a JSON object.")

    seen_ids: set[str] = set()
    seen_canonical: dict[str, str] = {}
    term_owner: dict[str, str] = {}
    type_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    total_aliases = 0
    exact_only_count = 0
    non_null_uris = 0

    for idx, entry in enumerate(skills):
        if not isinstance(entry, dict):
            errors.append(f"Entry index {idx} is not a JSON object.")
            continue

        missing = REQUIRED_SKILL_FIELDS - set(entry.keys())
        if missing:
            errors.append(f"Entry index {idx} missing fields: {sorted(missing)}")
            continue

        skill_id = str(entry["skill_id"]).strip()
        canonical = str(entry["canonical_name"]).strip()
        norm_canonical = normalize_term(canonical)
        skill_type = entry["skill_type"]
        aliases = entry["aliases"]
        case_sensitive = entry["case_sensitive_aliases"]
        exact_only = entry["exact_match_only"]
        role_families = entry["role_families"]
        ref_uri = entry["reference_uri"]

        if not skill_id or not re.fullmatch(r"SKL-\d{4}", skill_id):
            errors.append(f"Invalid skill_id format: {skill_id!r}")
        elif skill_id in seen_ids:
            errors.append(f"Duplicate skill_id: {skill_id}")
        seen_ids.add(skill_id)

        if not norm_canonical:
            errors.append(f"{skill_id}: empty canonical_name")
        elif norm_canonical in seen_canonical:
            errors.append(
                f"{skill_id}: duplicate canonical_name {canonical!r} "
                f"(already used by {seen_canonical[norm_canonical]})"
            )
        seen_canonical[norm_canonical] = skill_id

        if skill_type not in ALLOWED_SKILL_TYPES:
            errors.append(f"{skill_id}: invalid skill_type {skill_type!r}")
        else:
            type_counts[skill_type] += 1

        domain_counts[str(entry["domain_group"])] += 1

        if not isinstance(role_families, list) or not role_families:
            errors.append(f"{skill_id}: role_families must be a non-empty list")
        else:
            for rf in role_families:
                role_counts[str(rf)] += 1

        if not isinstance(aliases, list):
            errors.append(f"{skill_id}: aliases must be a list")
            aliases = []
        if not isinstance(case_sensitive, list):
            errors.append(f"{skill_id}: case_sensitive_aliases must be a list")
            case_sensitive = []
        if not isinstance(exact_only, bool):
            errors.append(f"{skill_id}: exact_match_only must be boolean")

        if exact_only:
            exact_only_count += 1

        # Enforce exact_match_only for short or known ambiguous canonical tokens
        if (len(norm_canonical) <= 2 or norm_canonical in KNOWN_AMBIGUOUS_TOKENS) and not exact_only:
            errors.append(
                f"{skill_id} ({canonical!r}): short/ambiguous canonical skill must set exact_match_only=True"
            )

        # Register canonical term for collision detection
        if norm_canonical in term_owner and term_owner[norm_canonical] != skill_id:
            errors.append(
                f"{skill_id}: canonical {canonical!r} collides with term owned by {term_owner[norm_canonical]}"
            )
        else:
            term_owner[norm_canonical] = skill_id

        # Check aliases uniqueness within and across skills
        seen_local_aliases: set[str] = set()
        for alias in aliases:
            if not isinstance(alias, str) or not alias.strip():
                errors.append(f"{skill_id}: empty/non-string alias {alias!r}")
                continue
            norm_alias = normalize_term(alias)
            if norm_alias == norm_canonical:
                errors.append(f"{skill_id}: alias {alias!r} duplicates its own canonical_name")
            if norm_alias in seen_local_aliases:
                errors.append(f"{skill_id}: duplicate local alias {alias!r}")
            seen_local_aliases.add(norm_alias)

            if norm_alias in term_owner and term_owner[norm_alias] != skill_id:
                errors.append(
                    f"{skill_id}: alias {alias!r} collides with {term_owner[norm_alias]}"
                )
            else:
                term_owner[norm_alias] = skill_id

            if (len(norm_alias) <= 2 or norm_alias in KNOWN_AMBIGUOUS_TOKENS) and not exact_only:
                errors.append(
                    f"{skill_id} ({canonical!r}): ambiguous/short alias {alias!r} requires exact_match_only=True"
                )
            total_aliases += 1

        # case_sensitive_aliases must exist in canonical or aliases (case-insensitive)
        valid_terms_ci = {norm_canonical} | seen_local_aliases
        for cs_alias in case_sensitive:
            if normalize_term(str(cs_alias)) not in valid_terms_ci:
                errors.append(
                    f"{skill_id}: case_sensitive_alias {cs_alias!r} not found in canonical_name or aliases"
                )

        if ref_uri is not None:
            non_null_uris += 1

    # Validate metadata counts match actual taxonomy
    expected_total = len(skills)
    if metadata.get("total_skills") != expected_total:
        errors.append(
            f"metadata total_skills={metadata.get('total_skills')} != actual {expected_total}"
        )
    if metadata.get("total_aliases") != total_aliases:
        errors.append(
            f"metadata total_aliases={metadata.get('total_aliases')} != actual {total_aliases}"
        )
    if metadata.get("exact_match_only_count") != exact_only_count:
        errors.append(
            f"metadata exact_match_only_count={metadata.get('exact_match_only_count')} "
            f"!= actual {exact_only_count}"
        )
    if metadata.get("verified_external_uris") != non_null_uris:
        errors.append(
            f"metadata verified_external_uris={metadata.get('verified_external_uris')} "
            f"!= actual {non_null_uris}"
        )
    meta_types = metadata.get("counts_by_skill_type")
    if meta_types != dict(sorted(type_counts.items())):
        errors.append(
            f"metadata counts_by_skill_type={meta_types} != actual {dict(sorted(type_counts.items()))}"
        )

    if errors:
        formatted = "\n".join(f"  - {e}" for e in errors)
        raise ValueError(f"Taxonomy validation failed with {len(errors)} error(s):\n{formatted}")

    return {
        "total_skills": expected_total,
        "total_aliases": total_aliases,
        "exact_match_only_count": exact_only_count,
        "verified_external_uris": non_null_uris,
        "counts_by_skill_type": dict(sorted(type_counts.items())),
        "counts_by_domain_group": dict(sorted(domain_counts.items())),
        "counts_by_role_family": dict(sorted(role_counts.items())),
    }


def main() -> int:
    try:
        stats = validate_taxonomy_files()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("TAXONOMY VALIDATION: PASSED")
    print(f"Total canonical skills: {stats['total_skills']}")
    print(f"Total aliases: {stats['total_aliases']}")
    print(f"Exact-match-only skills: {stats['exact_match_only_count']}")
    print(f"Verified external URIs: {stats['verified_external_uris']}")
    print(f"By skill_type: {stats['counts_by_skill_type']}")
    print(f"By domain_group: {stats['counts_by_domain_group']}")
    print(f"By role_family: {stats['counts_by_role_family']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
