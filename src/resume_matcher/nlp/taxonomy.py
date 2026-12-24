"""Skill taxonomy loader and normalized lookup structures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from resume_matcher.config import TAXONOMY_DIR
from resume_matcher.schemas import SkillType

DEFAULT_TAXONOMY_PATH = TAXONOMY_DIR / "skills_taxonomy.json"


@dataclass(frozen=True)
class SkillEntry:
    """Single canonical skill entry from data/taxonomy/skills_taxonomy.json."""

    skill_id: str
    canonical_name: str
    display_name: str
    skill_type: SkillType
    domain_group: str
    role_families: tuple[str, ...]
    aliases: tuple[str, ...]
    exact_match_only: bool
    case_sensitive_aliases: tuple[str, ...]
    reference_uri: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class SkillSurfacePattern:
    """Normalized surface phrase mapped to a canonical taxonomy entry."""

    skill_id: str
    canonical_name: str
    display_name: str
    skill_type: SkillType
    surface: str
    is_canonical: bool
    case_sensitive: bool
    exact_match_only: bool
    char_len: int
    token_count: int


@dataclass(frozen=True)
class SkillTaxonomy:
    """Indexed, deterministic view over the curated skill taxonomy."""

    entries: tuple[SkillEntry, ...]
    by_canonical: dict[str, SkillEntry]
    by_id: dict[str, SkillEntry]
    patterns: tuple[SkillSurfacePattern, ...]

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, canonical_name: str) -> SkillEntry | None:
        """Look up a canonical skill entry case-insensitively."""
        return self.by_canonical.get(canonical_name.strip().lower())


def _build_surface_patterns(entries: tuple[SkillEntry, ...]) -> tuple[SkillSurfacePattern, ...]:
    """Compile deduplicated surface patterns sorted longest-phrase-first."""
    seen: set[tuple[str, str, bool]] = set()
    patterns: list[SkillSurfacePattern] = []

    def _add(entry: SkillEntry, raw_surface: str, *, is_canonical: bool, case_sensitive: bool) -> None:
        surface = " ".join(raw_surface.strip().split())
        if not surface:
            return
        dedupe_key = (entry.skill_id, surface if case_sensitive else surface.lower(), case_sensitive)
        if dedupe_key in seen:
            return
        seen.add(dedupe_key)
        patterns.append(
            SkillSurfacePattern(
                skill_id=entry.skill_id,
                canonical_name=entry.canonical_name,
                display_name=entry.display_name,
                skill_type=entry.skill_type,
                surface=surface,
                is_canonical=is_canonical,
                case_sensitive=case_sensitive,
                exact_match_only=entry.exact_match_only,
                char_len=len(surface),
                token_count=len(surface.split()),
            )
        )

    for entry in entries:
        cs_lower = {alias.strip().lower() for alias in entry.case_sensitive_aliases if alias.strip()}

        # Case-insensitive canonical name unless guarded by case_sensitive_aliases.
        if entry.canonical_name.strip().lower() not in cs_lower:
            _add(entry, entry.canonical_name, is_canonical=True, case_sensitive=False)

        for alias in entry.aliases:
            if alias.strip().lower() not in cs_lower:
                _add(entry, alias, is_canonical=False, case_sensitive=False)

        for cs_alias in entry.case_sensitive_aliases:
            is_canon = cs_alias.strip().lower() == entry.canonical_name.strip().lower()
            _add(entry, cs_alias, is_canonical=is_canon, case_sensitive=True)

    # Longest surface first so e.g. "C++" / "CI/CD" / "Node.js" reserve spans before shorter tokens.
    patterns.sort(
        key=lambda p: (
            -p.char_len,
            -p.token_count,
            0 if p.is_canonical else 1,
            0 if p.case_sensitive else 1,
            p.surface.lower(),
            p.skill_id,
        )
    )
    return tuple(patterns)


def load_taxonomy(path: Path | str | None = None) -> SkillTaxonomy:
    """Load and index the curated JSON skill taxonomy."""
    target = Path(path) if path is not None else DEFAULT_TAXONOMY_PATH
    raw_items = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"Expected a non-empty JSON list in taxonomy file: {target.name}")

    entries: list[SkillEntry] = []
    by_canonical: dict[str, SkillEntry] = {}
    by_id: dict[str, SkillEntry] = {}

    for item in raw_items:
        canonical = str(item["canonical_name"]).strip().lower()
        skill_id = str(item["skill_id"]).strip()
        if canonical in by_canonical:
            raise ValueError(f"Duplicate canonical skill in taxonomy: {canonical!r}")
        if skill_id in by_id:
            raise ValueError(f"Duplicate skill_id in taxonomy: {skill_id!r}")

        entry = SkillEntry(
            skill_id=skill_id,
            canonical_name=canonical,
            display_name=str(item.get("display_name") or canonical),
            skill_type=item["skill_type"],
            domain_group=str(item.get("domain_group", "")),
            role_families=tuple(str(r) for r in item.get("role_families", [])),
            aliases=tuple(str(a) for a in item.get("aliases", [])),
            exact_match_only=bool(item.get("exact_match_only", False)),
            case_sensitive_aliases=tuple(str(a) for a in item.get("case_sensitive_aliases", [])),
            reference_uri=item.get("reference_uri"),
            notes=str(item.get("notes", "")),
        )
        entries.append(entry)
        by_canonical[canonical] = entry
        by_id[skill_id] = entry

    entries_tuple = tuple(entries)
    return SkillTaxonomy(
        entries=entries_tuple,
        by_canonical=by_canonical,
        by_id=by_id,
        patterns=_build_surface_patterns(entries_tuple),
    )


@lru_cache(maxsize=1)
def get_default_taxonomy() -> SkillTaxonomy:
    """Return a cached instance of the project's default skill taxonomy."""
    return load_taxonomy(DEFAULT_TAXONOMY_PATH)
