"""Prepare strictly blind dual-annotator packets from private Djinni candidate pools.

PRIVACY & SAFETY INVARIANTS:
- Strictly offline with ZERO model, embedding, matching, or network imports.
- Reads and writes strictly inside gitignored ``data/benchmark/private/``.
- Annotator-facing packets contain ONLY opaque ``pair_id``, ``resume_text``,
  ``jd_text``, blank ``relevance_grade``, and blank ``annotator_rationale`` —
  NO model scores, NO similarity scores, NO ``role_family`` labels, and NO
  ``source_row_id`` values (preventing anchoring bias and identifier leakage).
- Preserves the Option B retrieval disclosure inside private provenance metadata.
- Prints aggregate counts only — never prints raw CV or JD text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from resume_matcher.config import BENCHMARK_DIR

PRIVATE_BENCHMARK_DIR = BENCHMARK_DIR / "private"
DEFAULT_RESUMES_POOL = PRIVATE_BENCHMARK_DIR / "raw_candidates" / "resumes_pool.jsonl"
DEFAULT_JDS_POOL = PRIVATE_BENCHMARK_DIR / "raw_candidates" / "jds_pool.jsonl"
DEFAULT_OUTPUT_DIR = PRIVATE_BENCHMARK_DIR / "annotation"

OPTION_B_DISCLOSURE = (
    "Option B: Sampled from Hugging Face Datasets Server /rows API (main snapshot) "
    "with pre-fetch, response-header, and post-fetch SHA checks matching pinned commits. "
    "NOT cryptographically linked to pinned Git LFS Parquet SHA-256 digests."
)

# Explicit adjacent-family map used solely by the private pair-sampling helper
# (never exposed in annotator-facing packets).
_ADJACENT_FAMILIES: dict[str, tuple[str, ...]] = {
    "data_science_ml": ("data_engineering", "software_engineering", "cloud_devops"),
    "software_engineering": ("frontend_fullstack", "cloud_devops", "qa_testing", "data_engineering"),
    "frontend_fullstack": ("software_engineering", "qa_testing", "product_business"),
    "cloud_devops": ("software_engineering", "cybersecurity", "data_engineering"),
    "qa_testing": ("software_engineering", "frontend_fullstack", "data_engineering"),
    "cybersecurity": ("cloud_devops", "software_engineering"),
    "product_business": ("data_engineering", "frontend_fullstack", "data_science_ml"),
    "data_engineering": ("data_science_ml", "software_engineering", "product_business"),
    "cross_domain": ("product_business", "qa_testing"),
}

_DISTANT_FAMILIES: dict[str, tuple[str, ...]] = {
    "data_science_ml": ("cross_domain", "product_business", "frontend_fullstack"),
    "software_engineering": ("cross_domain", "product_business"),
    "frontend_fullstack": ("cross_domain", "cloud_devops", "cybersecurity"),
    "cloud_devops": ("cross_domain", "product_business", "frontend_fullstack"),
    "qa_testing": ("cross_domain", "product_business"),
    "cybersecurity": ("cross_domain", "product_business", "frontend_fullstack"),
    "product_business": ("cloud_devops", "cybersecurity", "cross_domain"),
    "data_engineering": ("cross_domain", "frontend_fullstack"),
    "cross_domain": ("cloud_devops", "data_science_ml", "software_engineering"),
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _text_sha256(text: str) -> str:
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()


def _pair_dedup_hash(resume_text: str, jd_text: str) -> str:
    payload = f"{_normalize_text(resume_text)}||{_normalize_text(jd_text)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _assert_private_path(path: Path) -> None:
    resolved = path.resolve()
    private_root = PRIVATE_BENCHMARK_DIR.resolve()
    if resolved != private_root and not resolved.is_relative_to(private_root):
        raise ValueError(
            "Paths must reside strictly inside data/benchmark/private/ "
            "to keep raw benchmark records gitignored."
        )


def _load_jsonl_lf(path: Path) -> list[dict[str, Any]]:
    _assert_private_path(path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Private pool file not found: {path.name}")
    with path.open("r", encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl_private(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    _assert_private_path(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _pop_unused_from_families(
    buckets: Mapping[str, Sequence[dict[str, Any]]],
    candidate_families: Sequence[str],
    used_hashes: set[str],
    *,
    allow_reuse: bool = False,
) -> dict[str, Any] | None:
    for fam in candidate_families:
        pool = buckets.get(fam, ())
        for item in pool:
            h = str(item["text_sha256"])
            if h not in used_hashes:
                used_hashes.add(h)
                return item
    if allow_reuse:
        for fam in candidate_families:
            pool = buckets.get(fam, ())
            if pool:
                return pool[0]
    return None


def prepare_blind_batch(
    resumes_pool: Sequence[Mapping[str, Any]],
    jds_pool: Sequence[Mapping[str, Any]],
    *,
    jds_per_family: int = 2,
    candidates_per_jd: int = 4,
    seed_pairs: int = 42,
    seed_a: int = 42,
    seed_b: int = 43,
    skill_audit_count: int = 18,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Build blind annotator A/B packets, private provenance map, and skill-audit subset."""
    if jds_per_family <= 0 or candidates_per_jd < 2:
        raise ValueError("jds_per_family must be > 0 and candidates_per_jd must be >= 2.")
    if seed_a == seed_b:
        raise ValueError("seed_a and seed_b should differ to provide independent shuffled orders.")

    res_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in resumes_pool:
        item = dict(row)
        item.setdefault("text_sha256", _text_sha256(str(item["text"])))
        res_by_fam[str(item["role_family"])].append(item)

    jd_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in jds_pool:
        item = dict(row)
        item.setdefault("text_sha256", _text_sha256(str(item["text"])))
        jd_by_fam[str(item["role_family"])].append(item)

    rng = random.Random(seed_pairs)
    for fam in sorted(res_by_fam):
        res_by_fam[fam].sort(key=lambda x: str(x["text_sha256"]))
        rng.shuffle(res_by_fam[fam])
    for fam in sorted(jd_by_fam):
        jd_by_fam[fam].sort(key=lambda x: str(x["text_sha256"]))
        rng.shuffle(jd_by_fam[fam])

    selected_jds: list[dict[str, Any]] = []
    skipped_families: dict[str, str] = {}
    for fam in sorted(jd_by_fam):
        avail_jds = jd_by_fam[fam]
        avail_res = res_by_fam.get(fam, [])
        if len(avail_jds) < jds_per_family:
            skipped_families[fam] = f"insufficient_jds ({len(avail_jds)} < {jds_per_family})"
            continue
        if len(avail_res) < jds_per_family:
            skipped_families[fam] = f"insufficient_same_family_cvs ({len(avail_res)} < {jds_per_family})"
            continue
        selected_jds.extend(avail_jds[:jds_per_family])

    if not selected_jds:
        raise ValueError("No eligible role families with sufficient JDs and CVs.")

    all_families = sorted(res_by_fam.keys())
    used_res_hashes: set[str] = set()
    seen_pair_hashes: set[str] = set()
    blind_pairs: list[dict[str, Any]] = []
    provenance_map: dict[str, dict[str, Any]] = {}
    res_id_map: dict[str, str] = {}
    jd_id_map: dict[str, str] = {}
    pair_family_counts: Counter[str] = Counter()
    pair_bucket_counts: Counter[str] = Counter()

    pair_counter = 1
    for jd in selected_jds:
        jd_fam = str(jd["role_family"])
        jd_hash = str(jd["text_sha256"])
        jd_id = jd_id_map.setdefault(jd_hash, f"DW-JD-{len(jd_id_map) + 1:03d}")
        jd_text = str(jd["text"])

        # Desired slot composition per JD: 2 same-family, 1 adjacent, rest distant/cross-domain.
        same_target = min(2, max(1, candidates_per_jd - 2))
        adj_target = 1 if candidates_per_jd >= 3 else 0
        dist_target = max(0, candidates_per_jd - same_target - adj_target)

        slot_specs: list[tuple[str, tuple[str, ...]]] = []
        for _ in range(same_target):
            slot_specs.append(("same_family", (jd_fam,)))
        adj_fams = tuple(f for f in _ADJACENT_FAMILIES.get(jd_fam, ()) if f != jd_fam)
        for _ in range(adj_target):
            slot_specs.append(("adjacent_family", adj_fams))
        dist_fams = tuple(f for f in _DISTANT_FAMILIES.get(jd_fam, ()) if f != jd_fam)
        fallback_fams = tuple(f for f in all_families if f != jd_fam)
        for _ in range(dist_target):
            slot_specs.append(("distant_or_cross_domain", (*dist_fams, *fallback_fams)))

        jd_pair_res_hashes: set[str] = set()
        for bucket_label, fam_order in slot_specs:
            chosen = _pop_unused_from_families(
                res_by_fam,
                (*fam_order, *fallback_fams, jd_fam),
                used_res_hashes,
                allow_reuse=False,
            )
            if chosen is None:
                # Fallback only if global unique CV pool is exhausted; never duplicate within a JD.
                candidate_list = [
                    item
                    for fam in (*fam_order, *fallback_fams, jd_fam)
                    for item in res_by_fam.get(fam, ())
                    if str(item["text_sha256"]) not in jd_pair_res_hashes
                ]
                chosen = candidate_list[0] if candidate_list else None
            if chosen is None:
                continue

            res_hash = str(chosen["text_sha256"])
            res_text = str(chosen["text"])
            dedup = _pair_dedup_hash(res_text, jd_text)
            if dedup in seen_pair_hashes:
                continue

            seen_pair_hashes.add(dedup)
            jd_pair_res_hashes.add(res_hash)
            res_id = res_id_map.setdefault(res_hash, f"DW-RES-{len(res_id_map) + 1:03d}")
            pair_id = f"RW-{pair_counter:03d}"
            pair_counter += 1

            # Strict blind annotator record: NO scores, NO family, NO source_row_id.
            blind_pairs.append(
                {
                    "pair_id": pair_id,
                    "resume_text": res_text,
                    "jd_text": jd_text,
                    "relevance_grade": None,
                    "annotator_rationale": "",
                }
            )
            provenance_map[pair_id] = {
                "resume_id": res_id,
                "jd_id": jd_id,
                "resume_source_row_id": str(chosen.get("source_row_id", "")),
                "jd_source_row_id": str(jd.get("source_row_id", "")),
                "resume_text_sha256": res_hash,
                "jd_text_sha256": jd_hash,
                "role_family": jd_fam,
                "resume_family_private": str(chosen["role_family"]),
                "pair_bucket": bucket_label,
                "dedup_hash": dedup,
            }
            pair_family_counts[jd_fam] += 1
            pair_bucket_counts[bucket_label] += 1

    # Independently shuffled packets for Annotator A and Annotator B.
    packet_a = list(blind_pairs)
    packet_b = list(blind_pairs)
    random.Random(seed_a).shuffle(packet_a)
    random.Random(seed_b).shuffle(packet_b)

    # Stratified blind skill-audit subset (2/3 CVs, 1/3 JDs when available).
    skill_audit_rows: list[dict[str, Any]] = []
    if skill_audit_count > 0:
        sa_counter = 1
        target_jds = min(len(selected_jds), max(1, skill_audit_count // 3))
        target_res = max(0, skill_audit_count - target_jds)

        seen_sa_hashes: set[str] = set()
        for jd in selected_jds[:target_jds]:
            h = str(jd["text_sha256"])
            if h in seen_sa_hashes:
                continue
            seen_sa_hashes.add(h)
            skill_audit_rows.append(
                {
                    "item_id": f"SA-{sa_counter:03d}",
                    "doc_type": "jd",
                    "text": str(jd["text"]),
                    "expected_skills": [],
                    "expected_years": None,
                    "notes": "",
                }
            )
            sa_counter += 1

        # Round-robin unique CVs across selected families for balanced skill coverage.
        res_candidates_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for meta in provenance_map.values():
            rh = meta["resume_text_sha256"]
            if rh in seen_sa_hashes:
                continue
            for row in resumes_pool:
                if _text_sha256(str(row["text"])) == rh:
                    res_candidates_by_fam[str(row["role_family"])].append(dict(row))
                    break
        fam_keys = sorted(res_candidates_by_fam.keys())
        idx_cursor = 0
        while len(skill_audit_rows) < (target_jds + target_res) and fam_keys:
            fam = fam_keys[idx_cursor % len(fam_keys)]
            pool = res_candidates_by_fam[fam]
            picked = None
            while pool:
                cand = pool.pop(0)
                ch = _text_sha256(str(cand["text"]))
                if ch not in seen_sa_hashes:
                    seen_sa_hashes.add(ch)
                    picked = cand
                    break
            if picked is not None:
                skill_audit_rows.append(
                    {
                        "item_id": f"SA-{sa_counter:03d}",
                        "doc_type": "resume",
                        "text": str(picked["text"]),
                        "expected_skills": [],
                        "expected_years": None,
                        "notes": "",
                    }
                )
                sa_counter += 1
            else:
                fam_keys.remove(fam)
                continue
            idx_cursor += 1

    provenance_doc = {
        "schema_version": "1.0.0",
        "integrity_disclosure": OPTION_B_DISCLOSURE,
        "seed_pairs": seed_pairs,
        "seed_a": seed_a,
        "seed_b": seed_b,
        "blind_packet_keys": list(blind_pairs[0].keys()) if blind_pairs else [],
        "pair_count": len(blind_pairs),
        "unique_resumes": len(res_id_map),
        "unique_jds": len(jd_id_map),
        "pairs": provenance_map,
    }
    summary = {
        "pair_count": len(blind_pairs),
        "unique_resumes": len(res_id_map),
        "unique_jds": len(jd_id_map),
        "resumes_reused_across_jds": len(blind_pairs) - len(res_id_map),
        "pair_family_counts": {k: int(pair_family_counts[k]) for k in sorted(pair_family_counts)},
        "pair_bucket_counts": {k: int(pair_bucket_counts[k]) for k in sorted(pair_bucket_counts)},
        "skipped_families": skipped_families,
        "skill_audit_count": len(skill_audit_rows),
        "blind_no_model_scores": True,
        "blind_no_role_family_labels": True,
    }
    return packet_a, packet_b, provenance_doc, skill_audit_rows, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build blind A/B annotation packets strictly inside data/benchmark/private/."
    )
    parser.add_argument("--resumes-pool", type=Path, default=DEFAULT_RESUMES_POOL)
    parser.add_argument("--jds-pool", type=Path, default=DEFAULT_JDS_POOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--jds-per-family", type=int, default=2)
    parser.add_argument("--candidates-per-jd", type=int, default=4)
    parser.add_argument("--skill-audit-count", type=int, default=18)
    parser.add_argument("--seed-pairs", type=int, default=42)
    parser.add_argument("--seed-a", type=int, default=42)
    parser.add_argument("--seed-b", type=int, default=43)
    parser.add_argument("--dry-run", action="store_true", help="Print aggregate counts only.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _assert_private_path(args.resumes_pool)
    _assert_private_path(args.jds_pool)
    _assert_private_path(args.output_dir)

    res_rows = _load_jsonl_lf(args.resumes_pool)
    jd_rows = _load_jsonl_lf(args.jds_pool)
    packet_a, packet_b, prov_doc, sa_rows, summary = prepare_blind_batch(
        res_rows,
        jd_rows,
        jds_per_family=args.jds_per_family,
        candidates_per_jd=args.candidates_per_jd,
        seed_pairs=args.seed_pairs,
        seed_a=args.seed_a,
        seed_b=args.seed_b,
        skill_audit_count=args.skill_audit_count,
    )

    if not args.dry_run:
        _write_jsonl_private(packet_a, args.output_dir / "annotator_a_blind.jsonl")
        _write_jsonl_private(packet_b, args.output_dir / "annotator_b_blind.jsonl")
        _write_jsonl_private(sa_rows, args.output_dir / "skill_audit_blind.jsonl")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "pair_provenance_map.json").write_text(
            json.dumps(prov_doc, indent=2) + "\n",
            encoding="utf-8",
        )

    print(json.dumps({"dry_run": bool(args.dry_run), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
