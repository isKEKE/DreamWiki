#!/usr/bin/env python3
"""Pre-merge 0-LLM verification gates for Deep Dream Surgeon (Gate 1 + Gate 2).

Gate 1 — Structure, Blast-Radius & Hard-Fact Conservation (`run_structure_and_fact_gate`):
  - Zero broken `[[wikilink]]` targets across modified cards and `index.md`
  - `index.md` line count <= max_l0_lines (default 135) & zero newly unregistered active L1 cards
  - Bidirectional `supersedes` <-> `superseded_by` consistency
  - Zero unauthorized edits under `wiki/profile/*`
  - Blast-radius circuit breaker: modified/deleted L1 cards <= max_blast_ratio (default 15%)
  - Hard-fact anchor conservation across modified/merged/split cards (paths, inline commands,
    ports/URLs, numeric metrics/versions, negative red-lines) unless explicitly justified in
    `gc-manifest.json -> dropped_facts`.

Gate 2 — Shadow Dual-Index A/B Recall Regression Diff (`run_shadow_recall_diff`):
  - Loads before/after repo snapshots into two isolated temporary `MemoryIndex` instances
    sharing the exact same `EmbeddingProvider`.
  - Executes sanitized real historical queries (`golden_queries.json`, extractable via
    `extract_golden_queries_from_transcripts`) on both indexes and raises a red-light block
    if previously hitting cards drop out of top-k or lose > `max_score_drop` (default 0.12)
    without being superseded/merged into a canonical target that still hits.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO_ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from embeddings import EmbeddingProvider  # noqa: E402
from indexer import (  # noqa: E402
    FRONTMATTER_RE,
    WIKILINK_RE,
    MemoryIndex,
    redact_text,
    strip_frontmatter,
)

# ---------------- Hard-Fact Anchor Extraction ----------------

_INLINE_CODE_RE = re.compile(r"`([^`\n]{4,140})`")
_URL_OR_HOSTPORT_RE = re.compile(
    r"(?:https?|ssh|ws|wss)://[^\s`\"'<>)]+|\b(?:\d{1,3}\.){3}\d{1,3}:\d{2,5}\b|\bport\s+\d{2,5}\b|:\d{4,5}\b",
    re.IGNORECASE,
)
_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\][\w.\-/\\]+|(?<![\w.])(?:/[\w.\-]+){2,}|~\/[\w.\-/]+|\b(?:server|client|surgeon|eval|wiki|episodes|\.memory|\.sdd)/[\w.\-/]+)",
)
_VERSION_OR_METRIC_RE = re.compile(
    r"\bv\d+\.\d+(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:ms|s|sec|min|h|d|days?|gb|mb|kb|hz|khz|%|天|小时|分钟|行|张|次|个)\b",
    re.IGNORECASE,
)
_REDLINE_TRIGGER_RE = re.compile(
    r"(?:\b(?:NEVER|MUST\s+NOT|DO\s+NOT|PROHIBITED|FORBIDDEN)\b|严禁|禁止|绝不|切勿|不能)",
    re.IGNORECASE,
)
_CODE_SPAN_OR_FENCE_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")


def _norm_anchor(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).strip(".,;:!?()[]'\"`").lower()


def extract_hard_fact_anchors(markdown_text: str) -> Dict[str, Set[str]]:
    """Extract deterministic high-signal hard facts from card body (excluding frontmatter)."""
    body = strip_frontmatter(markdown_text or "")
    anchors: Dict[str, Set[str]] = {
        "commands": set(),
        "urls_ports": set(),
        "paths": set(),
        "metrics_versions": set(),
        "redlines": set(),
    }

    for m in _INLINE_CODE_RE.findall(body):
        val = _norm_anchor(m)
        if len(val) >= 4 and any(ch.isalnum() for ch in val) and not val.startswith("[["):
            anchors["commands"].add(val)

    for m in _URL_OR_HOSTPORT_RE.findall(body):
        val = _norm_anchor(m)
        if val:
            anchors["urls_ports"].add(val)

    for m in _PATH_RE.findall(body):
        val = _norm_anchor(m.replace("\\", "/"))
        if len(val) >= 5:
            anchors["paths"].add(val)

    for m in _VERSION_OR_METRIC_RE.findall(body):
        val = _norm_anchor(m)
        if val:
            anchors["metrics_versions"].add(val)

    for line in body.splitlines():
        clean_ln = line.strip()
        if not clean_ln:
            continue
        if _REDLINE_TRIGGER_RE.search(clean_ln):
            # Split into compact clauses so edits to unrelated parts of a paragraph don't mask redlines
            for clause in re.split(r"[。；;!?\n]+", clean_ln):
                c = clause.strip(" -*#>\t")
                if _REDLINE_TRIGGER_RE.search(c) and len(c) >= 6:
                    anchors["redlines"].add(_norm_anchor(c)[:100])

    return anchors


def flatten_anchors(anchor_dict: Dict[str, Set[str]]) -> Set[str]:
    out: Set[str] = set()
    for cat, vals in anchor_dict.items():
        for v in vals:
            out.add(f"{cat}:{v}")
    return out


# ---------------- Repo Snapshot Reader ----------------


def _load_repo_cards(repo_dir: Path) -> Dict[str, Dict[str, Any]]:
    cards: Dict[str, Dict[str, Any]] = {}
    for folder in ("wiki", "episodes"):
        base = repo_dir / folder
        if not base.exists():
            continue
        for md in sorted(base.rglob("*.md")):
            rel = md.relative_to(repo_dir).as_posix()
            raw = md.read_text(encoding="utf-8", errors="replace")
            meta: Dict[str, Any] = {}
            m = FRONTMATTER_RE.match(raw)
            if m:
                try:
                    parsed = yaml.safe_load(m.group(1))
                    if isinstance(parsed, dict):
                        meta = parsed
                except Exception:
                    pass
            slug = md.stem.lower()
            parts = rel.split("/")
            category = parts[1] if len(parts) >= 3 and parts[0] == "wiki" else ("episodes" if parts[0] == "episodes" else "misc")
            cards[slug] = {
                "slug": slug,
                "path": rel,
                "category": category,
                "raw": raw,
                "body": strip_frontmatter(raw),
                "meta": meta,
                "status": str(meta.get("status") or "active").strip().lower(),
                "superseded_by": str(meta.get("superseded_by") or "").strip().lower() or None,
                "relations": meta.get("relations") or [],
            }
    return cards


def _extract_l0_links(repo_dir: Path) -> Tuple[int, Set[str]]:
    idx_file = repo_dir / "index.md"
    if not idx_file.is_file():
        return 0, set()
    text = idx_file.read_text(encoding="utf-8", errors="replace")
    clean_text = _CODE_SPAN_OR_FENCE_RE.sub("", text)
    links = {Path(m.strip()).stem.lower() for m in WIKILINK_RE.findall(clean_text) if m.strip()}
    return len(text.splitlines()), links


# ---------------- Gate 1: Structure & Hard-Fact Conservation ----------------


def _is_anchor_justified(anchor_key: str, dropped_facts: Sequence[Dict[str, Any]]) -> bool:
    """Return True if an anchor (`cat:val`) is explicitly justified in gc-manifest.json dropped_facts."""
    _, _, val = anchor_key.partition(":")
    norm_val = _norm_anchor(val)
    for item in dropped_facts or []:
        if not isinstance(item, dict):
            continue
        reason = str(item.get("reason") or "").strip()
        declared = _norm_anchor(str(item.get("anchor") or ""))
        if not reason or not declared:
            continue
        if declared == norm_val or declared in norm_val or norm_val in declared:
            return True
    return False


def _anchor_present_in_text(anchor_key: str, combined_after_text_lower: str, after_flat_anchors: Set[str]) -> bool:
    if anchor_key in after_flat_anchors:
        return True
    cat, _, val = anchor_key.partition(":")
    if not val:
        return True
    if cat == "redlines":
        # Check if core keywords of the redline clause survived even if slightly rephrased
        tokens = [t for t in re.findall(r"[a-z0-9_./:-]{3,}|[\u4e00-\u9fff]{2,}", val) if len(t) >= 2]
        if not tokens:
            return False
        hit_ratio = sum(1 for t in tokens if t in combined_after_text_lower) / len(tokens)
        return hit_ratio >= 0.75
    return val in combined_after_text_lower


def run_structure_and_fact_gate(
    before_repo_dir: Path,
    after_repo_dir: Path,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    max_blast_ratio: float = 0.15,
    max_l0_lines: int = 135,
    allow_profile_edits: bool = False,
    max_new_inspire_edges: Optional[int] = None,
) -> Dict[str, Any]:
    """Gate 1: Verify structural invariants, blast-radius cap, profile isolation, REM inspire cap, and hard-fact conservation."""
    before_cards = _load_repo_cards(before_repo_dir)
    after_cards = _load_repo_cards(after_repo_dir)
    man = manifest if isinstance(manifest, dict) else {}
    dropped_facts = man.get("dropped_facts") if isinstance(man.get("dropped_facts"), list) else []
    if max_new_inspire_edges is None:
        try:
            eff_max_inspires = max(0, int(os.environ.get("SURGEON_MAX_REM_INSPIRE_EDGES", "3")))
        except ValueError:
            eff_max_inspires = 3
    else:
        eff_max_inspires = max(0, int(max_new_inspire_edges))

    before_l1 = {
        s: c
        for s, c in before_cards.items()
        if c["category"] != "episodes" and c["status"] != "abandoned" and not c["superseded_by"]
    }
    after_l1_active = {
        s: c
        for s, c in after_cards.items()
        if c["category"] != "episodes" and c["status"] != "abandoned" and not c["superseded_by"]
    }

    # Identify all modified, added, or deleted L1 cards
    all_l1_slugs = sorted(
        {s for s, c in before_cards.items() if c["category"] != "episodes"}
        | {s for s, c in after_cards.items() if c["category"] != "episodes"}
    )
    modified_l1: List[str] = []
    added_l1: List[str] = []
    deleted_l1: List[str] = []
    profile_violations: List[str] = []

    for slug in all_l1_slugs:
        b = before_cards.get(slug)
        a = after_cards.get(slug)
        if b is None and a is not None:
            added_l1.append(slug)
            if a["category"] == "profile" and not allow_profile_edits:
                profile_violations.append(a["path"])
        elif b is not None and a is None:
            deleted_l1.append(slug)
            if b["category"] == "profile" and not allow_profile_edits:
                profile_violations.append(b["path"])
        elif b is not None and a is not None and b["raw"] != a["raw"]:
            modified_l1.append(slug)
            if (b["category"] == "profile" or a["category"] == "profile") and not allow_profile_edits:
                profile_violations.append(a["path"])

    touched_existing_l1 = sorted(set(modified_l1) | set(deleted_l1))
    blast_denom = max(1, len(before_l1))
    blast_ratio = round(len(touched_existing_l1) / blast_denom, 4)

    violations: List[Dict[str, Any]] = []

    # 1. Profile strict isolation check
    if profile_violations:
        violations.append(
            {
                "rule": "profile_isolation",
                "message": f"Unauthorized modification under wiki/profile/*: {profile_violations}",
                "items": profile_violations,
            }
        )

    # 2. Blast-radius circuit breaker
    if blast_ratio > max_blast_ratio:
        violations.append(
            {
                "rule": "blast_radius_exceeded",
                "message": f"Modified/deleted L1 ratio {blast_ratio:.1%} exceeds limit {max_blast_ratio:.1%} ({len(touched_existing_l1)}/{blast_denom})",
                "ratio": blast_ratio,
                "limit": max_blast_ratio,
                "touched_l1": touched_existing_l1,
            }
        )

    # 3. L0 line budget & newly introduced dangling/unregistered links
    _, before_l0_links = _extract_l0_links(before_repo_dir)
    after_l0_lines, after_l0_links = _extract_l0_links(after_repo_dir)
    if after_l0_lines > max_l0_lines:
        violations.append(
            {
                "rule": "l0_line_budget",
                "message": f"index.md has {after_l0_lines} lines (limit {max_l0_lines})",
                "lines": after_l0_lines,
            }
        )
    dangling_l0 = sorted(s for s in after_l0_links if s not in after_cards)
    if dangling_l0:
        violations.append(
            {
                "rule": "dangling_l0_links",
                "message": f"index.md contains dangling wikilinks: {dangling_l0}",
                "items": dangling_l0,
            }
        )
    before_unreg = {s for s in before_l1 if s not in before_l0_links}
    after_unreg = {s for s in after_l1_active if s not in after_l0_links}
    newly_unregistered = sorted(after_unreg - before_unreg)
    if newly_unregistered:
        violations.append(
            {
                "rule": "unregistered_active_l1",
                "message": f"Active L1 cards missing from index.md: {newly_unregistered}",
                "items": newly_unregistered,
            }
        )

    # 4. Zero broken wikilinks in modified/added cards
    valid_after_slugs = set(after_cards.keys())
    broken_links: List[Dict[str, str]] = []
    for slug in sorted(set(modified_l1) | set(added_l1)):
        card = after_cards.get(slug)
        if not card:
            continue
        segments = _CODE_SPAN_OR_FENCE_RE.split(card["body"])
        for idx, seg in enumerate(segments):
            if idx % 2 == 1:
                continue
            for raw_t in WIKILINK_RE.findall(seg):
                tgt = Path(raw_t.strip()).stem.lower()
                if tgt and tgt != slug and tgt not in valid_after_slugs:
                    broken_links.append({"source": slug, "target": tgt})
    if broken_links:
        violations.append(
            {
                "rule": "broken_wikilinks",
                "message": f"Broken [[wikilinks]] introduced in modified/added cards: {broken_links[:10]}",
                "items": broken_links,
            }
        )

    # 5. Bidirectional supersedes consistency on touched cards
    supersedes_mismatches: List[Dict[str, str]] = []
    for slug in sorted(set(modified_l1) | set(added_l1)):
        card = after_cards.get(slug)
        if not card:
            continue
        for rel in card.get("relations") or []:
            if isinstance(rel, dict) and str(rel.get("type") or "").strip().lower() == "supersedes":
                tgt = str(rel.get("to") or "").strip().lower()
                if tgt in after_cards:
                    tgt_card = after_cards[tgt]
                    if tgt_card.get("superseded_by") != slug and tgt_card.get("status") != "abandoned":
                        supersedes_mismatches.append({"source": slug, "target": tgt})
    if supersedes_mismatches:
        violations.append(
            {
                "rule": "bidirectional_supersedes",
                "message": f"Supersedes edge missing reverse superseded_by on target: {supersedes_mismatches}",
                "items": supersedes_mismatches,
            }
        )

    # 6. Hard-fact anchor conservation across all affected cards (supports merge/split pools)
    affected_before_slugs = sorted(set(modified_l1) | set(deleted_l1))
    affected_after_slugs = sorted(set(modified_l1) | set(added_l1))

    # Build combined after-pool of active touched/added cards (plus canonical targets referenced by superseded_by)
    pool_after_slugs: Set[str] = set(affected_after_slugs)
    for slug in affected_before_slugs:
        ac = after_cards.get(slug)
        if ac and ac.get("superseded_by") and ac["superseded_by"] in after_cards:
            pool_after_slugs.add(ac["superseded_by"])
    for op in man.get("operations") or []:
        if isinstance(op, dict):
            canon = str(op.get("canonical") or "").strip().lower()
            if canon and canon in after_cards:
                pool_after_slugs.add(canon)
            for t in op.get("targets") or []:
                ts = str(t).strip().lower()
                if ts in after_cards:
                    pool_after_slugs.add(ts)

    after_anchors_union: Set[str] = set()
    after_bodies_lower_parts: List[str] = []
    for slug in sorted(pool_after_slugs):
        ac = after_cards.get(slug)
        if not ac:
            continue
        after_anchors_union |= flatten_anchors(extract_hard_fact_anchors(ac["raw"]))
        after_bodies_lower_parts.append(ac["body"].lower())
    combined_after_lower = "\n".join(after_bodies_lower_parts)

    dropped_unaccounted: List[Dict[str, str]] = []
    justified_drops: List[Dict[str, str]] = []
    for slug in affected_before_slugs:
        bc = before_cards.get(slug)
        if not bc:
            continue
        before_anchors = flatten_anchors(extract_hard_fact_anchors(bc["raw"]))
        for anc in sorted(before_anchors):
            if _anchor_present_in_text(anc, combined_after_lower, after_anchors_union):
                continue
            if _is_anchor_justified(anc, dropped_facts):
                justified_drops.append({"slug": slug, "anchor": anc})
            else:
                dropped_unaccounted.append({"slug": slug, "anchor": anc})

    if dropped_unaccounted:
        violations.append(
            {
                "rule": "dropped_hard_facts",
                "message": f"{len(dropped_unaccounted)} hard fact anchor(s) dropped without manifest justification",
                "items": dropped_unaccounted[:30],
            }
        )

    # 7. REM cross-domain inspires edge cap (<= eff_max_inspires) & cross_pollination_sparks schema check
    def _extract_inspire_edges(cards_map: Dict[str, Dict[str, Any]]) -> Set[Tuple[str, str]]:
        edges: Set[Tuple[str, str]] = set()
        for src_slug, c in cards_map.items():
            for rel in c.get("relations") or []:
                if isinstance(rel, dict) and str(rel.get("type") or "").strip().lower() == "inspires":
                    tgt = str(rel.get("to") or "").strip().lower()
                    if tgt and tgt != src_slug:
                        edges.add((src_slug, tgt))
        return edges

    before_inspires = _extract_inspire_edges(before_cards)
    after_inspires = _extract_inspire_edges(after_cards)
    new_inspire_edges = sorted(after_inspires - before_inspires)
    if len(new_inspire_edges) > eff_max_inspires:
        violations.append(
            {
                "rule": "rem_inspire_edge_cap_exceeded",
                "message": f"Added {len(new_inspire_edges)} new `inspires` edges (limit {eff_max_inspires})",
                "limit": eff_max_inspires,
                "items": [{"source": s, "target": t} for s, t in new_inspire_edges],
            }
        )

    raw_sparks = man.get("cross_pollination_sparks")
    spark_errors: List[str] = []
    valid_sparks_count = 0
    if raw_sparks is not None:
        if not isinstance(raw_sparks, list):
            spark_errors.append("cross_pollination_sparks must be a list")
        else:
            for idx_s, sp in enumerate(raw_sparks):
                if not isinstance(sp, dict):
                    spark_errors.append(f"spark[{idx_s}] must be an object")
                    continue
                if not str(sp.get("insight") or "").strip():
                    spark_errors.append(f"spark[{idx_s}] missing non-empty insight")
                    continue
                for sk in ("source_slug", "target_slug"):
                    sv = str(sp.get(sk) or "").strip().lower()
                    if sv and sv not in after_cards:
                        spark_errors.append(f"spark[{idx_s}] references unknown {sk}: {sv}")
                valid_sparks_count += 1
    if spark_errors:
        violations.append(
            {
                "rule": "invalid_cross_pollination_sparks",
                "message": "; ".join(spark_errors[:10]),
                "items": spark_errors[:10],
            }
        )

    passed = len(violations) == 0
    return {
        "gate": "gate1_structure_and_hard_facts",
        "passed": passed,
        "blast_ratio": blast_ratio,
        "max_blast_ratio": max_blast_ratio,
        "before_l1_count": len(before_l1),
        "after_l1_count": len(after_l1_active),
        "modified_l1": modified_l1,
        "added_l1": added_l1,
        "deleted_l1": deleted_l1,
        "l0_line_count": after_l0_lines,
        "new_inspire_edges": [{"source": s, "target": t} for s, t in new_inspire_edges],
        "max_new_inspire_edges": eff_max_inspires,
        "cross_pollination_sparks_count": valid_sparks_count,
        "justified_dropped_facts": justified_drops,
        "dropped_unaccounted_facts": dropped_unaccounted,
        "violations": violations,
    }


# ---------------- Golden Query Extraction (Sanitized, Last N Days) ----------------


def extract_golden_queries_from_transcripts(
    brain_dir: Path,
    *,
    days: int = 7,
    max_queries: int = 40,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract sanitized real historical queries from local AGY transcripts for Gate 2."""
    cutoff = datetime.datetime.now() - datetime.timedelta(days=max(1, int(days)))
    candidates: List[Path] = []
    if brain_dir.exists():
        candidates.extend(sorted(brain_dir.glob("*/.system_generated/logs/transcript.jsonl")))
        if not candidates:
            candidates.extend(sorted(brain_dir.glob("*.jsonl")))

    seen_norm: Set[str] = set()
    queries: List[Dict[str, Any]] = []

    for path in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime)
        except OSError:
            continue
        if mtime < cutoff:
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue

        last_user_prompt = ""
        for raw_ln in lines:
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                obj = json.loads(raw_ln)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            step_type = str(obj.get("type") or obj.get("step_type") or "").upper()
            content = str(obj.get("content") or obj.get("text") or obj.get("message") or "").strip()

            if step_type in ("USER_INPUT", "USER_MESSAGE") and content:
                # Sanitize prompt: remove secrets, strip multiline code blocks, cap length
                clean = redact_text(re.sub(r"```[\s\S]*?```", " ", content))
                clean = re.sub(r"\s+", " ", clean).strip()
                if len(clean) >= 12 and not clean.lower().startswith(("approved ", "ok", "yes", "continue")):
                    last_user_prompt = clean[:160]
            elif "[MemPtr]" in content or "[Personal Memory Recall" in content:
                if not last_user_prompt:
                    continue
                norm = last_user_prompt.lower()
                if norm in seen_norm:
                    continue
                seen_norm.add(norm)
                expected = sorted({m.strip().lower() for m in WIKILINK_RE.findall(content) if m.strip()})
                queries.append(
                    {
                        "id": f"q{len(queries) + 1:02d}",
                        "query": last_user_prompt,
                        "expected_slugs": expected,
                    }
                )
                if len(queries) >= max_queries:
                    break
        if len(queries) >= max_queries:
            break

    payload = {
        "schema_version": "dreamwiki.golden_queries.v1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "window_days": days,
        "count": len(queries),
        "queries": queries,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# ---------------- Gate 2: Shadow Dual-Index A/B Recall Regression Diff ----------------


def _build_canonical_map(after_cards: Dict[str, Dict[str, Any]], manifest: Optional[Dict[str, Any]]) -> Dict[str, Set[str]]:
    """Map an old slug to acceptable post-surgery target slug(s) (itself, superseded_by, or split siblings)."""
    mapping: Dict[str, Set[str]] = {}
    for slug, card in after_cards.items():
        mapping.setdefault(slug, set()).add(slug)
        sup = card.get("superseded_by")
        if sup:
            mapping[slug].add(sup)
    if isinstance(manifest, dict):
        for op in manifest.get("operations") or []:
            if not isinstance(op, dict):
                continue
            canon = str(op.get("canonical") or "").strip().lower()
            targets = [str(t).strip().lower() for t in (op.get("targets") or []) if str(t).strip()]
            for t in targets:
                mapping.setdefault(t, set()).add(t)
                if canon:
                    mapping[t].add(canon)
                for other in targets:
                    if op.get("op") in ("split", "merge"):
                        mapping[t].add(other)
    return mapping


def run_shadow_recall_diff(
    before_repo_dir: Path,
    after_repo_dir: Path,
    golden_queries: Sequence[Dict[str, Any]],
    *,
    embed_provider: Optional[EmbeddingProvider] = None,
    manifest: Optional[Dict[str, Any]] = None,
    top_k: int = 5,
    min_score: float = 0.35,
    hit_threshold: float = 0.45,
    retired_strong_threshold: float = 0.62,
    max_score_drop: float = 0.12,
    max_allowed_regressions: int = 0,
) -> Dict[str, Any]:
    """Gate 2: Run A/B /recall on shadow before/after MemoryIndex instances and flag recall regressions."""
    after_cards = _load_repo_cards(after_repo_dir)
    canon_map = _build_canonical_map(after_cards, manifest)

    prev_l3_env = os.environ.get("L3_RAW_ENABLED")
    os.environ["L3_RAW_ENABLED"] = "false"
    try:
        with tempfile.TemporaryDirectory(prefix="dreamwiki_gate2_", ignore_cleanup_errors=True) as td:
            tmp = Path(td)
            b_idx = MemoryIndex(
                before_repo_dir,
                tmp / "before_idx",
                tmp / "models",
                "shadow-gate2",
                embed_provider=embed_provider,
            )
            a_idx = MemoryIndex(
                after_repo_dir,
                tmp / "after_idx",
                tmp / "models",
                "shadow-gate2",
                embed_provider=embed_provider,
            )
            if embed_provider is not None:
                b_idx.rebuild(with_embeddings=True)
                a_idx.rebuild(with_embeddings=True)

            rows: List[Dict[str, Any]] = []
            regressions: List[Dict[str, Any]] = []
            gains: List[Dict[str, Any]] = []
            deltas: List[float] = []

            for idx_num, item in enumerate(golden_queries or [], start=1):
                q_text = str(item.get("query") or "").strip() if isinstance(item, dict) else str(item).strip()
                q_id = str(item.get("id") or f"q{idx_num:02d}") if isinstance(item, dict) else f"q{idx_num:02d}"
                if not q_text:
                    continue

                b_res = b_idx.recall(
                    q_text,
                    top_k=top_k,
                    min_score=min_score,
                    force=True,
                    include_raw="never",
                    recall_format="excerpt",
                    record_telemetry=False,
                )
                a_res = a_idx.recall(
                    q_text,
                    top_k=top_k,
                    min_score=min_score,
                    force=True,
                    include_raw="never",
                    recall_format="excerpt",
                    record_telemetry=False,
                )

                b_l1 = [it for it in b_res.get("items") or [] if it.get("tier") == "L1_card"]
                a_l1 = [it for it in a_res.get("items") or [] if it.get("tier") == "L1_card"]
                b_top = b_l1[0] if b_l1 else None
                a_top = a_l1[0] if a_l1 else None

                b_slug = b_top["slug"] if b_top else None
                b_score = float(b_top["score"]) if b_top else 0.0
                a_slug = a_top["slug"] if a_top else None
                a_score = float(a_top["score"]) if a_top else 0.0

                status = "unchanged"
                reason = ""
                score_delta = round(a_score - b_score, 4)

                if b_slug and b_score >= hit_threshold:
                    acceptable = canon_map.get(b_slug, {b_slug})
                    matched_after = [it for it in a_l1 if it["slug"] in acceptable]
                    expected_set = (
                        {str(s).strip().lower() for s in (item.get("expected_slugs") or []) if str(s).strip()}
                        if isinstance(item, dict)
                        else set()
                    )
                    after_b_card = after_cards.get(b_slug) or {}
                    was_intentionally_retired = bool(
                        after_b_card.get("superseded_by") or after_b_card.get("status") == "abandoned"
                    )
                    if not matched_after:
                        if (
                            was_intentionally_retired
                            and b_score < retired_strong_threshold
                            and b_slug not in expected_set
                        ):
                            status = "retired_weak_noise"
                            reason = f"retired_weak_hit_cleared({b_slug}@{b_score:.2f}<{retired_strong_threshold:.2f})"
                            score_delta = 0.0
                        else:
                            status = "regression"
                            reason = f"target_dropped({b_slug}@{b_score:.2f} missing from after top-{top_k})"
                            score_delta = round(-b_score, 4)
                    else:
                        best_m = max(matched_after, key=lambda x: float(x["score"]))
                        score_delta = round(float(best_m["score"]) - b_score, 4)
                        if score_delta < -max_score_drop:
                            status = "regression"
                            reason = f"score_drop({b_slug}->{best_m['slug']}: {b_score:.2f}->{best_m['score']:.2f}, delta={score_delta:+.2f})"
                        elif score_delta >= 0.05:
                            status = "gain"
                            reason = f"score_improved({score_delta:+.2f})"
                elif a_slug and a_score >= hit_threshold and (not b_slug or b_score < hit_threshold):
                    status = "gain"
                    reason = f"new_hit({a_slug}@{a_score:.2f})"

                deltas.append(score_delta)
                row = {
                    "id": q_id,
                    "before_top": b_slug,
                    "before_score": round(b_score, 3),
                    "after_top": a_slug,
                    "after_score": round(a_score, 3),
                    "score_delta": score_delta,
                    "status": status,
                    "reason": reason,
                }
                rows.append(row)
                if status == "regression":
                    regressions.append(row)
                elif status == "gain":
                    gains.append(row)
            del b_idx, a_idx
            gc.collect()
    finally:
        if prev_l3_env is None:
            os.environ.pop("L3_RAW_ENABLED", None)
        else:
            os.environ["L3_RAW_ENABLED"] = prev_l3_env

    avg_delta = round(sum(deltas) / len(deltas), 4) if deltas else 0.0
    passed = len(regressions) <= max_allowed_regressions
    return {
        "gate": "gate2_shadow_recall_diff",
        "passed": passed,
        "query_count": len(rows),
        "regression_count": len(regressions),
        "gain_count": len(gains),
        "unchanged_count": len(rows) - len(regressions) - len(gains),
        "avg_score_delta": avg_delta,
        "max_score_drop_allowed": max_score_drop,
        "regressions": regressions,
        "gains": gains,
        "rows": rows,
    }


def run_all_gates(
    before_repo_dir: Path,
    after_repo_dir: Path,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    golden_queries: Optional[Sequence[Dict[str, Any]]] = None,
    embed_provider: Optional[EmbeddingProvider] = None,
    max_blast_ratio: float = 0.15,
    max_l0_lines: int = 135,
    max_score_drop: float = 0.12,
) -> Dict[str, Any]:
    """Run Gate 1 and Gate 2 together and produce a consolidated verdict + Markdown review report."""
    g1 = run_structure_and_fact_gate(
        before_repo_dir,
        after_repo_dir,
        manifest=manifest,
        max_blast_ratio=max_blast_ratio,
        max_l0_lines=max_l0_lines,
    )
    g2 = run_shadow_recall_diff(
        before_repo_dir,
        after_repo_dir,
        golden_queries or [],
        embed_provider=embed_provider,
        manifest=manifest,
        max_score_drop=max_score_drop,
    )
    overall_passed = bool(g1["passed"] and g2["passed"])

    md_lines = [
        "# Deep Dream Pre-Merge Verification Report",
        "",
        f"- **Overall Verdict**: `{'PASS' if overall_passed else 'BLOCKED'}`",
        f"- **Gate 1 (Structure & Hard Facts)**: `{'PASS' if g1['passed'] else 'FAIL'}` "
        f"(blast={g1['blast_ratio']:.1%}/{g1['max_blast_ratio']:.0%}, L0={g1['l0_line_count']} lines, "
        f"unaccounted_dropped_facts={len(g1['dropped_unaccounted_facts'])})",
        f"- **Gate 2 (Shadow A/B Recall Diff)**: `{'PASS' if g2['passed'] else 'FAIL'}` "
        f"(queries={g2['query_count']}, regressions={g2['regression_count']}, gains={g2['gain_count']}, "
        f"avg_delta={g2['avg_score_delta']:+.3f})",
        "",
    ]
    if g1["violations"]:
        md_lines.append("## Gate 1 Violations")
        for v in g1["violations"]:
            md_lines.append(f"- `{v['rule']}`: {v['message']}")
        md_lines.append("")
    if g2["regressions"]:
        md_lines.append("## Gate 2 Recall Regressions")
        for r in g2["regressions"]:
            md_lines.append(f"- `{r['id']}`: {r['reason']}")
        md_lines.append("")

    return {
        "schema_version": "dreamwiki.surgeon_gates.v1",
        "passed": overall_passed,
        "gate1": g1,
        "gate2": g2,
        "review_markdown": "\n".join(md_lines),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DreamWiki Deep Dream Gate 1 & Gate 2 Verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-golden", help="Extract sanitized golden queries from local AGY transcripts")
    p_ext.add_argument("--brain-dir", required=True, help="Path to local AGY brain directory")
    p_ext.add_argument("--days", type=int, default=7)
    p_ext.add_argument("--max-queries", type=int, default=40)
    p_ext.add_argument("--out", required=True, help="Output JSON path for golden_queries.json")

    p_ver = sub.add_parser("verify", help="Run Gate 1 + Gate 2 comparing before and after repo snapshots")
    p_ver.add_argument("--before", required=True, help="Path to before-surgery repo snapshot")
    p_ver.add_argument("--after", required=True, help="Path to after-surgery repo snapshot")
    p_ver.add_argument("--manifest", default=None, help="Optional path to gc-manifest.json")
    p_ver.add_argument("--golden", default=None, help="Optional path to golden_queries.json")
    p_ver.add_argument("--max-blast-ratio", type=float, default=0.15)
    p_ver.add_argument("--out", default=None, help="Optional output JSON report path")

    args = parser.parse_args(argv)
    if args.cmd == "extract-golden":
        res = extract_golden_queries_from_transcripts(
            Path(args.brain_dir),
            days=args.days,
            max_queries=args.max_queries,
            output_path=Path(args.out),
        )
        print(json.dumps({"ok": True, "count": res["count"], "out": args.out}, ensure_ascii=False))
        return 0

    if args.cmd == "verify":
        manifest_obj = None
        if args.manifest and Path(args.manifest).is_file():
            manifest_obj = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        golden_list: List[Dict[str, Any]] = []
        if args.golden and Path(args.golden).is_file():
            g_data = json.loads(Path(args.golden).read_text(encoding="utf-8"))
            golden_list = g_data.get("queries") if isinstance(g_data, dict) else (g_data if isinstance(g_data, list) else [])
        rep = run_all_gates(
            Path(args.before),
            Path(args.after),
            manifest=manifest_obj,
            golden_queries=golden_list,
            max_blast_ratio=args.max_blast_ratio,
        )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(rep["review_markdown"])
        return 0 if rep["passed"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
