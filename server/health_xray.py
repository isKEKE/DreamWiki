"""Zero-LLM quantile-adaptive full-brain X-Ray diagnostics and triple-AND Deep Dream trigger gate."""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from indexer import MemoryIndex, WIKILINK_RE, _resolve_as_of_date

_SECTION_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_DECLARED_COUNT_RE = re.compile(r"(?:当前覆盖|覆盖|共|total|covers?)\s*(\d+)\s*(?:张卡片|篇卡片|张|cards?)", re.IGNORECASE)
_CODE_SPAN_OR_FENCE_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(lo, min(hi, float(raw.strip())))
    except ValueError:
        return default


@dataclass
class HealthXRayConfig:
    cooldown_days: int = 3
    min_touched_l1_cards: int = 8
    cosine_quantile: float = 0.98
    cosine_floor_small_n: float = 0.80
    cosine_min_abs: float = 0.65
    length_quantile: float = 0.90
    length_iqr_multiplier: float = 2.0
    length_floor_small_n: int = 2200
    length_min_abs: int = 1200
    cold_age_days: int = 21
    max_l0_lines: int = 135
    max_duplicate_pairs: int = 25
    linked_skew_days: int = 14
    linked_skew_recent_days: int = 7
    linked_skew_min_cosine: float = 0.50
    semantic_gate_enabled: bool = True

    @classmethod
    def from_env(
        cls,
        *,
        cooldown_days: Optional[int] = None,
        min_touched_l1_cards: Optional[int] = None,
    ) -> "HealthXRayConfig":
        sem_raw = os.environ.get("DEEP_DREAM_SEMANTIC_GATE_ENABLED", "true").strip().lower()
        return cls(
            cooldown_days=(
                max(0, int(cooldown_days))
                if cooldown_days is not None
                else _env_int("DEEP_DREAM_COOLDOWN_DAYS", 3, minimum=0)
            ),
            min_touched_l1_cards=(
                max(0, int(min_touched_l1_cards))
                if min_touched_l1_cards is not None
                else _env_int("DEEP_DREAM_MIN_TOUCHED_CARDS", 8, minimum=0)
            ),
            cosine_quantile=_env_float("DEEP_DREAM_COSINE_QUANTILE", 0.98, 0.5, 0.999),
            cosine_floor_small_n=_env_float("DEEP_DREAM_COSINE_FLOOR_SMALL_N", 0.80, 0.4, 0.99),
            cosine_min_abs=_env_float("DEEP_DREAM_COSINE_MIN_ABS", 0.65, 0.3, 0.98),
            length_quantile=_env_float("DEEP_DREAM_LENGTH_QUANTILE", 0.90, 0.5, 0.99),
            length_iqr_multiplier=_env_float("DEEP_DREAM_LENGTH_IQR_MULT", 2.0, 0.5, 5.0),
            length_floor_small_n=_env_int("DEEP_DREAM_LENGTH_FLOOR_SMALL_N", 2200, minimum=400),
            length_min_abs=_env_int("DEEP_DREAM_LENGTH_MIN_ABS", 1200, minimum=400),
            cold_age_days=_env_int("DEEP_DREAM_COLD_AGE_DAYS", 21, minimum=1),
            max_l0_lines=_env_int("DEEP_DREAM_MAX_L0_LINES", 135, minimum=30),
            linked_skew_days=_env_int("XRAY_LINKED_SKEW_DAYS", 14, minimum=1),
            linked_skew_recent_days=_env_int("XRAY_LINKED_SKEW_RECENT_DAYS", 7, minimum=1),
            linked_skew_min_cosine=_env_float("XRAY_LINKED_SKEW_MIN_COSINE", 0.50, 0.0, 0.99),
            semantic_gate_enabled=sem_raw not in ("0", "false", "no", "off"),
        )


def _watermark_path(index_dir: Path) -> Path:
    return Path(index_dir) / "deep_dream_watermark.json"


def load_surgeon_watermark(index_dir: Path) -> Dict[str, Any]:
    path = _watermark_path(index_dir)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "last_surgeon_at": None,
        "last_surgeon_date": None,
        "last_surgeon_commit": "",
        "note": "",
    }


def record_surgeon_watermark(
    index_dir: Path,
    *,
    commit_sha: str = "",
    as_of_date: Optional[datetime.date] = None,
    note: str = "",
) -> Dict[str, Any]:
    resolved_date = _resolve_as_of_date(as_of_date)
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    payload = {
        "last_surgeon_at": now_iso,
        "last_surgeon_date": resolved_date.isoformat(),
        "last_surgeon_commit": str(commit_sha or "").strip(),
        "note": str(note or "").strip()[:300],
    }
    path = _watermark_path(index_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _extract_l1_vectors(index: MemoryIndex, l1_slugs: List[str]) -> Dict[str, np.ndarray]:
    vecs: Dict[str, np.ndarray] = {}
    for slug in l1_slugs:
        chunk_list = index.card_chunk_vecs.get(slug) or []
        chosen: Optional[np.ndarray] = None
        if chunk_list:
            # Section 0 is the card-level overview embedding
            for ch in chunk_list:
                if int(ch.get("section_idx", -1)) == 0 and ch.get("vec") is not None:
                    chosen = np.asarray(ch["vec"], dtype=np.float32)
                    break
            if chosen is None and chunk_list[0].get("vec") is not None:
                chosen = np.asarray(chunk_list[0]["vec"], dtype=np.float32)
        if chosen is None:
            emb_list = index.embeddings.get(slug) or []
            if emb_list:
                chosen = np.asarray(emb_list[0], dtype=np.float32)
        if chosen is None or chosen.ndim != 1 or chosen.size == 0:
            continue
        norm = float(np.linalg.norm(chosen))
        if norm > 1e-8:
            vecs[slug] = chosen / norm
    return vecs


def compute_cosine_outliers(
    l1_vecs: Dict[str, np.ndarray],
    docs: Dict[str, Dict[str, Any]],
    linked_pairs: Set[Tuple[str, str]],
    cfg: HealthXRayConfig,
) -> Dict[str, Any]:
    """Compute pairwise cosine similarities across L1 cards and flag unlinked P98 tail pairs."""
    slugs = sorted(l1_vecs.keys())
    n = len(slugs)
    if n < 2:
        return {
            "card_vector_count": n,
            "pair_count": 0,
            "quantile_mode": "insufficient_vectors",
            "threshold": cfg.cosine_floor_small_n,
            "distribution": {"median": 0.0, "p90": 0.0, "p95": 0.0, "p98": 0.0},
            "excluded_linked_high_sim": 0,
            "candidates": [],
        }

    # Filter to dominant embedding dimension in case of mixed legacy state
    dim_counts: Dict[int, int] = {}
    for s in slugs:
        d = int(l1_vecs[s].shape[0])
        dim_counts[d] = dim_counts.get(d, 0) + 1
    dom_dim = max(dim_counts.items(), key=lambda x: x[1])[0]
    slugs = [s for s in slugs if int(l1_vecs[s].shape[0]) == dom_dim]
    n = len(slugs)
    if n < 2:
        return {
            "card_vector_count": n,
            "pair_count": 0,
            "quantile_mode": "insufficient_vectors",
            "threshold": cfg.cosine_floor_small_n,
            "distribution": {"median": 0.0, "p90": 0.0, "p95": 0.0, "p98": 0.0},
            "excluded_linked_high_sim": 0,
            "candidates": [],
        }

    mat = np.stack([l1_vecs[s] for s in slugs], axis=0).astype(np.float32)
    sim = mat @ mat.T
    iu, ju = np.triu_indices(n, k=1)
    vals = sim[iu, ju]

    med = float(np.quantile(vals, 0.50))
    p90 = float(np.quantile(vals, 0.90))
    p95 = float(np.quantile(vals, 0.95))
    p98 = float(np.quantile(vals, cfg.cosine_quantile))

    if n < 6 or vals.size < 15:
        mode = "small_n_fallback"
        threshold = cfg.cosine_floor_small_n
    else:
        mode = f"quantile_p{int(round(cfg.cosine_quantile * 100))}"
        threshold = max(cfg.cosine_min_abs, p98)

    candidates: List[Dict[str, Any]] = []
    excluded_linked = 0
    hit_indices = np.where(vals >= threshold)[0]
    for idx in hit_indices:
        u = slugs[int(iu[idx])]
        v = slugs[int(ju[idx])]
        score = float(vals[idx])
        if (u, v) in linked_pairs or (v, u) in linked_pairs:
            excluded_linked += 1
            continue
        du = docs.get(u, {})
        dv = docs.get(v, {})
        candidates.append(
            {
                "slug_a": u,
                "title_a": du.get("title", u),
                "category_a": du.get("category", ""),
                "slug_b": v,
                "title_b": dv.get("title", v),
                "category_b": dv.get("category", ""),
                "cosine": round(score, 4),
            }
        )

    candidates.sort(key=lambda x: (-x["cosine"], x["slug_a"], x["slug_b"]))
    return {
        "card_vector_count": n,
        "pair_count": int(vals.size),
        "quantile_mode": mode,
        "threshold": round(float(threshold), 4),
        "distribution": {
            "median": round(med, 4),
            "p90": round(p90, 4),
            "p95": round(p95, 4),
            "p98": round(p98, 4),
        },
        "excluded_linked_high_sim": excluded_linked,
        "candidates": candidates[: cfg.max_duplicate_pairs],
    }


def compute_linked_recency_skew(
    l1_vecs: Dict[str, np.ndarray],
    l1_docs: Dict[str, Dict[str, Any]],
    linked_pairs: Set[Tuple[str, str]],
    cfg: HealthXRayConfig,
    *,
    today: datetime.date,
) -> List[Dict[str, Any]]:
    """Detect already-linked high-similarity card pairs with strong recency skew (fresh <=7d vs stale volatile >=14d)."""

    def _card_age(doc: Dict[str, Any]) -> Optional[int]:
        ref = str(doc.get("verified_at") or doc.get("updated") or "")[:10]
        if not ref:
            return None
        try:
            return max(0, (today - datetime.date.fromisoformat(ref)).days)
        except ValueError:
            return None

    seen: Set[Tuple[str, str]] = set()
    skew_pairs: List[Dict[str, Any]] = []
    for u, v in sorted(linked_pairs):
        if u == v or u not in l1_docs or v not in l1_docs:
            continue
        pair_key = (u, v) if u < v else (v, u)
        if pair_key in seen:
            continue
        seen.add(pair_key)

        du = l1_docs[u]
        dv = l1_docs[v]
        age_u = _card_age(du)
        age_v = _card_age(dv)
        if age_u is None or age_v is None:
            continue

        # Identify (fresh, stale) ordering
        candidates_order = [(u, du, age_u, v, dv, age_v), (v, dv, age_v, u, du, age_u)]
        matched_order = None
        for f_slug, f_doc, f_age, s_slug, s_doc, s_age in candidates_order:
            is_stale_target = (
                s_doc.get("volatility") == "volatile" or s_doc.get("category") == "decisions"
            )
            if f_age <= cfg.linked_skew_recent_days and s_age >= cfg.linked_skew_days and is_stale_target:
                matched_order = (f_slug, f_doc, f_age, s_slug, s_doc, s_age)
                break
        if matched_order is None:
            continue

        f_slug, f_doc, f_age, s_slug, s_doc, s_age = matched_order
        cos_val: Optional[float] = None
        if f_slug in l1_vecs and s_slug in l1_vecs and l1_vecs[f_slug].shape == l1_vecs[s_slug].shape:
            cos_val = float(np.dot(l1_vecs[f_slug], l1_vecs[s_slug]))
            if cos_val < cfg.linked_skew_min_cosine:
                continue

        skew_pairs.append(
            {
                "fresh_slug": f_slug,
                "fresh_title": f_doc.get("title", f_slug),
                "fresh_updated": f_doc.get("updated") or f_doc.get("verified_at") or "",
                "fresh_age_days": f_age,
                "stale_slug": s_slug,
                "stale_title": s_doc.get("title", s_slug),
                "stale_updated": s_doc.get("updated") or s_doc.get("verified_at") or "",
                "stale_age_days": s_age,
                "stale_volatility": s_doc.get("volatility", ""),
                "cosine": round(cos_val, 4) if cos_val is not None else None,
            }
        )

    skew_pairs.sort(key=lambda x: (-(x["stale_age_days"] or 0), -(x["cosine"] or 0.0), x["stale_slug"]))
    return skew_pairs[:25]


def compute_length_outliers(
    l1_docs: Dict[str, Dict[str, Any]],
    cfg: HealthXRayConfig,
) -> Dict[str, Any]:
    """Identify bloated L1 cards using P90 and median + 2*IQR adaptive fencing."""
    if not l1_docs:
        return {
            "card_count": 0,
            "quantile_mode": "empty",
            "threshold_chars": cfg.length_floor_small_n,
            "distribution": {"median": 0, "q25": 0, "q75": 0, "iqr": 0, "p90": 0, "iqr_fence": 0},
            "bloated_cards": [],
        }

    records: List[Tuple[str, int, int, Dict[str, Any]]] = []
    for slug, doc in sorted(l1_docs.items()):
        body = str(doc.get("body") or "")
        char_len = len(body)
        sec_count = sum(1 for ln in body.splitlines() if ln.lstrip().startswith("## "))
        records.append((slug, char_len, sec_count, doc))

    arr = np.array([r[1] for r in records], dtype=np.float32)
    q25, med, q75, p90 = [float(x) for x in np.quantile(arr, [0.25, 0.50, 0.75, cfg.length_quantile])]
    iqr = max(0.0, q75 - q25)
    iqr_fence = med + cfg.length_iqr_multiplier * iqr

    if len(records) < 6:
        mode = "small_n_fallback"
        threshold = float(cfg.length_floor_small_n)
    else:
        mode = "quantile_p90_iqr"
        threshold = max(float(cfg.length_min_abs), max(p90, iqr_fence))

    bloated: List[Dict[str, Any]] = []
    for slug, char_len, sec_count, doc in records:
        if char_len >= threshold:
            bloated.append(
                {
                    "slug": slug,
                    "title": doc.get("title", slug),
                    "path": doc.get("path", ""),
                    "category": doc.get("category", ""),
                    "chars": char_len,
                    "section_count": sec_count,
                    "updated": doc.get("updated", ""),
                }
            )
    bloated.sort(key=lambda x: (-x["chars"], x["slug"]))
    return {
        "card_count": len(records),
        "quantile_mode": mode,
        "threshold_chars": int(round(threshold)),
        "distribution": {
            "median": int(round(med)),
            "q25": int(round(q25)),
            "q75": int(round(q75)),
            "iqr": int(round(iqr)),
            "p90": int(round(p90)),
            "iqr_fence": int(round(iqr_fence)),
        },
        "bloated_cards": bloated,
    }


def _analyze_l0_and_links(
    l0_text: str,
    all_docs: Dict[str, Dict[str, Any]],
    l1_docs: Dict[str, Dict[str, Any]],
    cfg: HealthXRayConfig,
) -> Dict[str, Any]:
    lines = l0_text.splitlines() if l0_text else []
    line_count = len(lines)
    over_line_budget = line_count > cfg.max_l0_lines

    l0_slug_counts: Dict[str, int] = {}
    l0_slug_section: Dict[str, str] = {}
    current_section = "Uncategorized"
    for line in lines:
        hm = _SECTION_HEADING_RE.match(line.strip())
        if hm:
            current_section = hm.group(1).strip()
            continue
        # Ignore documentation placeholders inside inline code spans such as `[[slug]]` or `[[wikilink]]`
        clean_line = _CODE_SPAN_OR_FENCE_RE.sub("", line)
        for raw_target in WIKILINK_RE.findall(clean_line):
            slug = Path(raw_target.strip()).stem.lower()
            if not slug:
                continue
            l0_slug_counts[slug] = l0_slug_counts.get(slug, 0) + 1
            l0_slug_section.setdefault(slug, current_section)

    dangling_l0 = sorted(s for s in l0_slug_counts if s not in all_docs)
    duplicate_l0 = sorted(s for s, cnt in l0_slug_counts.items() if cnt > 1)
    unregistered_l1 = sorted(s for s in l1_docs if s not in l0_slug_counts)

    declared_count: Optional[int] = None
    declared_mismatch = False
    dm = _DECLARED_COUNT_RE.search(l0_text or "")
    if dm:
        try:
            declared_count = int(dm.group(1))
            declared_mismatch = declared_count != len(l0_slug_counts)
        except ValueError:
            declared_count = None

    # Scan card bodies for broken [[wikilinks]] outside code blocks
    valid_all = set(all_docs.keys())
    broken_card_links: List[Dict[str, str]] = []
    for slug, doc in sorted(all_docs.items()):
        body = str(doc.get("body") or "")
        if "[[" not in body:
            continue
        segments = _CODE_SPAN_OR_FENCE_RE.split(body)
        seen_bad: Set[str] = set()
        for idx, seg in enumerate(segments):
            if idx % 2 == 1:
                continue
            for raw_t in WIKILINK_RE.findall(seg):
                tgt = Path(raw_t.strip()).stem.lower()
                if tgt and tgt != slug and tgt not in valid_all and tgt not in seen_bad:
                    seen_bad.add(tgt)
                    broken_card_links.append({"source": slug, "target": tgt, "path": doc.get("path", "")})

    return {
        "line_count": line_count,
        "max_l0_lines": cfg.max_l0_lines,
        "over_line_budget": over_line_budget,
        "registered_slug_count": len(l0_slug_counts),
        "declared_count": declared_count,
        "declared_count_mismatch": declared_mismatch,
        "dangling_l0_links": dangling_l0,
        "duplicate_l0_links": duplicate_l0,
        "unregistered_l1_cards": unregistered_l1,
        "broken_card_wikilinks": broken_card_links[:50],
        "l0_slug_section": l0_slug_section,
    }


def build_section_audit_groups(
    l0_slug_section: Dict[str, str],
    l1_docs: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Group active L1 cards by L0 section (or category) for implicit contradiction sampling."""
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for slug, doc in sorted(l1_docs.items()):
        sec = l0_slug_section.get(slug) or f"category:{doc.get('category', 'misc')}"
        buckets.setdefault(sec, []).append(
            {
                "slug": slug,
                "title": doc.get("title", slug),
                "status": doc.get("status", ""),
                "volatility": doc.get("volatility", ""),
                "verified_at": doc.get("verified_at") or doc.get("updated") or "",
                "updated": doc.get("updated", ""),
                "tags": (doc.get("tags") or [])[:6],
                "snippet": str(doc.get("snippet") or "")[:140],
            }
        )
    groups: List[Dict[str, Any]] = []
    for sec_name, cards in sorted(buckets.items(), key=lambda x: (-len(x[1]), x[0])):
        if len(cards) >= 2:
            groups.append({"section": sec_name, "card_count": len(cards), "cards": cards})
    return groups


def _git_touched_l1_paths(repo_dir: Path, since_commit: str = "", since_date: str = "") -> Optional[Set[str]]:
    if not (Path(repo_dir) / ".git").exists():
        return None
    try:
        if since_commit:
            chk = subprocess.run(
                ["git", "cat-file", "-e", f"{since_commit}^{{commit}}"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if chk.returncode == 0:
                res = subprocess.run(
                    ["git", "diff", "--name-only", f"{since_commit}..HEAD", "--", "wiki/"],
                    cwd=str(repo_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if res.returncode == 0:
                    return {
                        ln.strip().replace("\\", "/")
                        for ln in res.stdout.splitlines()
                        if ln.strip().endswith(".md") and ln.strip().startswith("wiki/")
                    }
        if since_date:
            res = subprocess.run(
                ["git", "log", f"--since={since_date}", "--name-only", "--pretty=format:", "--", "wiki/"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode == 0:
                return {
                    ln.strip().replace("\\", "/")
                    for ln in res.stdout.splitlines()
                    if ln.strip().endswith(".md") and ln.strip().startswith("wiki/")
                }
    except Exception:
        return None
    return None


def evaluate_trigger_gate(
    repo_dir: Path,
    index_dir: Path,
    l1_docs: Dict[str, Dict[str, Any]],
    findings_count: int,
    cfg: HealthXRayConfig,
    *,
    as_of_date: Optional[datetime.date] = None,
    flagged_stale_count: int = 0,
    corrected_buoy_count: int = 0,
    linked_skew_count: int = 0,
    stale_volatile_count: int = 0,
) -> Dict[str, Any]:
    """Evaluate dual-channel Deep Dream trigger gate:
    - Channel A (semantic_metabolism): cooldown_ok AND (touched_ok OR flagged_stale>=1 OR corrected_buoy>=1)
    - Channel B (structural_emergency): cooldown_ok AND touched_ok AND findings_count>=1
    """
    today = _resolve_as_of_date(as_of_date)
    wm = load_surgeon_watermark(index_dir)
    last_date_str = str(wm.get("last_surgeon_date") or "").strip()[:10]
    last_commit = str(wm.get("last_surgeon_commit") or "").strip()

    days_since: Optional[int] = None
    if last_date_str:
        try:
            d_last = datetime.date.fromisoformat(last_date_str)
            days_since = max(0, (today - d_last).days)
        except ValueError:
            days_since = None

    cooldown_ok = True if days_since is None else (days_since >= cfg.cooldown_days)

    touched_paths: Set[str] = set()
    touched_source = "card_metadata"
    if last_commit or last_date_str:
        git_paths = _git_touched_l1_paths(repo_dir, since_commit=last_commit, since_date=last_date_str)
        if git_paths is not None:
            touched_paths = git_paths
            touched_source = "git_diff" if last_commit else "git_log_since"
        else:
            for doc in l1_docs.values():
                upd = str(doc.get("updated") or "")[:10]
                if upd and (not last_date_str or upd > last_date_str):
                    touched_paths.add(str(doc.get("path") or ""))
    else:
        # Initial run before any surgeon watermark: count active L1 cards in repo
        touched_paths = {str(doc.get("path") or "") for doc in l1_docs.values() if doc.get("path")}
        touched_source = "initial_full_corpus"

    touched_ok = len(touched_paths) >= cfg.min_touched_l1_cards
    findings_ok = findings_count >= 1
    feedback_ok = (flagged_stale_count >= 1) or (corrected_buoy_count >= 1)

    semantic_channel_triggered = bool(
        cfg.semantic_gate_enabled and cooldown_ok and (touched_ok or feedback_ok)
    )
    structural_channel_triggered = bool(cooldown_ok and touched_ok and findings_ok)
    should_trigger = bool(semantic_channel_triggered or structural_channel_triggered)

    triggered_channels: List[str] = []
    if semantic_channel_triggered:
        triggered_channels.append("semantic_metabolism")
    if structural_channel_triggered:
        triggered_channels.append("structural_emergency")

    reasons: List[str] = []
    if not cooldown_ok:
        reasons.append(f"cooldown_not_elapsed({days_since}d<{cfg.cooldown_days}d)")
    if not touched_ok and not feedback_ok:
        reasons.append(f"touched_l1_below_threshold({len(touched_paths)}<{cfg.min_touched_l1_cards})")
    if not findings_ok and not semantic_channel_triggered:
        reasons.append("no_actionable_findings(0<1)")
    if should_trigger:
        if semantic_channel_triggered and structural_channel_triggered:
            reasons.append("all_gates_satisfied")
        elif semantic_channel_triggered:
            reasons.append("semantic_metabolism_channel_triggered")
        else:
            reasons.append("structural_emergency_channel_triggered")

    return {
        "should_trigger": should_trigger,
        "triggered_channels": triggered_channels,
        "semantic_channel_triggered": semantic_channel_triggered,
        "structural_channel_triggered": structural_channel_triggered,
        "reasons": reasons,
        "cooldown_days_required": cfg.cooldown_days,
        "days_since_last_surgeon": days_since,
        "cooldown_ok": cooldown_ok,
        "min_touched_l1_required": cfg.min_touched_l1_cards,
        "touched_l1_count": len(touched_paths),
        "touched_source": touched_source,
        "touched_l1_paths": sorted(touched_paths)[:40],
        "touched_ok": touched_ok,
        "findings_count": findings_count,
        "findings_ok": findings_ok,
        "flagged_stale_count": flagged_stale_count,
        "corrected_buoy_count": corrected_buoy_count,
        "linked_skew_count": linked_skew_count,
        "stale_volatile_count": stale_volatile_count,
        "watermark": wm,
    }


def run_brain_xray(
    index: MemoryIndex,
    repo_dir: Path,
    index_dir: Path,
    *,
    cfg: Optional[HealthXRayConfig] = None,
    as_of_date: Optional[datetime.date] = None,
) -> Dict[str, Any]:
    """Run deterministic 0-LLM quantile-adaptive brain X-Ray across L0/L1/L2/graph/telemetry."""
    eff_cfg = cfg or HealthXRayConfig.from_env()
    today = _resolve_as_of_date(as_of_date)

    with index.lock:
        all_docs = dict(index.docs)
        l1_docs = {
            s: d
            for s, d in all_docs.items()
            if d.get("category") != "episodes"
            and d.get("status") != "abandoned"
            and not d.get("superseded_by")
        }
        episodes = {s: d for s, d in all_docs.items() if d.get("category") == "episodes"}

        linked_pairs: Set[Tuple[str, str]] = set()
        for e in index.all_edges:
            linked_pairs.add((e["source"], e["target"]))
            linked_pairs.add((e["target"], e["source"]))

        l1_vecs = _extract_l1_vectors(index, sorted(l1_docs.keys()))
        usage_map = index.get_card_usage_map()
        l0_text = index.get_l0_index()

        # Degree & cold/orphan stats
        orphan_l1: List[Dict[str, Any]] = []
        cold_l1: List[Dict[str, Any]] = []
        for slug, doc in sorted(l1_docs.items()):
            in_deg = len(index.inbound_edges.get(slug, []))
            out_deg = len(index.outbound_edges.get(slug, []))
            total_deg = in_deg + out_deg
            u_stat = usage_map.get(slug, {})
            read_hits = int(u_stat.get("read_hits", 0))
            recall_hits = int(u_stat.get("recall_hits", 0))

            if total_deg == 0:
                orphan_l1.append(
                    {
                        "slug": slug,
                        "title": doc.get("title", slug),
                        "path": doc.get("path", ""),
                        "category": doc.get("category", ""),
                        "updated": doc.get("updated", ""),
                    }
                )

            age_days: Optional[int] = None
            ref_d = str(doc.get("verified_at") or doc.get("updated") or "")[:10]
            if ref_d:
                try:
                    age_days = max(0, (today - datetime.date.fromisoformat(ref_d)).days)
                except ValueError:
                    age_days = None
            if (
                age_days is not None
                and age_days >= eff_cfg.cold_age_days
                and total_deg <= 1
                and read_hits == 0
                and recall_hits == 0
            ):
                cold_l1.append(
                    {
                        "slug": slug,
                        "title": doc.get("title", slug),
                        "path": doc.get("path", ""),
                        "age_days": age_days,
                        "degree": total_deg,
                        "read_hits": read_hits,
                        "recall_hits": recall_hits,
                    }
                )

        orphan_episodes: List[Dict[str, Any]] = []
        for slug, doc in sorted(episodes.items()):
            total_deg = len(index.inbound_edges.get(slug, [])) + len(index.outbound_edges.get(slug, []))
            if total_deg == 0:
                orphan_episodes.append({"slug": slug, "path": doc.get("path", ""), "updated": doc.get("updated", "")})

        supersedes_edges = [e for e in index.all_edges if e.get("type") == "supersedes"]

    cosine_report = compute_cosine_outliers(l1_vecs, all_docs, linked_pairs, eff_cfg)
    linked_recency_skew = compute_linked_recency_skew(l1_vecs, l1_docs, linked_pairs, eff_cfg, today=today)
    length_report = compute_length_outliers(l1_docs, eff_cfg)
    l0_report = _analyze_l0_and_links(l0_text, all_docs, l1_docs, eff_cfg)
    l0_slug_section = l0_report.pop("l0_slug_section")
    section_groups = build_section_audit_groups(l0_slug_section, l1_docs)
    stale_report = index.get_stale_cards(as_of_date=today)
    flagged_stale_cards = (
        index.get_flagged_stale_cards() if callable(getattr(index, "get_flagged_stale_cards", None)) else []
    )
    sparks_summary = (
        index.list_spark_digests(days=14, limit=30)
        if callable(getattr(index, "list_spark_digests", None))
        else {"total_sparks": 0, "total_corrected": 0}
    )
    stale_volatile_count = int(stale_report.get("count", 0) or 0)

    actionable_findings = (
        len(cosine_report["candidates"])
        + len(linked_recency_skew)
        + len(length_report["bloated_cards"])
        + len(orphan_l1)
        + len(flagged_stale_cards)
        + stale_volatile_count
        + len(l0_report["dangling_l0_links"])
        + len(l0_report["unregistered_l1_cards"])
        + len(l0_report["broken_card_wikilinks"])
        + (1 if l0_report["over_line_budget"] else 0)
        + (1 if l0_report["declared_count_mismatch"] else 0)
    )

    trigger_gate = evaluate_trigger_gate(
        repo_dir=repo_dir,
        index_dir=index_dir,
        l1_docs=l1_docs,
        findings_count=actionable_findings,
        cfg=eff_cfg,
        as_of_date=today,
        flagged_stale_count=len(flagged_stale_cards),
        corrected_buoy_count=int(sparks_summary.get("total_corrected", 0) or 0),
        linked_skew_count=len(linked_recency_skew),
        stale_volatile_count=stale_volatile_count,
    )

    orphan_ep_ratio = round(len(orphan_episodes) / len(episodes), 4) if episodes else 0.0

    return {
        "schema_version": "dreamwiki.health_xray.v1",
        "as_of_date": today.isoformat(),
        "zero_llm": True,
        "corpus": {
            "total_docs": len(all_docs),
            "active_l1_cards": len(l1_docs),
            "episodes": len(episodes),
            "supersedes_edge_count": len(supersedes_edges),
            "orphan_l1_count": len(orphan_l1),
            "orphan_episode_count": len(orphan_episodes),
            "orphan_episode_ratio": orphan_ep_ratio,
            "cold_l1_count": len(cold_l1),
            "stale_volatile_count": stale_volatile_count,
            "linked_recency_skew_count": len(linked_recency_skew),
            "flagged_stale_count": len(flagged_stale_cards),
            "recent_sparks_count": int(sparks_summary.get("total_sparks", 0) or 0),
            "recent_corrected_count": int(sparks_summary.get("total_corrected", 0) or 0),
        },
        "duplicate_candidates": cosine_report,
        "linked_recency_skew": linked_recency_skew,
        "flagged_stale_cards": flagged_stale_cards,
        "recent_sparks_count": int(sparks_summary.get("total_sparks", 0) or 0),
        "length_outliers": length_report,
        "orphan_l1_cards": orphan_l1,
        "orphan_episodes": orphan_episodes[:30],
        "cold_l1_cards": cold_l1[:30],
        "stale_volatile_cards": stale_report.get("items", [])[:20],
        "l0_audit": l0_report,
        "section_audit_groups": section_groups,
        "actionable_findings_count": actionable_findings,
        "trigger_gate": trigger_gate,
    }
