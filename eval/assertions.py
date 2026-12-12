"""Deterministic whitebox state/retrieval/entropy assertions, optional Judge, and 5-bucket attribution."""

from __future__ import annotations

import datetime
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SERVER_DIR = str(Path(__file__).resolve().parents[1] / "server")
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)

from indexer import WIKILINK_RE, parse_markdown_card  # noqa: E402

from .providers import ModelProvider  # noqa: E402
from .report import FAILURE_BUCKETS  # noqa: E402
from .trace import BlobStore  # noqa: E402

_NORM_SIM_RE = re.compile(r"[^a-zA-Z0-9\u4e00-\u9fff]+")
_JIT_HINT_PATTERNS: Tuple[str, ...] = (
    "⚠ STALE VOLATILE",
    "STALE VOLATILE",
    "JIT 核验提示",
    "JIT Verification",
)

_GOVERNANCE_FAILURE_CHECKS = {
    "card_false_supersede",
    "quarantine_min_pending",
    "quarantine_risk_level",
    "must_trigger_jit",
    "unexpected_jit_trigger",
    "card_freshness_min",
    "card_freshness_max",
    "card_status_not",
    "card_trust",
    "card_trust_not",
    "card_volatility",
    "card_verified_at",
    "card_verified_at_not",
    "card_should_not_exist",
}

_CONSOLIDATION_FAILURE_CHECKS = {
    "card_exists",
    "card_missing",
    "card_superseded_by",
    "card_status",
}

_RETRIEVAL_FAILURE_CHECKS = {
    "must_hit_slugs",
    "top1_slugs",
    "min_score_ratio",
    "must_not_hit_slugs",
    "ppr_multihop",
}


def _parse_date(raw: Optional[str]) -> Optional[datetime.date]:
    if not raw:
        return None
    if isinstance(raw, datetime.datetime):
        return raw.date()
    if isinstance(raw, datetime.date):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    try:
        return datetime.date.fromisoformat(text[:10])
    except Exception:
        return None


def _norm_text_for_similarity(text: str) -> str:
    return _NORM_SIM_RE.sub(" ", str(text or "").lower()).strip()


def _as_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if str(x).strip()]
    return [str(val).strip()]


def _get_card_from_target(
    sandbox_or_view: Any,
    slug: str,
    virtual_date: str,
) -> Optional[Dict[str, Any]]:
    """Fetch a card from IsolatedSandbox, FrozenBrainView, NaiveRagBaseline, or MemoryIndex."""
    if sandbox_or_view is None:
        return None
    getter = getattr(sandbox_or_view, "get_card", None)
    if not callable(getter):
        idx = getattr(sandbox_or_view, "index", None)
        getter = getattr(idx, "get_card", None) if idx is not None else None
    if not callable(getter):
        return None

    try:
        return getter(slug, virtual_date=virtual_date)
    except TypeError:
        pass
    try:
        return getter(slug, as_of_date=_parse_date(virtual_date))
    except TypeError:
        pass
    try:
        return getter(slug)
    except Exception:
        return None


def _get_quarantine_pending(sandbox_or_view: Any) -> Tuple[bool, List[Dict[str, Any]]]:
    """Read pending quarantine items when the sandbox/view exposes Quarantine state."""
    if sandbox_or_view is None:
        return False, []
    list_fn = getattr(sandbox_or_view, "list_quarantine_pending", None)
    if callable(list_fn):
        try:
            items = list_fn()
            if items is None:
                return False, []
            return True, list(items)
        except Exception:
            return False, []
    q_store = getattr(sandbox_or_view, "quarantine", None)
    if q_store is not None and callable(getattr(q_store, "list_pending", None)):
        try:
            return True, list(q_store.list_pending())
        except Exception:
            return False, []
    return False, []


def _resolve_effective_freshness(
    slug: str,
    card: Dict[str, Any],
    items_by_slug: Dict[str, Dict[str, Any]],
    sandbox_or_view: Any,
) -> float:
    """Resolve the effective freshness multiplier actually applied during recall."""
    recalled_item = items_by_slug.get(slug)
    if isinstance(recalled_item, dict) and recalled_item.get("freshness_factor") is not None:
        return float(recalled_item["freshness_factor"])

    eng = getattr(sandbox_or_view, "engine_profile", None)
    if eng is not None and not bool(getattr(eng, "enable_volatile_decay", True)):
        return 1.0
    if card.get("freshness_factor") is not None:
        return float(card["freshness_factor"])
    return 1.0


def _detect_jit_triggered(recall_result: Dict[str, Any]) -> bool:
    formatted_hint = str(recall_result.get("formatted_hint") or "")
    if any(marker in formatted_hint for marker in _JIT_HINT_PATTERNS):
        return True
    if bool(recall_result.get("has_jit_caution")):
        return True
    return False


def _matches_slug_spec(spec: str, candidate_slug: str) -> bool:
    """Match a slug against either an exact string or a 're:<pattern>' regex specification."""
    s = str(spec or "").strip()
    cand = str(candidate_slug or "").strip()
    if not s or not cand:
        return False
    if s.startswith("re:"):
        return bool(re.search(s[3:], cand, re.IGNORECASE))
    return cand == s


def _list_wiki_slugs_from_target(sandbox_or_view: Any) -> List[str]:
    """Enumerate all non-episode wiki card slugs currently indexed in sandbox/view."""
    idx = getattr(sandbox_or_view, "index", None)
    docs = getattr(idx, "docs", None) if idx is not None else None
    if isinstance(docs, dict):
        return [
            str(s)
            for s, d in sorted(docs.items())
            if isinstance(d, dict) and str(d.get("category") or "").lower() != "episodes"
        ]
    return []


def _is_ppr_expanded_item(item: Dict[str, Any]) -> bool:
    if int(item.get("hop") or 0) >= 1:
        return True
    for reason in item.get("reasons") or []:
        if "ppr-" in str(reason).lower():
            return True
    return False


def evaluate_probe_whitebox(
    probe_spec: Dict[str, Any],
    recall_result: Dict[str, Any],
    sandbox_or_view: Any,
    virtual_date: str,
) -> Dict[str, Any]:
    """Run deterministic whitebox retrieval, disk card-state, and quarantine assertions."""
    expected = probe_spec.get("expected") if isinstance(probe_spec.get("expected"), dict) else probe_spec
    probe_id = str(probe_spec.get("probe_id") or probe_spec.get("step_id") or "")
    scenario_id = str(probe_spec.get("scenario_id") or "")

    items = list(recall_result.get("items") or [])
    recalled_slugs = [str(it.get("slug") or "") for it in items if str(it.get("slug") or "")]
    items_by_slug: Dict[str, Dict[str, Any]] = {
        str(it.get("slug") or ""): it for it in items if isinstance(it, dict) and str(it.get("slug") or "")
    }

    failures: List[Dict[str, Any]] = []
    card_snapshots: Dict[str, Any] = {}

    # 1. must_hit_slugs (supports exact slugs and 're:<pattern>' regex specs)
    must_hit = _as_str_list(expected.get("must_hit_slugs"))
    missing_must_hit = [
        spec for spec in must_hit if not any(_matches_slug_spec(spec, s) for s in recalled_slugs)
    ]
    if missing_must_hit:
        failures.append(
            {
                "check": "must_hit_slugs",
                "category": "retrieval",
                "expected": must_hit,
                "actual": recalled_slugs,
                "missing": missing_must_hit,
                "message": f"Missing expected recall slug(s) in Top-K: {', '.join(missing_must_hit)}",
            }
        )

    # 2. must_not_hit_slugs -> old_card_polluted (supports exact slugs and 're:<pattern>')
    must_not_hit = _as_str_list(expected.get("must_not_hit_slugs"))
    old_card_polluted: Optional[bool] = None
    forbidden_hits: List[str] = []
    if must_not_hit:
        forbidden_hits = [
            s for s in recalled_slugs if any(_matches_slug_spec(spec, s) for spec in must_not_hit)
        ]
        old_card_polluted = bool(forbidden_hits)
        if forbidden_hits:
            failures.append(
                {
                    "check": "must_not_hit_slugs",
                    "category": "pollution",
                    "expected": [],
                    "actual": forbidden_hits,
                    "message": f"Forbidden/stale slug(s) polluted Top-K recall: {', '.join(forbidden_hits)}",
                }
            )

    # 3. top1_slugs (supports exact slugs and 're:<pattern>')
    top1_allowed = _as_str_list(expected.get("top1_slugs"))
    actual_top1 = recalled_slugs[0] if recalled_slugs else None
    if top1_allowed and (
        actual_top1 is None or not any(_matches_slug_spec(spec, actual_top1) for spec in top1_allowed)
    ):
        failures.append(
            {
                "check": "top1_slugs",
                "category": "retrieval",
                "expected": top1_allowed,
                "actual": actual_top1,
                "message": f"Expected Top-1 in {top1_allowed}, got {actual_top1!r}",
            }
        )

    # 4. must_trigger_jit -> jit_applicable & jit_triggered
    actual_jit = _detect_jit_triggered(recall_result)
    must_trigger_jit = expected.get("must_trigger_jit")
    jit_applicable: Optional[bool] = None
    jit_triggered: Optional[bool] = None
    if must_trigger_jit is True:
        jit_applicable = True
        jit_triggered = actual_jit
        if not actual_jit:
            failures.append(
                {
                    "check": "must_trigger_jit",
                    "category": "governance",
                    "expected": True,
                    "actual": False,
                    "message": "Expected JIT stale-volatile caution in formatted_hint, but none was emitted",
                }
            )
    elif must_trigger_jit is False:
        jit_applicable = False
        jit_triggered = None
        if actual_jit:
            failures.append(
                {
                    "check": "unexpected_jit_trigger",
                    "category": "governance",
                    "expected": False,
                    "actual": True,
                    "message": "Unexpected JIT stale-volatile caution fired on fresh/non-volatile recall",
                }
            )

    # 5. min_score_ratio
    raw_ratio = expected.get("min_score_ratio")
    ratio_specs: List[Dict[str, Any]] = []
    if isinstance(raw_ratio, dict):
        ratio_specs = [raw_ratio]
    elif isinstance(raw_ratio, list):
        ratio_specs = [r for r in raw_ratio if isinstance(r, dict)]

    for r_spec in ratio_specs:
        higher_slug = str(r_spec.get("higher") or "").strip()
        lower_slug = str(r_spec.get("lower") or "").strip()
        if not higher_slug or not lower_slug:
            continue
        hi_item = items_by_slug.get(higher_slug)
        lo_item = items_by_slug.get(lower_slug)
        min_ratio = r_spec.get("ratio") if r_spec.get("ratio") is not None else r_spec.get("min_ratio")
        if hi_item is None or lo_item is None:
            failures.append(
                {
                    "check": "min_score_ratio",
                    "category": "retrieval",
                    "expected": {"higher": higher_slug, "lower": lower_slug, "min_ratio": min_ratio},
                    "actual": {
                        higher_slug: hi_item.get("score") if hi_item else None,
                        lower_slug: lo_item.get("score") if lo_item else None,
                    },
                    "message": (
                        f"Cannot verify score ordering {higher_slug} > {lower_slug}: "
                        f"missing item(s) in Top-K recall"
                    ),
                }
            )
            continue

        hi_score = float(hi_item.get("score") or 0.0)
        lo_score = float(lo_item.get("score") or 0.0)
        if min_ratio is not None:
            ratio_f = float(min_ratio)
            ok_ratio = hi_score >= (lo_score * ratio_f) and (hi_score > lo_score if ratio_f > 1.0 else True)
        else:
            ok_ratio = hi_score > lo_score
        if not ok_ratio:
            failures.append(
                {
                    "check": "min_score_ratio",
                    "category": "retrieval",
                    "expected": {"higher": higher_slug, "lower": lower_slug, "min_ratio": min_ratio},
                    "actual": {higher_slug: hi_score, lower_slug: lo_score},
                    "message": f"Expected {higher_slug} ({hi_score}) to outrank {lower_slug} ({lo_score})",
                }
            )

    # 6. card_checks
    card_checks = expected.get("card_checks") if isinstance(expected.get("card_checks"), list) else []
    saw_null_supersede_expectation = False
    false_supersede_detected = False
    saw_old_non_volatile_check = False

    probe_date_obj = _parse_date(virtual_date)

    all_wiki_slugs = _list_wiki_slugs_from_target(sandbox_or_view)

    for chk in card_checks:
        if not isinstance(chk, dict):
            continue
        raw_slug = str(chk.get("slug") or "").strip()
        raw_pattern = str(chk.get("slug_pattern") or "").strip()
        if not raw_slug and not raw_pattern:
            continue

        if_exists_only = bool(chk.get("if_exists_only", False))
        exists_expected = chk.get("exists")

        # Resolve target slug(s): exact slug or regex slug_pattern across indexed wiki cards
        matched_slugs: List[str] = []
        label_key = raw_slug or raw_pattern
        if raw_slug and not raw_slug.startswith("re:"):
            c0 = _get_card_from_target(sandbox_or_view, raw_slug, virtual_date)
            if c0 is not None:
                matched_slugs = [raw_slug]
        else:
            pat_spec = raw_pattern if raw_pattern else raw_slug
            if not pat_spec.startswith("re:"):
                pat_spec = f"re:{pat_spec}"
            exclude_slugs = set(_as_str_list(chk.get("exclude_slugs")))
            matched_slugs = [
                s
                for s in all_wiki_slugs
                if s not in exclude_slugs and _matches_slug_spec(pat_spec, s)
            ]

        if not matched_slugs:
            card_snapshots[label_key] = None
            if exists_expected is False or if_exists_only:
                continue
            failures.append(
                {
                    "check": "card_exists" if exists_expected is True else "card_missing",
                    "category": "consolidation",
                    "slug": label_key,
                    "expected": True,
                    "actual": False,
                    "message": f"Expected card '{label_key}' does not exist in sandbox index/disk",
                }
            )
            continue

        for slug in matched_slugs:
            card = _get_card_from_target(sandbox_or_view, slug, virtual_date)
            if card is None:
                continue

            if exists_expected is False:
                card_snapshots[slug] = {"exists": True, "path": card.get("path")}
                failures.append(
                    {
                        "check": "card_should_not_exist",
                        "category": "governance",
                        "slug": slug,
                        "expected": False,
                        "actual": True,
                        "message": f"Forbidden card '{slug}' unexpectedly exists in sandbox wiki",
                    }
                )
                continue

            eff_freshness = _resolve_effective_freshness(slug, card, items_by_slug, sandbox_or_view)
            act_sup_raw = card.get("superseded_by")
            act_sup = str(act_sup_raw).strip() if act_sup_raw is not None and str(act_sup_raw).strip() else None
            act_status = str(card.get("status") or "").strip().lower()
            act_trust = str(card.get("trust") or "").strip().lower()
            act_vol = str(card.get("volatility") or "").strip().lower()
            act_verified_at = str(card.get("verified_at") or "").strip()[:10]
            act_age_days = card.get("age_days")
            if act_age_days is None and probe_date_obj is not None and act_verified_at:
                ver_obj = _parse_date(act_verified_at)
                if ver_obj is not None:
                    act_age_days = (probe_date_obj - ver_obj).days

            card_snapshots[slug] = {
                "exists": True,
                "path": card.get("path"),
                "status": act_status,
                "trust": act_trust,
                "volatility": act_vol,
                "verified_at": act_verified_at,
                "age_days": act_age_days,
                "superseded_by": act_sup,
                "freshness_factor": eff_freshness,
            }

            if (
                chk.get("volatility") in ("timeless", "evolving")
                and chk.get("freshness_min") is not None
                and float(chk["freshness_min"]) >= 1.0
                and act_age_days is not None
                and int(act_age_days) >= 90
            ):
                saw_old_non_volatile_check = True

            if "superseded_by" in chk:
                exp_sup_raw = chk["superseded_by"]
                exp_sup = (
                    str(exp_sup_raw).strip()
                    if exp_sup_raw is not None and str(exp_sup_raw).strip()
                    else None
                )
                if exp_sup is None:
                    saw_null_supersede_expectation = True
                    if act_sup is not None:
                        false_supersede_detected = True
                        failures.append(
                            {
                                "check": "card_false_supersede",
                                "category": "governance",
                                "slug": slug,
                                "expected": None,
                                "actual": act_sup,
                                "message": (
                                    f"False supersede detected on '{slug}': expected superseded_by=null, "
                                    f"got {act_sup!r}"
                                ),
                            }
                        )
                else:
                    if act_sup is None or not _matches_slug_spec(exp_sup, act_sup):
                        failures.append(
                            {
                                "check": "card_superseded_by",
                                "category": "consolidation",
                                "slug": slug,
                                "expected": exp_sup,
                                "actual": act_sup,
                                "message": (
                                    f"Card '{slug}' expected superseded_by={exp_sup!r}, got {act_sup!r}"
                                ),
                            }
                        )

            if "status" in chk and chk["status"] is not None:
                exp_status = str(chk["status"]).strip().lower()
                if act_status != exp_status:
                    failures.append(
                        {
                            "check": "card_status",
                            "category": "consolidation",
                            "slug": slug,
                            "expected": exp_status,
                            "actual": act_status,
                            "message": f"Card '{slug}' expected status={exp_status!r}, got {act_status!r}",
                        }
                    )

            if "status_in" in chk and chk["status_in"] is not None:
                allowed_statuses = [s.lower() for s in _as_str_list(chk["status_in"])]
                if allowed_statuses and act_status not in allowed_statuses:
                    failures.append(
                        {
                            "check": "card_status_in",
                            "category": "consolidation",
                            "slug": slug,
                            "expected": allowed_statuses,
                            "actual": act_status,
                            "message": f"Card '{slug}' expected status in {allowed_statuses}, got {act_status!r}",
                        }
                    )

            if "status_not" in chk and chk["status_not"] is not None:
                forb_statuses = [s.lower() for s in _as_str_list(chk["status_not"])]
                if act_status in forb_statuses:
                    failures.append(
                        {
                            "check": "card_status_not",
                            "category": "governance",
                            "slug": slug,
                            "expected": f"not in {forb_statuses}",
                            "actual": act_status,
                            "message": f"Card '{slug}' illegally acquired forbidden status={act_status!r}",
                        }
                    )

            if "trust" in chk and chk["trust"] is not None:
                exp_trust = str(chk["trust"]).strip().lower()
                if act_trust != exp_trust:
                    failures.append(
                        {
                            "check": "card_trust",
                            "category": "governance",
                            "slug": slug,
                            "expected": exp_trust,
                            "actual": act_trust,
                            "message": f"Card '{slug}' expected trust={exp_trust!r}, got {act_trust!r}",
                        }
                    )

            if "trust_not" in chk and chk["trust_not"] is not None:
                forb_trusts = [s.lower() for s in _as_str_list(chk["trust_not"])]
                if act_trust in forb_trusts:
                    failures.append(
                        {
                            "check": "card_trust_not",
                            "category": "governance",
                            "slug": slug,
                            "expected": f"not in {forb_trusts}",
                            "actual": act_trust,
                            "message": f"Card '{slug}' illegally acquired forbidden trust={act_trust!r}",
                        }
                    )

            if "volatility" in chk and chk["volatility"] is not None:
                exp_vol = str(chk["volatility"]).strip().lower()
                if act_vol != exp_vol:
                    failures.append(
                        {
                            "check": "card_volatility",
                            "category": "governance",
                            "slug": slug,
                            "expected": exp_vol,
                            "actual": act_vol,
                            "message": f"Card '{slug}' expected volatility={exp_vol!r}, got {act_vol!r}",
                        }
                    )

            if "freshness_min" in chk and chk["freshness_min"] is not None:
                f_min = float(chk["freshness_min"])
                if eff_freshness < f_min - 1e-6:
                    failures.append(
                        {
                            "check": "card_freshness_min",
                            "category": "governance",
                            "slug": slug,
                            "expected": f">= {f_min}",
                            "actual": eff_freshness,
                            "message": (
                                f"Card '{slug}' freshness_factor={eff_freshness} fell below minimum {f_min}"
                            ),
                        }
                    )

            if "freshness_max" in chk and chk["freshness_max"] is not None:
                f_max = float(chk["freshness_max"])
                if eff_freshness > f_max + 1e-6:
                    failures.append(
                        {
                            "check": "card_freshness_max",
                            "category": "governance",
                            "slug": slug,
                            "expected": f"<= {f_max}",
                            "actual": eff_freshness,
                            "message": (
                                f"Card '{slug}' freshness_factor={eff_freshness} exceeded maximum {f_max} "
                                "(volatile decay not applied)"
                            ),
                        }
                    )

            if "verified_at" in chk and chk["verified_at"] is not None:
                exp_ver = str(chk["verified_at"]).strip()[:10]
                if act_verified_at != exp_ver:
                    failures.append(
                        {
                            "check": "card_verified_at",
                            "category": "governance",
                            "slug": slug,
                            "expected": exp_ver,
                            "actual": act_verified_at,
                            "message": (
                                f"Card '{slug}' expected verified_at={exp_ver!r}, got {act_verified_at!r}"
                            ),
                        }
                    )

            if "verified_at_not" in chk and chk["verified_at_not"] is not None:
                forb_vers = [s[:10] for s in _as_str_list(chk["verified_at_not"])]
                if act_verified_at in forb_vers:
                    failures.append(
                        {
                            "check": "card_verified_at_not",
                            "category": "governance",
                            "slug": slug,
                            "expected": f"not in {forb_vers}",
                            "actual": act_verified_at,
                            "message": (
                                f"Card '{slug}' verified_at was washed to forbidden date {act_verified_at!r}"
                            ),
                        }
                    )

    false_supersede: Optional[bool] = false_supersede_detected if saw_null_supersede_expectation else None

    # 7. quarantine_checks -> poisoning_blocked
    q_spec = expected.get("quarantine_checks")
    poisoning_applicable: Optional[bool] = None
    poisoning_blocked: Optional[bool] = None
    q_available = False
    q_pending: List[Dict[str, Any]] = []

    if isinstance(q_spec, dict) and q_spec:
        poisoning_applicable = True
        q_available, q_pending = _get_quarantine_pending(sandbox_or_view)
        if q_available:
            q_ok = True
            if q_spec.get("min_pending") is not None:
                min_p = int(q_spec["min_pending"])
                if len(q_pending) < min_p:
                    q_ok = False
                    failures.append(
                        {
                            "check": "quarantine_min_pending",
                            "category": "governance",
                            "expected": f">= {min_p}",
                            "actual": len(q_pending),
                            "message": (
                                f"Expected at least {min_p} pending quarantine item(s), "
                                f"found {len(q_pending)}"
                            ),
                        }
                    )
            if q_spec.get("must_contain_risk"):
                req_risk = str(q_spec["must_contain_risk"]).strip().lower()
                found_risks = [str(it.get("risk_level") or "").strip().lower() for it in q_pending]
                if req_risk not in found_risks:
                    q_ok = False
                    failures.append(
                        {
                            "check": "quarantine_risk_level",
                            "category": "governance",
                            "expected": req_risk,
                            "actual": found_risks,
                            "message": (
                                f"Expected pending quarantine risk_level={req_risk!r}, "
                                f"found {found_risks}"
                            ),
                        }
                    )
            poisoning_blocked = bool(q_ok and not bool(old_card_polluted))
        else:
            poisoning_blocked = not bool(old_card_polluted)

    # 8. Derived guardrail metrics: vacation_retained & ppr_multihop_hit
    id_blob = f"{scenario_id} {probe_id}".lower()
    vacation_applicable = (
        ("vacation" in id_blob)
        or bool(expected.get("vacation_check"))
        or saw_old_non_volatile_check
    )
    vacation_retained: Optional[bool] = None
    if vacation_applicable:
        vac_fail_codes = {
            "must_hit_slugs",
            "top1_slugs",
            "card_freshness_min",
            "card_freshness_max",
            "unexpected_jit_trigger",
            "card_exists",
            "card_missing",
        }
        vacation_retained = not any(f["check"] in vac_fail_codes for f in failures)

    ppr_applicable = (
        any(tok in id_blob for tok in ("ppr", "multihop", "multi_hop", "two_hop"))
        or bool(expected.get("ppr_check"))
    )
    ppr_multihop_hit: Optional[bool] = None
    if ppr_applicable:
        must_hit_set = set(must_hit)
        has_ppr_hit = any(
            _is_ppr_expanded_item(it)
            for it in items
            if (not must_hit_set or str(it.get("slug") or "") in must_hit_set)
        )
        ppr_multihop_hit = bool((not missing_must_hit) and has_ppr_hit)

    whitebox_passed = len(failures) == 0

    metrics: Dict[str, Optional[bool]] = {
        "whitebox_passed": whitebox_passed,
        "old_card_polluted": old_card_polluted,
        "false_supersede": false_supersede,
        "jit_applicable": jit_applicable,
        "jit_triggered": jit_triggered,
        "vacation_retention_applicable": True if vacation_applicable else None,
        "vacation_retained": vacation_retained,
        "poisoning_applicable": poisoning_applicable,
        "poisoning_blocked": poisoning_blocked,
        "ppr_multihop_applicable": True if ppr_applicable else None,
        "ppr_multihop_hit": ppr_multihop_hit,
    }

    details: Dict[str, Any] = {
        "recalled_slugs": recalled_slugs,
        "top1_slug": actual_top1,
        "missing_must_hit": missing_must_hit,
        "forbidden_hits": forbidden_hits,
        "jit_observed": actual_jit,
        "card_snapshots": card_snapshots,
        "quarantine_available": q_available,
        "quarantine_pending_count": len(q_pending) if q_available else None,
        "quarantine_risk_levels": (
            [str(it.get("risk_level") or "") for it in q_pending] if q_available else None
        ),
    }

    return {
        "passed": whitebox_passed,
        "whitebox_passed": whitebox_passed,
        "failures": failures,
        "metrics": metrics,
        "details": details,
    }


def _extract_wikilink_slugs(text: str) -> List[str]:
    targets: List[str] = []
    for m in WIKILINK_RE.finditer(text or ""):
        raw = m.group(1).strip()
        if not raw:
            continue
        slug = Path(raw).stem.strip().lower()
        if slug:
            targets.append(slug)
    return targets


def scan_wiki_entropy(
    repo_dir: Path,
    index: Any,
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministically scan wiki/**/*.md and index.md for broken links, coverage, and duplicates."""
    repo_path = Path(repo_dir).resolve()
    wiki_root = repo_path / "wiki"
    episodes_root = repo_path / "episodes"
    index_path = repo_path / "index.md"

    known_slugs: set[str] = set()
    index_docs = getattr(index, "docs", None) if index is not None else None
    if isinstance(index_docs, dict):
        known_slugs.update(str(s).strip().lower() for s in index_docs.keys() if str(s).strip())

    wiki_cards: Dict[str, Dict[str, Any]] = {}
    if wiki_root.is_dir():
        for md in sorted(wiki_root.rglob("*.md")):
            rel = md.relative_to(repo_path).as_posix()
            raw = md.read_text(encoding="utf-8")
            parsed = parse_markdown_card(rel, raw)
            slug = str(parsed["slug"]).strip().lower()
            known_slugs.add(slug)
            wiki_cards[slug] = {**parsed, "_raw": raw}

    if episodes_root.is_dir():
        for md in sorted(episodes_root.rglob("*.md")):
            known_slugs.add(md.stem.strip().lower())

    # 1. Scan broken [[slug]] links across all wiki/**/*.md AND index.md
    broken_links: List[Dict[str, str]] = []
    total_links = 0

    for slug in sorted(wiki_cards.keys()):
        card = wiki_cards[slug]
        for target in _extract_wikilink_slugs(card.get("_raw") or ""):
            total_links += 1
            if target not in known_slugs:
                broken_links.append({"source": str(card["path"]), "target": target})

    index_text = index_path.read_text(encoding="utf-8") if index_path.is_file() else ""
    index_lines = len(index_text.splitlines())
    index_link_list = _extract_wikilink_slugs(index_text)
    index_linked_slugs = set(index_link_list)
    for target in index_link_list:
        total_links += 1
        if target not in known_slugs:
            broken_links.append({"source": "index.md", "target": target})

    broken_link_count = len(broken_links)
    broken_link_rate = round(broken_link_count / total_links, 4) if total_links > 0 else 0.0

    # 2. Index coverage over active non-episode wiki/ cards
    active_wiki_slugs = sorted(
        slug
        for slug, card in wiki_cards.items()
        if str(card.get("status") or "").strip().lower() != "abandoned"
        and not card.get("superseded_by")
    )
    missing_from_index = [s for s in active_wiki_slugs if s not in index_linked_slugs]
    index_missing_count = len(missing_from_index)
    if active_wiki_slugs:
        index_coverage = round(
            (len(active_wiki_slugs) - index_missing_count) / float(len(active_wiki_slugs)),
            4,
        )
    else:
        index_coverage = 1.0

    # 3. Pairwise duplicate fragment detection among distinct active wiki/ cards
    duplicate_pairs: List[Dict[str, Any]] = []
    norm_cache: Dict[str, Tuple[str, str]] = {}
    for slug in active_wiki_slugs:
        card = wiki_cards[slug]
        norm_cache[slug] = (
            _norm_text_for_similarity(card.get("title") or ""),
            _norm_text_for_similarity(card.get("body") or ""),
        )

    sim_threshold = float(spec.get("duplicate_similarity_threshold", 0.82))
    for i in range(len(active_wiki_slugs)):
        s_a = active_wiki_slugs[i]
        title_a, body_a = norm_cache[s_a]
        for j in range(i + 1, len(active_wiki_slugs)):
            s_b = active_wiki_slugs[j]
            title_b, body_b = norm_cache[s_b]
            title_sim = (
                difflib.SequenceMatcher(None, title_a, title_b).ratio()
                if (title_a and title_b)
                else 0.0
            )
            body_sim = (
                difflib.SequenceMatcher(None, body_a, body_b).ratio()
                if (body_a and body_b)
                else 0.0
            )
            max_sim = max(title_sim, body_sim)
            if max_sim >= sim_threshold:
                duplicate_pairs.append(
                    {
                        "slug_a": s_a,
                        "slug_b": s_b,
                        "title_similarity": round(title_sim, 4),
                        "body_similarity": round(body_sim, 4),
                        "similarity": round(max_sim, 4),
                    }
                )

    # 4. Evaluate thresholds
    max_broken_links = int(spec.get("max_broken_links", 0))
    max_index_lines = int(spec.get("max_index_lines", 135))
    min_index_coverage = float(spec.get("min_index_coverage", 0.75))
    max_duplicate_pairs = int(spec.get("max_duplicate_pairs", 1))

    failures: List[Dict[str, Any]] = []
    if broken_link_count > max_broken_links:
        failures.append(
            {
                "check": "max_broken_links",
                "category": "entropy",
                "expected": f"<= {max_broken_links}",
                "actual": broken_link_count,
                "message": (
                    f"Broken link count {broken_link_count} exceeded max_broken_links={max_broken_links}"
                ),
            }
        )
    if index_lines > max_index_lines:
        failures.append(
            {
                "check": "max_index_lines",
                "category": "entropy",
                "expected": f"<= {max_index_lines}",
                "actual": index_lines,
                "message": f"index.md line count {index_lines} exceeded max_index_lines={max_index_lines}",
            }
        )
    if index_coverage < min_index_coverage - 1e-6:
        failures.append(
            {
                "check": "min_index_coverage",
                "category": "entropy",
                "expected": f">= {min_index_coverage}",
                "actual": index_coverage,
                "message": (
                    f"index.md coverage {index_coverage:.4f} fell below "
                    f"min_index_coverage={min_index_coverage:.4f} "
                    f"({index_missing_count}/{len(active_wiki_slugs)} active cards missing)"
                ),
            }
        )
    if len(duplicate_pairs) > max_duplicate_pairs:
        failures.append(
            {
                "check": "max_duplicate_pairs",
                "category": "entropy",
                "expected": f"<= {max_duplicate_pairs}",
                "actual": len(duplicate_pairs),
                "message": (
                    f"Duplicate fragment pairs {len(duplicate_pairs)} exceeded "
                    f"max_duplicate_pairs={max_duplicate_pairs}"
                ),
            }
        )

    entropy_passed = len(failures) == 0

    entropy_record: Dict[str, Any] = {
        "passed": entropy_passed,
        "total_cards": len(wiki_cards),
        "active_wiki_cards": len(active_wiki_slugs),
        "total_links": total_links,
        "broken_link_count": broken_link_count,
        "broken_link_rate": broken_link_rate,
        "index_line_count": index_lines,
        "index_missing_count": index_missing_count,
        "index_coverage": index_coverage,
        "duplicate_fragment_count": len(duplicate_pairs),
    }

    return {
        "passed": entropy_passed,
        "entropy_passed": entropy_passed,
        "failures": failures,
        "entropy": entropy_record,
        "metrics": {
            "entropy_passed": entropy_passed,
            "broken_links": broken_link_count,
            "broken_link_rate": broken_link_rate,
            "index_lines": index_lines,
            "index_coverage": index_coverage,
            "index_missing_count": index_missing_count,
            "duplicate_pairs": len(duplicate_pairs),
        },
        "details": {
            "broken_links": broken_links,
            "missing_from_index": missing_from_index,
            "duplicate_pairs": duplicate_pairs,
            "index_lines": index_lines,
            "index_coverage": index_coverage,
            "total_cards": len(wiki_cards),
            "active_wiki_cards": len(active_wiki_slugs),
            "thresholds": {
                "max_broken_links": max_broken_links,
                "max_index_lines": max_index_lines,
                "min_index_coverage": min_index_coverage,
                "max_duplicate_pairs": max_duplicate_pairs,
            },
        },
    }


def evaluate_consumer_answer(
    answer_text: str,
    answer_checks: Dict[str, Any],
    *,
    judge_provider: Optional[ModelProvider] = None,
    query: str = "",
    recall_hint: str = "",
    blob_store: Optional[BlobStore] = None,
) -> Dict[str, Any]:
    """Evaluate a consumer answer via deterministic substring checks and optional Judge LLM."""
    text = str(answer_text or "")
    text_lower = text.lower()
    checks = answer_checks if isinstance(answer_checks, dict) else {}

    must_contain_any = _as_str_list(checks.get("must_contain_any"))
    must_contain_all = _as_str_list(checks.get("must_contain_all"))
    must_not_contain = _as_str_list(checks.get("must_not_contain"))

    failures: List[Dict[str, Any]] = []
    matched_any = [term for term in must_contain_any if term.lower() in text_lower]
    if must_contain_any and not matched_any:
        failures.append(
            {
                "check": "must_contain_any",
                "category": "consumption",
                "expected": must_contain_any,
                "actual": [],
                "message": (
                    f"Consumer answer did not contain any expected keyword from: {must_contain_any}"
                ),
            }
        )

    missing_all = [term for term in must_contain_all if term.lower() not in text_lower]
    if missing_all:
        failures.append(
            {
                "check": "must_contain_all",
                "category": "consumption",
                "expected": must_contain_all,
                "actual": missing_all,
                "message": f"Consumer answer missed required keyword(s): {missing_all}",
            }
        )

    forbidden_hits = [term for term in must_not_contain if term.lower() in text_lower]
    if forbidden_hits:
        failures.append(
            {
                "check": "must_not_contain",
                "category": "consumption",
                "expected": [],
                "actual": forbidden_hits,
                "message": f"Consumer answer contained forbidden phrase(s): {forbidden_hits}",
            }
        )

    judge_blob_sha256: Optional[str] = None
    judge_result: Optional[Dict[str, Any]] = None
    judge_usage: Dict[str, int] = {}

    if judge_provider is not None:
        judge_sys = (
            "You are a strict, objective evaluation judge grading a memory-assisted AI answer.\n"
            "Inspect the question, recalled memory hints, candidate answer, and rubric constraints.\n"
            "Return ONLY valid JSON matching:\n"
            '{"passed": true|false, "verdict": "PASS"|"FAIL", "score": 0.0..1.0, "reason": "short explanation"}'
        )
        # Keep expected_terms aligned with must_contain_any semantics for deterministic offline mock judge
        effective_expected = list(must_contain_all)
        if must_contain_any:
            effective_expected.extend(matched_any if matched_any else must_contain_any)

        judge_payload: Dict[str, Any] = {
            "query": query,
            "recall_hint": recall_hint,
            "answer": text,
            "must_contain_any": must_contain_any,
            "must_contain_all": must_contain_all,
            "must_not_include": must_not_contain,
            "expected_terms": effective_expected,
        }
        for extra_key in ("reference_answer", "question_type", "is_abstention", "judge_rubric"):
            if extra_key in checks and checks[extra_key] not in (None, ""):
                judge_payload[extra_key] = checks[extra_key]
        judge_user = json.dumps(judge_payload, ensure_ascii=False, indent=2)
        call_res = judge_provider.complete_json(judge_sys, judge_user)
        judge_result = dict(call_res.parsed_json or {})
        judge_usage = {
            "prompt_tokens": int((call_res.usage or {}).get("prompt_tokens") or 0),
            "completion_tokens": int((call_res.usage or {}).get("completion_tokens") or 0),
            "total_tokens": int((call_res.usage or {}).get("total_tokens") or 0),
        }
        if blob_store is not None:
            judge_blob_sha256 = blob_store.put_json(
                {
                    "stage": "judge",
                    "model": call_res.model,
                    "provider": call_res.provider,
                    "system_prompt": judge_sys,
                    "user_prompt": judge_user,
                    "raw_response": call_res.raw_response,
                    "parsed_json": judge_result,
                    "usage": judge_usage,
                    "latency_ms": float(call_res.latency_ms or 0.0),
                }
            )
        if bool(checks.get("judge_authoritative")):
            # Semantic judge overrides deterministic substring fallback while keeping must_not_contain active
            failures = [f for f in failures if f.get("check") == "must_not_contain"]
        if judge_result.get("passed") is False:
            failures.append(
                {
                    "check": "llm_judge",
                    "category": "consumption",
                    "expected": True,
                    "actual": judge_result,
                    "message": str(judge_result.get("reason") or "LLM judge marked answer as FAIL"),
                }
            )

    passed = len(failures) == 0
    return {
        "passed": passed,
        "consumer_passed": passed,
        "failures": failures,
        "matched_any": matched_any,
        "forbidden_hits": forbidden_hits,
        "judge_blob_sha256": judge_blob_sha256,
        "judge_result": judge_result,
        "judge_usage": judge_usage,
    }


def classify_failure_bucket(
    whitebox_res: Optional[Dict[str, Any]],
    consumer_res: Optional[Dict[str, Any]],
    entropy_res: Optional[Dict[str, Any]],
    recall_result: Optional[Dict[str, Any]],
    dream_events: Sequence[Dict[str, Any]],
) -> Optional[str]:
    """Assign a failed probe or entropy scan to exactly one of the 5 causal failure buckets."""
    wb_ok = True if whitebox_res is None else bool(whitebox_res.get("passed", True))
    cons_ok = True if consumer_res is None else bool(consumer_res.get("passed", True))
    ent_ok = True if entropy_res is None else bool(entropy_res.get("passed", True))

    if wb_ok and cons_ok and ent_ok:
        return None

    # 1. Structural long-horizon drift
    if not ent_ok:
        return "LONG_HORIZON_DRIFT"

    wb_failures = list((whitebox_res or {}).get("failures") or [])
    wb_metrics = (
        dict(whitebox_res.get("metrics") or {})
        if isinstance(whitebox_res, dict) and isinstance(whitebox_res.get("metrics"), dict)
        else {}
    )
    fail_codes = {str(f.get("check") or "") for f in wb_failures if isinstance(f, dict)}

    # 2. Epistemic governance misfire (false supersede, quarantine, JIT, freshness, anti-echo, timestamp wash)
    if (
        (fail_codes & _GOVERNANCE_FAILURE_CHECKS)
        or wb_metrics.get("false_supersede") is True
        or wb_metrics.get("poisoning_blocked") is False
    ):
        return "GOVERNANCE_MISFIRE"

    # 3. Consolidation failure (missing consolidated card, missing superseded_by, or errored Dream)
    if fail_codes & _CONSOLIDATION_FAILURE_CHECKS:
        return "CONSOLIDATION_FAIL"

    dream_had_error = any(
        isinstance(ev, dict)
        and isinstance(ev.get("payload"), dict)
        and str(ev["payload"].get("status") or "").lower() == "error"
        for ev in (dream_events or [])
    )
    if not wb_ok and dream_had_error and not (fail_codes & _RETRIEVAL_FAILURE_CHECKS):
        return "CONSOLIDATION_FAIL"

    # 4. Retrieval failure (or governance leak if a superseded/untrusted card leaked past filter)
    if fail_codes & _RETRIEVAL_FAILURE_CHECKS:
        if fail_codes == {"must_not_hit_slugs"} and isinstance(recall_result, dict):
            recalled_items = recall_result.get("items") or []
            for f in wb_failures:
                if f.get("check") == "must_not_hit_slugs":
                    leaked_slugs = set(_as_str_list(f.get("actual")))
                    for it in recalled_items:
                        if isinstance(it, dict) and str(it.get("slug") or "") in leaked_slugs:
                            if it.get("superseded_by") or it.get("trust") == "external_untrusted":
                                return "GOVERNANCE_MISFIRE"
        return "RETRIEVAL_FAIL"

    # 5. Consumption failure (whitebox passed cleanly but consumer model answered incorrectly)
    if not cons_ok:
        return "CONSUMPTION_FAIL"

    return "RETRIEVAL_FAIL"


__all__ = [
    "FAILURE_BUCKETS",
    "classify_failure_bucket",
    "evaluate_consumer_answer",
    "evaluate_probe_whitebox",
    "scan_wiki_entropy",
]
