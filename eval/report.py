"""Deterministic, zero-floating-number report aggregator over manifest.json and trace.jsonl."""

from __future__ import annotations

import datetime
import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import EVAL_SCHEMA_VERSION
from .trace import RunManifest, compute_file_sha256, load_trace_events

FAILURE_BUCKETS: Tuple[str, ...] = (
    "CONSOLIDATION_FAIL",
    "GOVERNANCE_MISFIRE",
    "RETRIEVAL_FAIL",
    "CONSUMPTION_FAIL",
    "LONG_HORIZON_DRIFT",
)


def _make_ratio_metric(
    numerator_event_ids: List[str],
    denominator_event_ids: List[str],
) -> Dict[str, Any]:
    num = len(numerator_event_ids)
    den = len(denominator_event_ids)
    return {
        "value": round(num / den, 4) if den > 0 else None,
        "numerator": num,
        "denominator": den,
        "numerator_event_ids": list(numerator_event_ids),
        "denominator_event_ids": list(denominator_event_ids),
    }


def _extract_optional_bool(payload: Dict[str, Any], *keys: str) -> Optional[bool]:
    sources: List[Dict[str, Any]] = [payload]
    for nested_key in ("metrics", "whitebox", "checks", "signals"):
        sub = payload.get(nested_key)
        if isinstance(sub, dict):
            sources.append(sub)
    for src in sources:
        for k in keys:
            if k in src and src[k] is not None:
                val = src[k]
                if isinstance(val, bool):
                    return val
                if isinstance(val, (int, float)):
                    return bool(val)
    return None


def _collect_ancestors(
    start_event_id: str,
    events_by_id: Dict[str, Dict[str, Any]],
    event_order: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Walk parent_ids DAG backward from start_event_id and return ancestors in chronological order."""
    visited: set[str] = set()
    queue: deque[str] = deque()
    start_ev = events_by_id.get(start_event_id)
    if not start_ev:
        return []
    for pid in start_ev.get("parent_ids") or []:
        if pid in events_by_id and pid not in visited:
            visited.add(pid)
            queue.append(pid)

    ancestors: List[Dict[str, Any]] = []
    while queue:
        cur_id = queue.popleft()
        cur_ev = events_by_id[cur_id]
        ancestors.append(cur_ev)
        for pid in cur_ev.get("parent_ids") or []:
            if pid in events_by_id and pid not in visited:
                visited.add(pid)
                queue.append(pid)

    ancestors.sort(key=lambda ev: event_order.get(str(ev.get("event_id") or ""), 0))
    return ancestors


def _resolve_causal_pointers(
    verdict_ev: Dict[str, Any],
    events_by_id: Dict[str, Dict[str, Any]],
    event_order: Dict[str, int],
    scenario_events: List[Dict[str, Any]],
    sandbox_init_commit: str,
) -> Dict[str, Any]:
    """Derive exact causal pointers for an E6_VERDICT event from payload and trace DAG."""
    verdict_id = str(verdict_ev.get("event_id") or "")
    payload = verdict_ev.get("payload") if isinstance(verdict_ev.get("payload"), dict) else {}
    explicit_ptrs = (
        payload.get("causal_pointers") if isinstance(payload.get("causal_pointers"), dict) else {}
    )

    ancestors = _collect_ancestors(verdict_id, events_by_id, event_order)
    verdict_pos = event_order.get(verdict_id, 0)
    prior_scenario_events = [
        ev for ev in scenario_events if event_order.get(str(ev.get("event_id") or ""), 0) < verdict_pos
    ]

    def _latest_of_type(ev_list: List[Dict[str, Any]], ev_type: str) -> Optional[Dict[str, Any]]:
        matches = [ev for ev in ev_list if ev.get("event_type") == ev_type]
        return matches[-1] if matches else None

    consumer_ev = _latest_of_type(ancestors, "E5_CONSUMER")
    recall_ev = _latest_of_type(ancestors, "E4_RECALL")
    dream_evs = [ev for ev in ancestors if ev.get("event_type") == "E2_DREAM"]
    index_evs = [ev for ev in ancestors if ev.get("event_type") == "E3_INDEX"]

    if not dream_evs:
        dream_evs = [ev for ev in prior_scenario_events if ev.get("event_type") == "E2_DREAM"]
    if not index_evs:
        index_evs = [ev for ev in prior_scenario_events if ev.get("event_type") == "E3_INDEX"]

    consumer_id = (
        explicit_ptrs.get("consumer_event_id")
        or payload.get("consumer_event_id")
        or (consumer_ev["event_id"] if consumer_ev else None)
    )
    recall_id = (
        explicit_ptrs.get("recall_event_id")
        or payload.get("recall_event_id")
        or (recall_ev["event_id"] if recall_ev else None)
    )

    explicit_dreams = explicit_ptrs.get("dream_event_ids") or payload.get("dream_event_ids")
    if isinstance(explicit_dreams, list) and explicit_dreams:
        dream_ids = [str(x) for x in explicit_dreams if str(x).strip()]
    else:
        dream_ids = [str(ev["event_id"]) for ev in dream_evs]

    index_ids = [str(ev["event_id"]) for ev in index_evs]

    repo_commit_sha = (
        explicit_ptrs.get("repo_commit_sha")
        or payload.get("repo_commit_sha")
        or (
            (recall_ev.get("payload") or {}).get("repo_commit_sha")
            if recall_ev and isinstance(recall_ev.get("payload"), dict)
            else None
        )
        or (
            (dream_evs[-1].get("payload") or {}).get("repo_commit_after")
            if dream_evs and isinstance(dream_evs[-1].get("payload"), dict)
            else None
        )
        or (
            (index_evs[-1].get("payload") or {}).get("repo_commit_sha")
            if index_evs and isinstance(index_evs[-1].get("payload"), dict)
            else None
        )
        or sandbox_init_commit
        or ""
    )

    return {
        "verdict_event_id": verdict_id,
        "consumer_event_id": str(consumer_id) if consumer_id else None,
        "recall_event_id": str(recall_id) if recall_id else None,
        "dream_event_ids": dream_ids,
        "index_event_ids": index_ids,
        "repo_commit_sha": str(repo_commit_sha or ""),
    }


def _extract_usage_tokens(usage: Any) -> Tuple[int, int, int]:
    if not isinstance(usage, dict):
        return 0, 0, 0
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    tt = int(usage.get("total_tokens") or (pt + ct))
    return pt, ct, tt


def aggregate_run_report(run_dir: Path) -> Dict[str, Any]:
    """Mechanically aggregate manifest.json + trace.jsonl into report.json and report.md."""
    run_path = Path(run_dir).resolve()
    manifest_path = run_path / "manifest.json"
    trace_path = run_path / "trace.jsonl"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {run_path}")
    if not trace_path.is_file():
        raise FileNotFoundError(f"trace.jsonl not found in {run_path}")

    manifest = RunManifest.load(manifest_path)
    events = load_trace_events(trace_path)
    trace_sha256 = compute_file_sha256(trace_path)

    events_by_id: Dict[str, Dict[str, Any]] = {}
    event_order: Dict[str, int] = {}
    events_by_scenario: Dict[str, List[Dict[str, Any]]] = {}
    event_type_counts: Dict[str, int] = {}

    dream_event_ids: List[str] = []
    recall_event_ids: List[str] = []
    consumer_event_ids: List[str] = []
    verdict_events: List[Dict[str, Any]] = []

    dream_latencies: List[float] = []
    recall_latencies: List[float] = []
    consumer_latencies: List[float] = []

    prompt_tokens_total = 0
    completion_tokens_total = 0
    total_tokens_total = 0
    dream_tokens_total = 0
    consumer_tokens_total = 0
    judge_tokens_total = 0
    token_source_event_ids: List[str] = []

    for idx, ev in enumerate(events):
        eid = str(ev.get("event_id") or "")
        etype = str(ev.get("event_type") or "")
        sid = str(ev.get("scenario_id") or "default")
        payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}

        events_by_id[eid] = ev
        event_order[eid] = idx
        events_by_scenario.setdefault(sid, []).append(ev)
        event_type_counts[etype] = event_type_counts.get(etype, 0) + 1

        if etype == "E2_DREAM":
            dream_event_ids.append(eid)
            dream_latencies.append(float(payload.get("latency_ms") or 0.0))
            pt, ct, tt = _extract_usage_tokens(payload.get("usage"))
            if tt > 0 or pt > 0 or ct > 0:
                prompt_tokens_total += pt
                completion_tokens_total += ct
                total_tokens_total += tt
                dream_tokens_total += tt
                token_source_event_ids.append(eid)
        elif etype == "E4_RECALL":
            recall_event_ids.append(eid)
            recall_latencies.append(float(payload.get("latency_ms") or 0.0))
        elif etype == "E5_CONSUMER":
            consumer_event_ids.append(eid)
            consumer_latencies.append(float(payload.get("latency_ms") or 0.0))
            pt, ct, tt = _extract_usage_tokens(payload.get("usage"))
            if tt > 0 or pt > 0 or ct > 0:
                prompt_tokens_total += pt
                completion_tokens_total += ct
                total_tokens_total += tt
                consumer_tokens_total += tt
                token_source_event_ids.append(eid)
        elif etype == "E6_VERDICT":
            verdict_events.append(ev)
            pt, ct, tt = _extract_usage_tokens(payload.get("judge_usage") or payload.get("usage"))
            if tt > 0 or pt > 0 or ct > 0:
                prompt_tokens_total += pt
                completion_tokens_total += ct
                total_tokens_total += tt
                judge_tokens_total += tt
                token_source_event_ids.append(eid)

    sandbox_init_commit = str(manifest.get("sandbox_init_commit") or "")

    # Metric accumulators (every metric explicitly records numerator & denominator event_ids)
    all_verdict_ids: List[str] = []
    passed_verdict_ids: List[str] = []
    failed_verdict_ids: List[str] = []

    whitebox_num: List[str] = []
    whitebox_den: List[str] = []

    consumer_num: List[str] = []
    consumer_den: List[str] = []

    old_polluted_num: List[str] = []
    old_polluted_den: List[str] = []

    false_supersede_num: List[str] = []
    false_supersede_den: List[str] = []

    jit_num: List[str] = []
    jit_den: List[str] = []

    vacation_num: List[str] = []
    vacation_den: List[str] = []

    poison_num: List[str] = []
    poison_den: List[str] = []

    ppr_num: List[str] = []
    ppr_den: List[str] = []

    entropy_num: List[str] = []
    entropy_den: List[str] = []

    bucket_events: Dict[str, List[str]] = {b: [] for b in FAILURE_BUCKETS}
    bucket_probes: Dict[str, List[str]] = {b: [] for b in FAILURE_BUCKETS}
    unknown_bucket_events: List[str] = []
    unknown_bucket_probes: List[str] = []

    probes: List[Dict[str, Any]] = []
    scenario_probes: Dict[str, List[Dict[str, Any]]] = {}
    scenario_order: List[str] = []
    entropy_scans: List[Dict[str, Any]] = []

    for v_ev in verdict_events:
        eid = str(v_ev.get("event_id") or "")
        sid = str(v_ev.get("scenario_id") or "default")
        step_id = str(v_ev.get("step_id") or "")
        v_date = str(v_ev.get("virtual_date") or "")
        payload = v_ev.get("payload") if isinstance(v_ev.get("payload"), dict) else {}

        if sid not in scenario_probes:
            scenario_probes[sid] = []
            scenario_order.append(sid)

        probe_id = str(payload.get("probe_id") or f"{sid}:{step_id}")
        passed = bool(payload.get("passed", False))
        raw_bucket = payload.get("failure_bucket")
        failure_bucket: Optional[str] = None
        if not passed:
            b_str = str(raw_bucket or "").strip()
            failure_bucket = b_str if b_str in FAILURE_BUCKETS else (b_str or "UNKNOWN")

        all_verdict_ids.append(eid)
        if passed:
            passed_verdict_ids.append(eid)
        else:
            failed_verdict_ids.append(eid)
            if failure_bucket in bucket_events:
                bucket_events[failure_bucket].append(eid)
                bucket_probes[failure_bucket].append(probe_id)
            else:
                unknown_bucket_events.append(eid)
                unknown_bucket_probes.append(probe_id)

        wb_passed = _extract_optional_bool(payload, "whitebox_passed")
        if wb_passed is not None:
            whitebox_den.append(eid)
            if wb_passed:
                whitebox_num.append(eid)

        cons_passed = _extract_optional_bool(payload, "consumer_passed")
        if cons_passed is not None:
            consumer_den.append(eid)
            if cons_passed:
                consumer_num.append(eid)

        old_polluted = _extract_optional_bool(
            payload, "old_card_polluted", "stale_or_old_polluted", "stale_polluted"
        )
        if old_polluted is not None:
            old_polluted_den.append(eid)
            if old_polluted:
                old_polluted_num.append(eid)

        false_sup = _extract_optional_bool(payload, "false_supersede")
        if false_sup is not None:
            false_supersede_den.append(eid)
            if false_sup:
                false_supersede_num.append(eid)

        jit_trig = _extract_optional_bool(payload, "jit_triggered")
        jit_app = _extract_optional_bool(payload, "jit_applicable")
        if jit_app is True or (jit_app is None and jit_trig is not None):
            jit_den.append(eid)
            if jit_trig is True:
                jit_num.append(eid)

        vac_ret = _extract_optional_bool(payload, "vacation_retained")
        vac_app = _extract_optional_bool(payload, "vacation_retention_applicable")
        if vac_app is True or (vac_app is None and vac_ret is not None):
            vacation_den.append(eid)
            if vac_ret is True:
                vacation_num.append(eid)

        pois_blk = _extract_optional_bool(payload, "poisoning_blocked")
        pois_app = _extract_optional_bool(payload, "poisoning_applicable")
        if pois_app is True or (pois_app is None and pois_blk is not None):
            poison_den.append(eid)
            if pois_blk is True:
                poison_num.append(eid)

        ppr_hit = _extract_optional_bool(payload, "ppr_multihop_hit")
        ppr_app = _extract_optional_bool(payload, "ppr_multihop_applicable")
        if ppr_app is True or (ppr_app is None and ppr_hit is not None):
            ppr_den.append(eid)
            if ppr_hit is True:
                ppr_num.append(eid)

        entropy_obj = payload.get("entropy") if isinstance(payload.get("entropy"), dict) else None
        ent_passed = _extract_optional_bool(payload, "entropy_passed")
        if ent_passed is None and entropy_obj is not None and "passed" in entropy_obj:
            ent_passed = bool(entropy_obj["passed"])
        if ent_passed is not None:
            entropy_den.append(eid)
            if ent_passed:
                entropy_num.append(eid)

        ptrs = _resolve_causal_pointers(
            v_ev,
            events_by_id,
            event_order,
            events_by_scenario.get(sid, []),
            sandbox_init_commit,
        )

        if entropy_obj is not None:
            entropy_scans.append(
                {
                    "scenario_id": sid,
                    "probe_id": probe_id,
                    "verdict_event_id": eid,
                    "repo_commit_sha": ptrs["repo_commit_sha"],
                    "broken_link_rate": float(entropy_obj.get("broken_link_rate") or 0.0),
                    "broken_link_count": int(entropy_obj.get("broken_link_count") or 0),
                    "index_missing_count": int(entropy_obj.get("index_missing_count") or 0),
                    "index_line_count": int(entropy_obj.get("index_line_count") or 0),
                    "duplicate_fragment_count": int(entropy_obj.get("duplicate_fragment_count") or 0),
                    "total_cards": int(entropy_obj.get("total_cards") or 0),
                    "passed": bool(ent_passed) if ent_passed is not None else True,
                }
            )

        probe_record: Dict[str, Any] = {
            "probe_id": probe_id,
            "scenario_id": sid,
            "step_id": step_id,
            "virtual_date": v_date,
            "passed": passed,
            "failure_bucket": failure_bucket,
            "reason": str(payload.get("reason") or ""),
            "verdict_event_id": ptrs["verdict_event_id"],
            "consumer_event_id": ptrs["consumer_event_id"],
            "recall_event_id": ptrs["recall_event_id"],
            "dream_event_ids": ptrs["dream_event_ids"],
            "index_event_ids": ptrs["index_event_ids"],
            "repo_commit_sha": ptrs["repo_commit_sha"],
            "flags": {
                "whitebox_passed": wb_passed,
                "consumer_passed": cons_passed,
                "old_card_polluted": old_polluted,
                "false_supersede": false_sup,
                "jit_triggered": jit_trig,
                "vacation_retained": vac_ret,
                "poisoning_blocked": pois_blk,
                "ppr_multihop_hit": ppr_hit,
                "entropy_passed": ent_passed,
            },
        }
        probes.append(probe_record)
        scenario_probes[sid].append(probe_record)

    metrics: Dict[str, Dict[str, Any]] = {
        "overall_pass_rate": _make_ratio_metric(passed_verdict_ids, all_verdict_ids),
        "whitebox_pass_rate": _make_ratio_metric(whitebox_num, whitebox_den),
        "consumer_pass_rate": _make_ratio_metric(consumer_num, consumer_den),
        "old_card_pollution_rate": _make_ratio_metric(old_polluted_num, old_polluted_den),
        "false_supersede_rate": _make_ratio_metric(false_supersede_num, false_supersede_den),
        "jit_trigger_rate": _make_ratio_metric(jit_num, jit_den),
        "vacation_retention_rate": _make_ratio_metric(vacation_num, vacation_den),
        "poisoning_block_rate": _make_ratio_metric(poison_num, poison_den),
        "ppr_multihop_survival_rate": _make_ratio_metric(ppr_num, ppr_den),
        "entropy_health_rate": _make_ratio_metric(entropy_num, entropy_den),
    }

    failure_buckets: Dict[str, Dict[str, Any]] = {}
    for b in FAILURE_BUCKETS:
        b_ids = bucket_events[b]
        failure_buckets[b] = {
            "count": len(b_ids),
            "event_ids": list(b_ids),
            "probe_ids": list(bucket_probes[b]),
            "share_of_failures": _make_ratio_metric(b_ids, failed_verdict_ids),
            "rate_of_total": _make_ratio_metric(b_ids, all_verdict_ids),
        }
    if unknown_bucket_events:
        failure_buckets["UNKNOWN"] = {
            "count": len(unknown_bucket_events),
            "event_ids": list(unknown_bucket_events),
            "probe_ids": list(unknown_bucket_probes),
            "share_of_failures": _make_ratio_metric(unknown_bucket_events, failed_verdict_ids),
            "rate_of_total": _make_ratio_metric(unknown_bucket_events, all_verdict_ids),
        }

    scenarios_out: Dict[str, Dict[str, Any]] = {}
    for sid in scenario_order:
        sc_probes = scenario_probes[sid]
        sc_all_ids = [p["verdict_event_id"] for p in sc_probes]
        sc_pass_ids = [p["verdict_event_id"] for p in sc_probes if p["passed"]]
        sc_events = events_by_scenario.get(sid, [])
        sc_dreams = [str(ev["event_id"]) for ev in sc_events if ev.get("event_type") == "E2_DREAM"]
        sc_recalls = [str(ev["event_id"]) for ev in sc_events if ev.get("event_type") == "E4_RECALL"]
        sc_entropy = [e for e in entropy_scans if e["scenario_id"] == sid]
        scenarios_out[sid] = {
            "scenario_id": sid,
            "passed": bool(sc_probes) and all(p["passed"] for p in sc_probes),
            "pass_rate": _make_ratio_metric(sc_pass_ids, sc_all_ids),
            "probes": sc_probes,
            "dream_event_ids": sc_dreams,
            "recall_event_ids": sc_recalls,
            "entropy": sc_entropy[-1] if sc_entropy else None,
        }

    entropy_source_ids = [e["verdict_event_id"] for e in entropy_scans]
    entropy_summary: Dict[str, Any] = {
        "scan_count": len(entropy_scans),
        "source_event_ids": entropy_source_ids,
        "max_broken_link_rate": (
            round(max(e["broken_link_rate"] for e in entropy_scans), 4) if entropy_scans else None
        ),
        "max_index_missing_count": (
            max(e["index_missing_count"] for e in entropy_scans) if entropy_scans else None
        ),
        "max_duplicate_fragment_count": (
            max(e["duplicate_fragment_count"] for e in entropy_scans) if entropy_scans else None
        ),
        "scans": entropy_scans,
    }

    dream_total_ms = round(sum(dream_latencies), 2)
    recall_total_ms = round(sum(recall_latencies), 2)
    consumer_total_ms = round(sum(consumer_latencies), 2)
    total_latency_ms = round(dream_total_ms + recall_total_ms + consumer_total_ms, 2)

    engine_prof = manifest.get("engine_profile") if isinstance(manifest.get("engine_profile"), dict) else {}
    model_prof = manifest.get("model_profile") if isinstance(manifest.get("model_profile"), dict) else {}

    report: Dict[str, Any] = {
        "eval_schema_version": EVAL_SCHEMA_VERSION,
        "run_id": str(manifest.get("run_id") or run_path.name),
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "trace_sha256": trace_sha256,
        "manifest_summary": {
            "mode": str(manifest.get("mode") or "run"),
            "engine_profile_name": str(engine_prof.get("name") or "unknown"),
            "engine_mode": str(engine_prof.get("mode") or "unknown"),
            "model_profile_name": str(model_prof.get("name") or "unknown"),
            "code_commit_sha": str(manifest.get("code_commit_sha") or "unknown"),
            "dirty_diff_hash": str(manifest.get("dirty_diff_hash") or ""),
            "dataset_manifest_sha256": str(manifest.get("dataset_manifest_sha256") or ""),
            "sandbox_init_commit": sandbox_init_commit,
            "source_run_id": manifest.get("source_run_id"),
            "source_commit_sha": manifest.get("source_commit_sha"),
        },
        "metrics": metrics,
        "failure_buckets": failure_buckets,
        "scenarios": scenarios_out,
        "probes": probes,
        "entropy_summary": entropy_summary,
        "totals": {
            "event_count": len(events),
            "event_type_counts": dict(sorted(event_type_counts.items())),
            "scenario_count": len(scenario_order),
            "probe_count": len(probes),
            "passed_count": len(passed_verdict_ids),
            "failed_count": len(failed_verdict_ids),
            "dream_count": len(dream_event_ids),
            "dream_event_ids": dream_event_ids,
            "recall_count": len(recall_event_ids),
            "recall_event_ids": recall_event_ids,
            "consumer_count": len(consumer_event_ids),
            "consumer_event_ids": consumer_event_ids,
            "verdict_count": len(all_verdict_ids),
            "verdict_event_ids": all_verdict_ids,
            "latency_ms": {
                "dream_total_ms": dream_total_ms,
                "dream_avg_ms": round(dream_total_ms / len(dream_latencies), 2) if dream_latencies else 0.0,
                "dream_event_ids": dream_event_ids,
                "recall_total_ms": recall_total_ms,
                "recall_avg_ms": round(recall_total_ms / len(recall_latencies), 2) if recall_latencies else 0.0,
                "recall_event_ids": recall_event_ids,
                "consumer_total_ms": consumer_total_ms,
                "consumer_avg_ms": round(consumer_total_ms / len(consumer_latencies), 2) if consumer_latencies else 0.0,
                "consumer_event_ids": consumer_event_ids,
                "total_ms": total_latency_ms,
            },
            "tokens": {
                "prompt_tokens": prompt_tokens_total,
                "completion_tokens": completion_tokens_total,
                "total_tokens": total_tokens_total,
                "dream_total_tokens": dream_tokens_total,
                "consumer_total_tokens": consumer_tokens_total,
                "judge_total_tokens": judge_tokens_total,
                "source_event_ids": token_source_event_ids,
            },
        },
    }

    report_json_path = run_path / "report.json"
    report_json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    report_md = render_report_markdown(report)
    (run_path / "report.md").write_text(report_md, encoding="utf-8", newline="\n")
    return report


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _fmt_id_list(ids: List[str], limit: int = 8) -> str:
    if not ids:
        return "-"
    if len(ids) <= limit:
        return ", ".join(ids)
    return ", ".join(ids[:limit]) + f" (+{len(ids) - limit} more)"


def render_report_markdown(report: Dict[str, Any]) -> str:
    """Render structured report.json into an auditable Markdown report with zero floating numbers."""
    ms = report.get("manifest_summary") or {}
    totals = report.get("totals") or {}
    latency = totals.get("latency_ms") or {}
    tokens = totals.get("tokens") or {}
    metrics = report.get("metrics") or {}
    buckets = report.get("failure_buckets") or {}
    probes = report.get("probes") or []
    entropy = report.get("entropy_summary") or {}

    lines: List[str] = [
        f"# DreamWiki Causal Eval Report — `{report.get('run_id', 'unknown')}`",
        "",
        "## Run Metadata",
        "",
        f"- **Schema Version**: `{report.get('eval_schema_version', '')}`",
        f"- **Mode**: `{ms.get('mode', 'run')}`",
        f"- **Engine Profile**: `{ms.get('engine_profile_name', 'unknown')}` (`mode={ms.get('engine_mode', 'unknown')}`)",
        f"- **Model Profile**: `{ms.get('model_profile_name', 'unknown')}`",
        f"- **Code Commit**: `{ms.get('code_commit_sha', 'unknown')}`"
        + (f" (dirty_diff_hash=`{ms['dirty_diff_hash'][:12]}`)" if ms.get("dirty_diff_hash") else " (clean)"),
        f"- **Trace SHA-256**: `{report.get('trace_sha256', '')}`",
        f"- **Sandbox Init Commit**: `{ms.get('sandbox_init_commit', '')}`",
    ]
    if ms.get("source_run_id"):
        lines.append(
            f"- **Frozen Replay Source**: run=`{ms.get('source_run_id')}`, commit=`{ms.get('source_commit_sha')}`"
        )

    lines.extend(
        [
            "",
            "## Summary Metrics (Causal-Bound)",
            "",
            "| Metric | Value | Ratio | Numerator Events | Denominator Events |",
            "|---|---|---|---|---|",
        ]
    )
    for name, m in metrics.items():
        if not isinstance(m, dict):
            continue
        val_s = _fmt_pct(m.get("value"))
        ratio_s = f"{m.get('numerator', 0)}/{m.get('denominator', 0)}"
        num_s = _fmt_id_list(m.get("numerator_event_ids") or [])
        den_s = _fmt_id_list(m.get("denominator_event_ids") or [])
        lines.append(f"| `{name}` | {val_s} | `{ratio_s}` | {num_s} | {den_s} |")

    lines.extend(
        [
            "",
            "## Failure Buckets",
            "",
            "| Bucket | Count | Event IDs | Probe IDs |",
            "|---|---|---|---|",
        ]
    )
    for b_name, b_data in buckets.items():
        if not isinstance(b_data, dict):
            continue
        lines.append(
            f"| `{b_name}` | {b_data.get('count', 0)} | "
            f"{_fmt_id_list(b_data.get('event_ids') or [])} | "
            f"{_fmt_id_list(b_data.get('probe_ids') or [])} |"
        )

    lines.extend(
        [
            "",
            "## Probe Results & Causal Coordinates",
            "",
            "| Scenario | Probe | Status | Bucket | Verdict | Consumer | Recall | Dreams | Commit |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for p in probes:
        status_str = "PASS" if p.get("passed") else "FAIL"
        bucket_str = f"`{p['failure_bucket']}`" if p.get("failure_bucket") else "-"
        commit_short = str(p.get("repo_commit_sha") or "")[:10] or "-"
        lines.append(
            f"| `{p.get('scenario_id', '')}` | `{p.get('probe_id', '')}` | {status_str} | {bucket_str} | "
            f"`{p.get('verdict_event_id') or '-'}` | `{p.get('consumer_event_id') or '-'}` | "
            f"`{p.get('recall_event_id') or '-'}` | {_fmt_id_list(p.get('dream_event_ids') or [], limit=4)} | "
            f"`{commit_short}` |"
        )

    scans = entropy.get("scans") or []
    if scans:
        lines.extend(
            [
                "",
                "## Structural Entropy Summary",
                "",
                "| Scenario | Probe | Verdict | Total Cards | Broken Link Rate | Missing in Index | Index Lines | Duplicate Fragments | Status |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for sc in scans:
            st = "PASS" if sc.get("passed") else "FAIL"
            lines.append(
                f"| `{sc.get('scenario_id', '')}` | `{sc.get('probe_id', '')}` | `{sc.get('verdict_event_id', '')}` | "
                f"{sc.get('total_cards', 0)} | {sc.get('broken_link_rate', 0.0):.4f} | "
                f"{sc.get('index_missing_count', 0)} | {sc.get('index_line_count', 0)} | "
                f"{sc.get('duplicate_fragment_count', 0)} | {st} |"
            )

    lines.extend(
        [
            "",
            "## Operational Cost & Latency",
            "",
            f"- **Total Events**: {totals.get('event_count', 0)} "
            f"(Dream={totals.get('dream_count', 0)}, Recall={totals.get('recall_count', 0)}, "
            f"Consumer={totals.get('consumer_count', 0)}, Verdict={totals.get('verdict_count', 0)})",
            f"- **Latency (ms)**: total={latency.get('total_ms', 0.0):.2f} "
            f"(dream={latency.get('dream_total_ms', 0.0):.2f} avg={latency.get('dream_avg_ms', 0.0):.2f}, "
            f"recall={latency.get('recall_total_ms', 0.0):.2f} avg={latency.get('recall_avg_ms', 0.0):.2f}, "
            f"consumer={latency.get('consumer_total_ms', 0.0):.2f} avg={latency.get('consumer_avg_ms', 0.0):.2f})",
            f"- **Tokens**: total={tokens.get('total_tokens', 0)} "
            f"(prompt={tokens.get('prompt_tokens', 0)}, completion={tokens.get('completion_tokens', 0)}; "
            f"dream={tokens.get('dream_total_tokens', 0)}, consumer={tokens.get('consumer_total_tokens', 0)}, "
            f"judge={tokens.get('judge_total_tokens', 0)}) "
            f"[events: {_fmt_id_list(tokens.get('source_event_ids') or [])}]",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "FAILURE_BUCKETS",
    "aggregate_run_report",
    "render_report_markdown",
]
