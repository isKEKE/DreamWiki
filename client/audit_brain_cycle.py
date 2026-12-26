#!/usr/bin/env python3
"""Gate 3 — 7-Day Brain Metabolism Cycle Before/After Comparator (Zero Privacy Prose).

Combines:
  1. Frozen Day-0 server baseline snapshot (`POST /audit/baseline`)
  2. Live server telemetry (`GET /audit/telemetry`) & health X-Ray (`GET /audit/health`)
  3. Optional client session telemetry JSON (`client/audit_session_recall.py --out-json ...`)

Outputs deterministic Delta metrics (L1/L3 hit share, card CTR, P50/P95 recall latency,
orphan ratios, supersedes count, L0 line budget) with zero private prose exported.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_baseline_snapshot(path: Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != "dreamwiki.brain_baseline.v1":
        raise ValueError(f"Invalid brain baseline snapshot schema in {path}")
    return data


def _http_get_json(hub_url: str, route: str, *, api_token: str = "", timeout: float = 15.0) -> Dict[str, Any]:
    url = f"{hub_url.rstrip('/')}{route}"
    headers = {"Accept": "application/json"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def fetch_server_telemetry(hub_url: str, *, days: int = 7, api_token: str = "") -> Dict[str, Any]:
    return _http_get_json(hub_url, f"/audit/telemetry?days={max(1, int(days))}", api_token=api_token)


def fetch_server_health(hub_url: str, *, api_token: str = "") -> Dict[str, Any]:
    return _http_get_json(hub_url, "/audit/health", api_token=api_token)


def _delta(after_val: float, before_val: float, ndigits: int = 4) -> float:
    return round(float(after_val) - float(before_val), ndigits)


def compare_brain_cycles(
    baseline: Dict[str, Any],
    current_telemetry: Dict[str, Any],
    *,
    current_health: Optional[Dict[str, Any]] = None,
    baseline_client: Optional[Dict[str, Any]] = None,
    current_client: Optional[Dict[str, Any]] = None,
    min_samples: int = 20,
) -> Dict[str, Any]:
    """Compute privacy-safe Before vs After 7-day cycle deltas and health verdict."""
    b_tel = baseline.get("telemetry") or {}
    b_rec = b_tel.get("recalls") or {}
    b_cs = b_tel.get("card_stats") or {}
    b_corp = baseline.get("corpus") or {}

    c_rec = (current_telemetry or {}).get("recalls") or {}
    c_cs = (current_telemetry or {}).get("card_stats") or {}
    b_tiered = b_tel.get("tiered_ctr") or {}
    c_tiered = (current_telemetry or {}).get("tiered_ctr") or {}

    def _bucket_pair(src: Dict[str, Any], group: str, key: str) -> Dict[str, Any]:
        g = (src.get(group) or {}).get(key) or {}
        return {
            "exposures": int(g.get("exposures", 0) or 0),
            "reads": int(g.get("reads", 0) or 0),
            "ctr": float(g.get("ctr", 0.0) or 0.0),
        }

    tiered_ctr_summary = {
        "high_before": _bucket_pair(b_tiered, "by_confidence", "high"),
        "high_after": _bucket_pair(c_tiered, "by_confidence", "high"),
        "weak_before": _bucket_pair(b_tiered, "by_confidence", "weak"),
        "weak_after": _bucket_pair(c_tiered, "by_confidence", "weak"),
        "full_before": _bucket_pair(b_tiered, "by_source", "full"),
        "full_after": _bucket_pair(c_tiered, "by_source", "full"),
        "clause_before": _bucket_pair(b_tiered, "by_source", "clause"),
        "clause_after": _bucket_pair(c_tiered, "by_source", "clause"),
        "by_cal_vec_after": {
            band: _bucket_pair(c_tiered, "by_cal_vec", band)
            for band in ("<0.35", "0.35-0.43", "0.43-0.55", ">=0.55", "fts_only")
        },
        "total_high_hits_after": int(c_rec.get("total_high_hits", 0) or 0),
        "total_weak_hits_after": int(c_rec.get("total_weak_hits", 0) or 0),
        "total_clause_hits_after": int(c_rec.get("total_clause_hits", 0) or 0),
        "total_full_hits_after": int(c_rec.get("total_full_hits", 0) or 0),
    }

    min_sample_guard = max(1, int(min_samples))
    active_before = int(b_rec.get("active", 0))
    active_after = int(c_rec.get("active", 0))
    telemetry_sufficient = active_before >= min_sample_guard and active_after >= min_sample_guard

    def _direct_read_share(cs: Dict[str, Any]) -> float:
        if "direct_read_share" in cs:
            return float(cs.get("direct_read_share") or 0.0)
        tot = int(cs.get("total_read_hits") or 0)
        direct = int(cs.get("direct_read_hits") or 0)
        return round(direct / tot, 4) if tot > 0 else 0.0

    b_direct_share = _direct_read_share(b_cs)
    c_direct_share = _direct_read_share(c_cs)

    recall_deltas = {
        "l1_share_before": float(b_rec.get("l1_share", 0.0)),
        "l1_share_after": float(c_rec.get("l1_share", 0.0)),
        "l1_share_delta": _delta(c_rec.get("l1_share", 0.0), b_rec.get("l1_share", 0.0)),
        "l3_share_before": float(b_rec.get("l3_share", 0.0)),
        "l3_share_after": float(c_rec.get("l3_share", 0.0)),
        "l3_share_delta": _delta(c_rec.get("l3_share", 0.0), b_rec.get("l3_share", 0.0)),
        "overall_ctr_before": float(b_cs.get("overall_ctr", 0.0)),
        "overall_ctr_after": float(c_cs.get("overall_ctr", 0.0)),
        "overall_ctr_delta": _delta(c_cs.get("overall_ctr", 0.0), b_cs.get("overall_ctr", 0.0)),
        "pointer_ctr_before": float(b_cs.get("pointer_ctr", 0.0)),
        "pointer_ctr_after": float(c_cs.get("pointer_ctr", 0.0)),
        "pointer_ctr_delta": _delta(c_cs.get("pointer_ctr", 0.0), b_cs.get("pointer_ctr", 0.0)),
        "direct_read_share_before": b_direct_share,
        "direct_read_share_after": c_direct_share,
        "direct_read_share_delta": _delta(c_direct_share, b_direct_share),
        "latency_p50_before_ms": float(b_rec.get("latency_p50_ms", 0.0)),
        "latency_p50_after_ms": float(c_rec.get("latency_p50_ms", 0.0)),
        "latency_p50_delta_ms": _delta(c_rec.get("latency_p50_ms", 0.0), b_rec.get("latency_p50_ms", 0.0), 2),
        "latency_p95_before_ms": float(b_rec.get("latency_p95_ms", 0.0)),
        "latency_p95_after_ms": float(c_rec.get("latency_p95_ms", 0.0)),
        "latency_p95_delta_ms": _delta(c_rec.get("latency_p95_ms", 0.0), b_rec.get("latency_p95_ms", 0.0), 2),
        "latency_mean_before_ms": float(b_rec.get("latency_mean_ms", 0.0)),
        "latency_mean_after_ms": float(c_rec.get("latency_mean_ms", 0.0)),
        "active_recalls_before": active_before,
        "active_recalls_after": active_after,
        "min_samples": min_sample_guard,
        "telemetry_sufficient": telemetry_sufficient,
    }

    corpus_deltas: Dict[str, Any] = {}
    if current_health:
        ch_corp = current_health.get("corpus") or {}
        ch_l0 = current_health.get("l0_audit") or {}
        corpus_deltas = {
            "active_l1_before": int(b_corp.get("active_l1_count", 0)),
            "active_l1_after": int(ch_corp.get("active_l1_cards", 0)),
            "active_l1_delta": int(ch_corp.get("active_l1_cards", 0)) - int(b_corp.get("active_l1_count", 0)),
            "episodes_before": int(b_corp.get("episode_count", 0)),
            "episodes_after": int(ch_corp.get("episodes", 0)),
            "episodes_delta": int(ch_corp.get("episodes", 0)) - int(b_corp.get("episode_count", 0)),
            "orphan_l1_before": int(b_corp.get("orphan_l1_count", 0)),
            "orphan_l1_after": int(ch_corp.get("orphan_l1_count", 0)),
            "orphan_l1_delta": int(ch_corp.get("orphan_l1_count", 0)) - int(b_corp.get("orphan_l1_count", 0)),
            "orphan_episode_after": int(ch_corp.get("orphan_episode_count", 0)),
            "orphan_episode_ratio_after": float(ch_corp.get("orphan_episode_ratio", 0.0)),
            "supersedes_before": int(b_corp.get("supersedes_count", 0)),
            "supersedes_after": int(ch_corp.get("supersedes_edge_count", 0)),
            "supersedes_delta": int(ch_corp.get("supersedes_edge_count", 0)) - int(b_corp.get("supersedes_count", 0)),
            "l0_lines_before": int(b_corp.get("l0_line_count", 0)),
            "l0_lines_after": int(ch_l0.get("line_count", 0)),
            "actionable_findings_after": int(current_health.get("actionable_findings_count", 0)),
        }

    client_deltas: Dict[str, Any] = {}
    if baseline_client and current_client:
        b_avg_kb = float(baseline_client.get("avg_recall_kb", 0.0))
        c_avg_kb = float(current_client.get("avg_recall_kb", 0.0))
        b_mcp = int(baseline_client.get("mcp_memory_calls", 0))
        c_mcp = int(current_client.get("mcp_memory_calls", 0))
        b_dr = float(baseline_client.get("direct_read_ratio", 0.0))
        c_dr = float(current_client.get("direct_read_ratio", 0.0))
        client_deltas = {
            "avg_recall_kb_before": b_avg_kb,
            "avg_recall_kb_after": c_avg_kb,
            "avg_recall_kb_delta": _delta(c_avg_kb, b_avg_kb, 3),
            "mcp_memory_calls_before": b_mcp,
            "mcp_memory_calls_after": c_mcp,
            "mcp_memory_calls_delta": c_mcp - b_mcp,
            "direct_read_ratio_before": b_dr,
            "direct_read_ratio_after": c_dr,
            "direct_read_ratio_delta": _delta(c_dr, b_dr, 4),
        }

    signals: List[str] = []
    warnings: List[str] = []
    notes: List[str] = []
    if telemetry_sufficient:
        if recall_deltas["l3_share_delta"] < -0.05:
            signals.append(f"L3 pointer dominance reduced ({recall_deltas['l3_share_before']:.1%} -> {recall_deltas['l3_share_after']:.1%})")
        if recall_deltas["overall_ctr_delta"] > 0.02:
            signals.append(f"Card CTR improved ({recall_deltas['overall_ctr_before']:.1%} -> {recall_deltas['overall_ctr_after']:.1%})")
        elif recall_deltas["overall_ctr_delta"] < -0.05:
            warnings.append(f"Card CTR dropped ({recall_deltas['overall_ctr_before']:.1%} -> {recall_deltas['overall_ctr_after']:.1%})")
        if recall_deltas["latency_p95_delta_ms"] > 50.0 and recall_deltas["latency_p95_after_ms"] > 120.0:
            warnings.append(f"Recall P95 latency rose by +{recall_deltas['latency_p95_delta_ms']:.1f}ms")
    else:
        notes.append(
            f"Telemetry sample size below minimum guard (baseline_active={active_before}, "
            f"current_active={active_after}, min_samples={min_sample_guard}); recall share, "
            "CTR, and P95 latency deltas are reported for observation only."
        )
    if corpus_deltas and corpus_deltas.get("orphan_l1_delta", 0) > 2:
        warnings.append(f"Orphan L1 cards increased by +{corpus_deltas['orphan_l1_delta']}")

    if warnings:
        verdict = "regressed"
    elif not telemetry_sufficient:
        verdict = "insufficient_data"
    elif signals:
        verdict = "improved"
    else:
        verdict = "stable"

    md = [
        "# DreamWiki Gate 3 — 7-Day Brain Metabolism Cycle Report",
        "",
        f"- **Baseline Captured**: `{baseline.get('captured_at', 'unknown')}` (label=`{baseline.get('label', '')}`)",
        f"- **Comparison Generated**: `{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}`",
        f"- **Cycle Verdict**: `{verdict.upper()}`",
        "",
        "## Online Recall & CTR Telemetry",
        f"- Active Recalls: {active_before} -> {active_after} (min_samples={min_sample_guard})",
        f"- L1 Hit Share: {recall_deltas['l1_share_before']:.1%} -> {recall_deltas['l1_share_after']:.1%} ({recall_deltas['l1_share_delta']:+.1%})",
        f"- L3 Hit Share: {recall_deltas['l3_share_before']:.1%} -> {recall_deltas['l3_share_after']:.1%} ({recall_deltas['l3_share_delta']:+.1%})",
        f"- Card CTR (overall / pointer): {recall_deltas['overall_ctr_before']:.1%}/{recall_deltas['pointer_ctr_before']:.1%} -> "
        f"{recall_deltas['overall_ctr_after']:.1%}/{recall_deltas['pointer_ctr_after']:.1%} ({recall_deltas['overall_ctr_delta']:+.1%})",
        f"- Direct Read Share (autonomous pull): {recall_deltas['direct_read_share_before']:.1%} -> "
        f"{recall_deltas['direct_read_share_after']:.1%} ({recall_deltas['direct_read_share_delta']:+.1%})",
        f"- Recall Latency P50 / P95 / Mean: {recall_deltas['latency_p50_before_ms']:.1f}/{recall_deltas['latency_p95_before_ms']:.1f}/{recall_deltas['latency_mean_before_ms']:.1f} ms -> "
        f"{recall_deltas['latency_p50_after_ms']:.1f}/{recall_deltas['latency_p95_after_ms']:.1f}/{recall_deltas['latency_mean_after_ms']:.1f} ms",
        "",
    ]
    if c_tiered or tiered_ctr_summary["total_high_hits_after"] or tiered_ctr_summary["total_weak_hits_after"]:
        ha = tiered_ctr_summary["high_after"]
        wa = tiered_ctr_summary["weak_after"]
        fa = tiered_ctr_summary["full_after"]
        ca = tiered_ctr_summary["clause_after"]
        md.extend(
            [
                "## Tiered Confidence & Clause CTR (v4.3)",
                f"- Confidence Tier CTR — High: {ha['reads']}/{ha['exposures']} ({ha['ctr']:.1%}) | "
                f"Weak [MemPtr?]: {wa['reads']}/{wa['exposures']} ({wa['ctr']:.1%})",
                f"- Match Source CTR — Full: {fa['reads']}/{fa['exposures']} ({fa['ctr']:.1%}) | "
                f"Clause-MaxSim: {ca['reads']}/{ca['exposures']} ({ca['ctr']:.1%})",
                "- Semantic `cal_vec` Bands: "
                + ", ".join(
                    f"`{b}`={v['reads']}/{v['exposures']} ({v['ctr']:.0%})"
                    for b, v in tiered_ctr_summary["by_cal_vec_after"].items()
                ),
                "",
            ]
        )
    if corpus_deltas:
        md.extend(
            [
                "## Brain Structure Health",
                f"- Active L1 Cards: {corpus_deltas['active_l1_before']} -> {corpus_deltas['active_l1_after']} ({corpus_deltas['active_l1_delta']:+d})",
                f"- Episodes: {corpus_deltas['episodes_before']} -> {corpus_deltas['episodes_after']} ({corpus_deltas['episodes_delta']:+d})",
                f"- Orphan L1 / Orphan Episode Ratio: {corpus_deltas['orphan_l1_after']} / {corpus_deltas['orphan_episode_ratio_after']:.1%}",
                f"- Supersedes Edges: {corpus_deltas['supersedes_before']} -> {corpus_deltas['supersedes_after']} ({corpus_deltas['supersedes_delta']:+d})",
                f"- L0 Lines: {corpus_deltas['l0_lines_before']} -> {corpus_deltas['l0_lines_after']}",
                "",
            ]
        )
    if notes:
        md.append("## Sample Size / Observation Notes")
        md.extend(f"- {n}" for n in notes)
        md.append("")
    if signals:
        md.append("## Positive Signals")
        md.extend(f"- {s}" for s in signals)
        md.append("")
    if warnings:
        md.append("## Regression Warnings")
        md.extend(f"- {w}" for w in warnings)
        md.append("")

    return {
        "schema_version": "dreamwiki.cycle_audit.v1",
        "zero_privacy_prose": True,
        "verdict": verdict,
        "baseline_captured_at": baseline.get("captured_at"),
        "recall_deltas": recall_deltas,
        "tiered_ctr_summary": tiered_ctr_summary,
        "corpus_deltas": corpus_deltas,
        "client_deltas": client_deltas,
        "notes": notes,
        "signals": signals,
        "warnings": warnings,
        "markdown": "\n".join(md),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 3: 7-day DreamWiki brain metabolism cycle comparator")
    parser.add_argument("--baseline", required=True, help="Path to frozen Day-0 brain_baseline_*.json")
    parser.add_argument("--hub-url", default=os.environ.get("DREAMWIKI_HUB_URL", "http://192.168.1.100:8788"))
    parser.add_argument("--api-token", default=os.environ.get("MEMORY_API_TOKEN", ""))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--min-samples", type=int, default=20, help="Minimum active recalls in both baseline and current windows before judging telemetry regressions")
    parser.add_argument("--baseline-client-json", default=None)
    parser.add_argument("--current-client-json", default=None)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--dry-check", action="store_true", help="Validate baseline schema locally without calling server")
    args = parser.parse_args(argv)

    baseline = load_baseline_snapshot(Path(args.baseline))
    if args.dry_check:
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_check": True,
                    "schema_version": baseline.get("schema_version"),
                    "captured_at": baseline.get("captured_at"),
                    "active_l1_count": (baseline.get("corpus") or {}).get("active_l1_count", 0),
                    "zero_privacy_prose": baseline.get("zero_privacy_prose", False),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    cur_tel = fetch_server_telemetry(args.hub_url, days=args.days, api_token=args.api_token)
    cur_health = fetch_server_health(args.hub_url, api_token=args.api_token)
    b_cli = json.loads(Path(args.baseline_client_json).read_text(encoding="utf-8")) if args.baseline_client_json else None
    c_cli = json.loads(Path(args.current_client_json).read_text(encoding="utf-8")) if args.current_client_json else None

    report = compare_brain_cycles(
        baseline,
        cur_tel,
        current_health=cur_health,
        baseline_client=b_cli,
        current_client=c_cli,
        min_samples=args.min_samples,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["markdown"])
    return 0 if report["verdict"] != "regressed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
