"""Version regression diff engine comparing two immutable causal evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .report import FAILURE_BUCKETS, aggregate_run_report
from .trace import RunManifest


def _load_or_build_report(run_dir: Path) -> Dict[str, Any]:
    report_path = run_dir / "report.json"
    if report_path.is_file():
        parsed = json.loads(report_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return parsed
    return aggregate_run_report(run_dir)


def _metric_ratio_str(metric: Optional[Dict[str, Any]]) -> str:
    if not isinstance(metric, dict):
        return "0/0"
    return f"{int(metric.get('numerator') or 0)}/{int(metric.get('denominator') or 0)}"


def compare_runs(baseline_dir: Path, candidate_dir: Path) -> Dict[str, Any]:
    """Compare baseline and candidate run bundles for metric deltas, regressions, and costs."""
    base_path = Path(baseline_dir).resolve()
    cand_path = Path(candidate_dir).resolve()

    base_manifest = RunManifest.load(base_path / "manifest.json")
    cand_manifest = RunManifest.load(cand_path / "manifest.json")
    base_report = _load_or_build_report(base_path)
    cand_report = _load_or_build_report(cand_path)

    same_dataset_manifest = base_manifest.get("dataset_manifest") == cand_manifest.get("dataset_manifest")
    same_model_profile = base_manifest.get("model_profile") == cand_manifest.get("model_profile")
    same_code_commit = (
        base_manifest.get("code_commit_sha") == cand_manifest.get("code_commit_sha")
        and base_manifest.get("dirty_diff_hash") == cand_manifest.get("dirty_diff_hash")
    )
    same_engine_profile = base_manifest.get("engine_profile") == cand_manifest.get("engine_profile")

    comparability_warnings: List[str] = []
    if not same_dataset_manifest:
        comparability_warnings.append("dataset_manifest_mismatch")
    if not same_model_profile:
        comparability_warnings.append("model_profile_mismatch")
    if not same_code_commit:
        comparability_warnings.append("code_commit_or_dirty_diff_mismatch")

    base_metrics = base_report.get("metrics") if isinstance(base_report.get("metrics"), dict) else {}
    cand_metrics = cand_report.get("metrics") if isinstance(cand_report.get("metrics"), dict) else {}
    metric_keys = list(dict.fromkeys(list(base_metrics.keys()) + list(cand_metrics.keys())))

    metric_deltas: Dict[str, Dict[str, Any]] = {}
    for key in metric_keys:
        bm = base_metrics.get(key) if isinstance(base_metrics.get(key), dict) else {}
        cm = cand_metrics.get(key) if isinstance(cand_metrics.get(key), dict) else {}
        b_val = bm.get("value")
        c_val = cm.get("value")
        delta = (
            round(float(c_val) - float(b_val), 4)
            if (b_val is not None and c_val is not None)
            else None
        )
        metric_deltas[key] = {
            "baseline": b_val,
            "candidate": c_val,
            "delta": delta,
            "baseline_ratio": _metric_ratio_str(bm),
            "candidate_ratio": _metric_ratio_str(cm),
        }

    base_probes_list = base_report.get("probes") if isinstance(base_report.get("probes"), list) else []
    cand_probes_list = cand_report.get("probes") if isinstance(cand_report.get("probes"), list) else []

    base_probe_map: Dict[str, Dict[str, Any]] = {
        str(p.get("probe_id") or f"{p.get('scenario_id')}:{p.get('step_id')}"): p
        for p in base_probes_list
        if isinstance(p, dict)
    }
    cand_probe_map: Dict[str, Dict[str, Any]] = {
        str(p.get("probe_id") or f"{p.get('scenario_id')}:{p.get('step_id')}"): p
        for p in cand_probes_list
        if isinstance(p, dict)
    }

    all_probe_ids = list(dict.fromkeys(list(base_probe_map.keys()) + list(cand_probe_map.keys())))
    newly_passed_probes: List[Dict[str, Any]] = []
    newly_regressed_probes: List[Dict[str, Any]] = []
    unchanged_pass_count = 0
    unchanged_fail_count = 0
    only_in_baseline_probes: List[str] = []
    only_in_candidate_probes: List[str] = []

    for pid in all_probe_ids:
        bp = base_probe_map.get(pid)
        cp = cand_probe_map.get(pid)
        if bp is None:
            only_in_candidate_probes.append(pid)
            continue
        if cp is None:
            only_in_baseline_probes.append(pid)
            continue

        b_pass = bool(bp.get("passed", False))
        c_pass = bool(cp.get("passed", False))
        if not b_pass and c_pass:
            newly_passed_probes.append(
                {
                    "probe_id": pid,
                    "scenario_id": str(cp.get("scenario_id") or bp.get("scenario_id") or ""),
                    "step_id": str(cp.get("step_id") or bp.get("step_id") or ""),
                    "baseline_bucket": bp.get("failure_bucket"),
                    "baseline_verdict_event_id": bp.get("verdict_event_id"),
                    "candidate_verdict_event_id": cp.get("verdict_event_id"),
                    "candidate_repo_commit_sha": cp.get("repo_commit_sha"),
                }
            )
        elif b_pass and not c_pass:
            newly_regressed_probes.append(
                {
                    "probe_id": pid,
                    "scenario_id": str(cp.get("scenario_id") or bp.get("scenario_id") or ""),
                    "step_id": str(cp.get("step_id") or bp.get("step_id") or ""),
                    "candidate_bucket": cp.get("failure_bucket"),
                    "baseline_verdict_event_id": bp.get("verdict_event_id"),
                    "candidate_verdict_event_id": cp.get("verdict_event_id"),
                    "candidate_repo_commit_sha": cp.get("repo_commit_sha"),
                    "reason": str(cp.get("reason") or ""),
                }
            )
        elif b_pass and c_pass:
            unchanged_pass_count += 1
        else:
            unchanged_fail_count += 1

    base_buckets = base_report.get("failure_buckets") if isinstance(base_report.get("failure_buckets"), dict) else {}
    cand_buckets = cand_report.get("failure_buckets") if isinstance(cand_report.get("failure_buckets"), dict) else {}
    bucket_names = list(
        dict.fromkeys(list(FAILURE_BUCKETS) + list(base_buckets.keys()) + list(cand_buckets.keys()))
    )
    bucket_deltas: Dict[str, Dict[str, int]] = {}
    for b in bucket_names:
        b_cnt = int((base_buckets.get(b) or {}).get("count") or 0)
        c_cnt = int((cand_buckets.get(b) or {}).get("count") or 0)
        bucket_deltas[b] = {
            "baseline_count": b_cnt,
            "candidate_count": c_cnt,
            "delta": c_cnt - b_cnt,
        }

    base_totals = base_report.get("totals") if isinstance(base_report.get("totals"), dict) else {}
    cand_totals = cand_report.get("totals") if isinstance(cand_report.get("totals"), dict) else {}
    base_lat = base_totals.get("latency_ms") if isinstance(base_totals.get("latency_ms"), dict) else {}
    cand_lat = cand_totals.get("latency_ms") if isinstance(cand_totals.get("latency_ms"), dict) else {}
    base_tok = base_totals.get("tokens") if isinstance(base_totals.get("tokens"), dict) else {}
    cand_tok = cand_totals.get("tokens") if isinstance(cand_totals.get("tokens"), dict) else {}

    latency_delta_ms = round(
        float(cand_lat.get("total_ms") or 0.0) - float(base_lat.get("total_ms") or 0.0),
        2,
    )
    latency_breakdown = {
        "dream_delta_ms": round(
            float(cand_lat.get("dream_total_ms") or 0.0) - float(base_lat.get("dream_total_ms") or 0.0),
            2,
        ),
        "recall_delta_ms": round(
            float(cand_lat.get("recall_total_ms") or 0.0) - float(base_lat.get("recall_total_ms") or 0.0),
            2,
        ),
        "consumer_delta_ms": round(
            float(cand_lat.get("consumer_total_ms") or 0.0) - float(base_lat.get("consumer_total_ms") or 0.0),
            2,
        ),
    }

    token_delta = int(cand_tok.get("total_tokens") or 0) - int(base_tok.get("total_tokens") or 0)
    token_breakdown = {
        "prompt_tokens_delta": int(cand_tok.get("prompt_tokens") or 0) - int(base_tok.get("prompt_tokens") or 0),
        "completion_tokens_delta": (
            int(cand_tok.get("completion_tokens") or 0) - int(base_tok.get("completion_tokens") or 0)
        ),
        "total_tokens_delta": token_delta,
    }

    base_ms = base_report.get("manifest_summary") or {}
    cand_ms = cand_report.get("manifest_summary") or {}

    return {
        "baseline": {
            "run_id": str(base_report.get("run_id") or base_path.name),
            "run_dir": str(base_path),
            "engine_profile": str(base_ms.get("engine_profile_name") or "unknown"),
            "model_profile": str(base_ms.get("model_profile_name") or "unknown"),
            "code_commit_sha": str(base_manifest.get("code_commit_sha") or "unknown"),
        },
        "candidate": {
            "run_id": str(cand_report.get("run_id") or cand_path.name),
            "run_dir": str(cand_path),
            "engine_profile": str(cand_ms.get("engine_profile_name") or "unknown"),
            "model_profile": str(cand_ms.get("model_profile_name") or "unknown"),
            "code_commit_sha": str(cand_manifest.get("code_commit_sha") or "unknown"),
        },
        "comparability": {
            "same_dataset_manifest": same_dataset_manifest,
            "same_model_profile": same_model_profile,
            "same_code_commit": same_code_commit,
            "same_engine_profile": same_engine_profile,
            "warnings": comparability_warnings,
        },
        "same_dataset_manifest": same_dataset_manifest,
        "same_model_profile": same_model_profile,
        "same_code_commit": same_code_commit,
        "metric_deltas": metric_deltas,
        "newly_passed_probes": newly_passed_probes,
        "newly_regressed_probes": newly_regressed_probes,
        "unchanged_pass_count": unchanged_pass_count,
        "unchanged_fail_count": unchanged_fail_count,
        "only_in_baseline_probes": only_in_baseline_probes,
        "only_in_candidate_probes": only_in_candidate_probes,
        "bucket_deltas": bucket_deltas,
        "latency_delta_ms": latency_delta_ms,
        "latency_breakdown": latency_breakdown,
        "token_delta": token_delta,
        "token_breakdown": token_breakdown,
    }


def _fmt_pct_opt(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def _fmt_delta_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    sign = "+" if val > 0 else ""
    return f"{sign}{val * 100:.1f}pp"


def render_diff_markdown(diff_data: Dict[str, Any]) -> str:
    """Render structured compare_runs output as a concise Markdown regression diff report."""
    base = diff_data.get("baseline") or {}
    cand = diff_data.get("candidate") or {}
    comp = diff_data.get("comparability") or {}
    warnings = comp.get("warnings") or []

    lines: List[str] = [
        f"# DreamWiki Causal Eval Diff — `{base.get('run_id', 'baseline')}` vs `{cand.get('run_id', 'candidate')}`",
        "",
        "## Compared Runs",
        "",
        f"- **Baseline**: `{base.get('run_id')}` (engine=`{base.get('engine_profile')}`, "
        f"model=`{base.get('model_profile')}`, commit=`{str(base.get('code_commit_sha') or '')[:10]}`)",
        f"- **Candidate**: `{cand.get('run_id')}` (engine=`{cand.get('engine_profile')}`, "
        f"model=`{cand.get('model_profile')}`, commit=`{str(cand.get('code_commit_sha') or '')[:10]}`)",
        f"- **Comparability**: same_dataset=`{comp.get('same_dataset_manifest')}`, "
        f"same_model=`{comp.get('same_model_profile')}`, same_code=`{comp.get('same_code_commit')}`",
    ]
    if warnings:
        lines.append(f"- **Warnings**: {', '.join(warnings)}")

    lines.extend(
        [
            "",
            "## Metric Deltas",
            "",
            "| Metric | Baseline | Candidate | Delta |",
            "|---|---|---|---|",
        ]
    )
    for name, md in (diff_data.get("metric_deltas") or {}).items():
        if not isinstance(md, dict):
            continue
        b_s = f"{_fmt_pct_opt(md.get('baseline'))} (`{md.get('baseline_ratio', '0/0')}`)"
        c_s = f"{_fmt_pct_opt(md.get('candidate'))} (`{md.get('candidate_ratio', '0/0')}`)"
        d_s = _fmt_delta_pct(md.get("delta"))
        lines.append(f"| `{name}` | {b_s} | {c_s} | {d_s} |")

    newly_passed = diff_data.get("newly_passed_probes") or []
    newly_regressed = diff_data.get("newly_regressed_probes") or []

    lines.extend(
        [
            "",
            "## Probe Transitions",
            "",
            f"- **Newly Passed**: {len(newly_passed)}",
            f"- **Newly Regressed**: {len(newly_regressed)}",
            f"- **Unchanged Pass**: {diff_data.get('unchanged_pass_count', 0)}",
            f"- **Unchanged Fail**: {diff_data.get('unchanged_fail_count', 0)}",
        ]
    )

    if newly_passed:
        lines.extend(["", "### Newly Passed Probes", ""])
        for p in newly_passed:
            lines.append(
                f"- `{p.get('probe_id')}` (was `{p.get('baseline_bucket') or 'FAIL'}` "
                f"@ `{p.get('baseline_verdict_event_id')}` -> PASS @ `{p.get('candidate_verdict_event_id')}`)"
            )

    if newly_regressed:
        lines.extend(["", "### Newly Regressed Probes", ""])
        for p in newly_regressed:
            reason_s = f" — {p['reason']}" if p.get("reason") else ""
            lines.append(
                f"- `{p.get('probe_id')}` (was PASS @ `{p.get('baseline_verdict_event_id')}` -> "
                f"`{p.get('candidate_bucket') or 'FAIL'}` @ `{p.get('candidate_verdict_event_id')}`){reason_s}"
            )

    lines.extend(
        [
            "",
            "## Failure Bucket Deltas",
            "",
            "| Bucket | Baseline | Candidate | Delta |",
            "|---|---|---|---|",
        ]
    )
    for b_name, bd in (diff_data.get("bucket_deltas") or {}).items():
        if not isinstance(bd, dict):
            continue
        delta_i = int(bd.get("delta") or 0)
        sign = "+" if delta_i > 0 else ""
        lines.append(
            f"| `{b_name}` | {bd.get('baseline_count', 0)} | {bd.get('candidate_count', 0)} | {sign}{delta_i} |"
        )

    lat_delta = float(diff_data.get("latency_delta_ms") or 0.0)
    lat_bd = diff_data.get("latency_breakdown") or {}
    tok_delta = int(diff_data.get("token_delta") or 0)
    tok_bd = diff_data.get("token_breakdown") or {}

    lines.extend(
        [
            "",
            "## Cost & Latency Deltas",
            "",
            f"- **Latency Delta (ms)**: {lat_delta:+.2f} "
            f"(dream={float(lat_bd.get('dream_delta_ms') or 0.0):+.2f}, "
            f"recall={float(lat_bd.get('recall_delta_ms') or 0.0):+.2f}, "
            f"consumer={float(lat_bd.get('consumer_delta_ms') or 0.0):+.2f})",
            f"- **Token Delta**: {tok_delta:+d} "
            f"(prompt={int(tok_bd.get('prompt_tokens_delta') or 0):+d}, "
            f"completion={int(tok_bd.get('completion_tokens_delta') or 0):+d})",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "compare_runs",
    "render_diff_markdown",
]
