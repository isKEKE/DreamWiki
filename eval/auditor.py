"""Stateless four-layer reverse auditor for DreamWiki causal evaluation bundles."""

from __future__ import annotations

import datetime
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SERVER_DIR = str(_REPO_ROOT / "server")
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)

from indexer import compute_freshness_factor  # noqa: E402

from .docker_probe import validate_mounts_isolated  # noqa: E402
from .report import FAILURE_BUCKETS  # noqa: E402
from .trace import (  # noqa: E402
    BlobStore,
    RunManifest,
    VALID_EVENT_TYPES,
    compute_file_sha256,
    detect_unredacted_secrets,
    load_trace_events,
)

AUDIT_SCHEMA_VERSION = "1.0.0"

LAYER_ACCOUNTING = "L1_ACCOUNTING"
LAYER_ISOLATION_CLOCK = "L2_ISOLATION_CLOCK"
LAYER_CAUSAL_TRACE = "L3_CAUSAL_TRACE"
LAYER_VERDICT = "L4_VERDICT"

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EVENT_ID_RE = re.compile(r"^ev-(\d+)$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FRESHNESS_TOLERANCE = 0.005


@dataclass
class AuditFinding:
    """Structured reverse-audit finding bound to layer, severity, code, and trace coordinates."""

    layer: str
    severity: str
    code: str
    message: str
    event_id: Optional[str] = None
    scenario_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize finding into a plain JSON-compatible dictionary."""
        return asdict(self)


def _run_git(repo_dir: Path, args: Sequence[str]) -> Tuple[int, str, str]:
    """Execute a read-only git inspection command safely with UTF-8 output."""
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        proc = subprocess.run(
            ["git", "-c", "core.longpaths=true", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=20,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as exc:
        return 1, "", str(exc)


def _git_commit_exists(repo_dir: Path, commit_sha: str) -> bool:
    sha = str(commit_sha or "").strip()
    if not sha or not repo_dir.is_dir():
        return False
    rc, _, _ = _run_git(repo_dir, ["cat-file", "-e", f"{sha}^{{commit}}"])
    return rc == 0


def _git_diff_stat(repo_dir: Path, before_sha: str, after_sha: str) -> Tuple[bool, str]:
    if not before_sha or not after_sha or not repo_dir.is_dir():
        return False, "missing_sha_or_repo"
    rc, stdout, stderr = _run_git(repo_dir, ["diff", "--stat", before_sha, after_sha, "--"])
    if rc != 0:
        return False, (stderr or stdout or "git_diff_failed").strip()
    return True, stdout.strip()


def _git_list_remotes(repo_dir: Path) -> Tuple[bool, List[str], str]:
    if not repo_dir.is_dir():
        return False, [], f"not_a_directory:{repo_dir}"
    rc, stdout, stderr = _run_git(repo_dir, ["remote"])
    if rc != 0:
        return False, [], (stderr or "git_remote_failed").strip()
    remotes = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    return True, remotes, ""


def _is_path_within(child: Path, parent: Path) -> bool:
    try:
        child_res = child.resolve()
        parent_res = parent.resolve()
    except Exception:
        return False
    try:
        return child_res.is_relative_to(parent_res)
    except AttributeError:
        try:
            child_res.relative_to(parent_res)
            return True
        except ValueError:
            return False


def _is_valid_iso_date(raw: Any) -> bool:
    s = str(raw or "").strip()
    if not _ISO_DATE_RE.match(s):
        return False
    try:
        datetime.date.fromisoformat(s)
        return True
    except ValueError:
        return False


def _parse_iso_date(raw: Any) -> Optional[datetime.date]:
    s = str(raw or "").strip()
    if len(s) >= 10:
        s = s[:10]
    if not _ISO_DATE_RE.match(s):
        return None
    try:
        return datetime.date.fromisoformat(s)
    except ValueError:
        return None


def _floats_equal(a: Any, b: Any, tol: float = 1e-5) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _verdict_status_label(payload: Dict[str, Any]) -> str:
    raw_verdict = str(payload.get("verdict") or "").strip().upper()
    if raw_verdict in ("PASS", "FAIL", "ERROR", "SKIPPED"):
        return raw_verdict
    raw_status = str(payload.get("status") or "").strip().upper()
    if raw_status in ("PASS", "FAIL", "ERROR", "SKIPPED"):
        return raw_status
    if "passed" in payload:
        return "PASS" if bool(payload.get("passed")) else "FAIL"
    return "FAIL"


def _verdict_passed(payload: Dict[str, Any]) -> bool:
    if "passed" in payload and payload.get("passed") is not None:
        return bool(payload.get("passed"))
    return _verdict_status_label(payload) == "PASS"


def _extract_optional_bool(payload: Dict[str, Any], *keys: str) -> Optional[bool]:
    """Mirror eval/report.py boolean signal extraction order without mutating inputs."""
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


def _extract_subcheck_passed(payload: Dict[str, Any], section: str, flat_key: str) -> Optional[bool]:
    sub = payload.get(section)
    if isinstance(sub, dict) and "passed" in sub and sub["passed"] is not None:
        return bool(sub["passed"])
    if flat_key in payload and payload[flat_key] is not None:
        return bool(payload[flat_key])
    return None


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


def _recompute_report_accounting(
    events: List[Dict[str, Any]],
    trace_sha256: str,
) -> Dict[str, Any]:
    """Independently recompute report metrics, failure buckets, totals, and summary in memory."""
    event_type_counts: Dict[str, int] = {}
    dream_event_ids: List[str] = []
    recall_event_ids: List[str] = []
    consumer_event_ids: List[str] = []
    verdict_events: List[Dict[str, Any]] = []

    for ev in events:
        eid = str(ev.get("event_id") or "")
        etype = str(ev.get("event_type") or "")
        event_type_counts[etype] = event_type_counts.get(etype, 0) + 1
        if etype == "E2_DREAM":
            dream_event_ids.append(eid)
        elif etype == "E4_RECALL":
            recall_event_ids.append(eid)
        elif etype == "E5_CONSUMER":
            consumer_event_ids.append(eid)
        elif etype == "E6_VERDICT":
            verdict_events.append(ev)

    all_verdict_ids: List[str] = []
    passed_verdict_ids: List[str] = []
    failed_verdict_ids: List[str] = []
    error_verdict_ids: List[str] = []
    skipped_verdict_ids: List[str] = []
    strict_fail_verdict_ids: List[str] = []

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

    scenario_probes: Dict[str, List[Dict[str, Any]]] = {}
    scenario_order: List[str] = []
    probes: List[Dict[str, Any]] = []

    for v_ev in verdict_events:
        eid = str(v_ev.get("event_id") or "")
        sid = str(v_ev.get("scenario_id") or "default")
        step_id = str(v_ev.get("step_id") or "")
        payload = v_ev.get("payload") if isinstance(v_ev.get("payload"), dict) else {}

        if sid not in scenario_probes:
            scenario_probes[sid] = []
            scenario_order.append(sid)

        probe_id = str(payload.get("probe_id") or f"{sid}:{step_id}")
        passed = _verdict_passed(payload)
        status_label = _verdict_status_label(payload)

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
            if status_label == "ERROR":
                error_verdict_ids.append(eid)
            elif status_label == "SKIPPED":
                skipped_verdict_ids.append(eid)
            else:
                strict_fail_verdict_ids.append(eid)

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

        probe_item = {
            "probe_id": probe_id,
            "scenario_id": sid,
            "step_id": step_id,
            "passed": passed,
            "failure_bucket": failure_bucket,
            "verdict_event_id": eid,
        }
        probes.append(probe_item)
        scenario_probes[sid].append(probe_item)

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
        scenarios_out[sid] = {
            "passed": bool(sc_probes) and all(p["passed"] for p in sc_probes),
            "pass_rate": _make_ratio_metric(sc_pass_ids, sc_all_ids),
        }

    pass_rate = round(len(passed_verdict_ids) / len(all_verdict_ids), 4) if all_verdict_ids else None
    summary = {
        "total_probes": len(all_verdict_ids),
        "passed_probes": len(passed_verdict_ids),
        "failed_probes": len(strict_fail_verdict_ids),
        "failed_or_nonpass_probes": len(failed_verdict_ids),
        "error_probes": len(error_verdict_ids),
        "skipped_probes": len(skipped_verdict_ids),
        "pass_rate": pass_rate,
        "pass_event_ids": list(passed_verdict_ids),
        "fail_event_ids": list(failed_verdict_ids),
    }

    totals = {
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
    }

    return {
        "trace_sha256": trace_sha256,
        "known_event_ids": [str(ev.get("event_id") or "") for ev in events if ev.get("event_id")],
        "summary": summary,
        "metrics": metrics,
        "failure_buckets": failure_buckets,
        "scenarios": scenarios_out,
        "probes": probes,
        "totals": totals,
    }


def _compare_ratio_metric(
    metric_label: str,
    actual: Any,
    expected: Dict[str, Any],
    findings: List[AuditFinding],
) -> None:
    if not isinstance(actual, dict):
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="REPORT_ACCOUNTING_MISMATCH",
                message=f"Metric '{metric_label}' is missing or not a mapping in report.json.",
                details={"metric": metric_label, "expected": expected, "actual": actual},
            )
        )
        return

    mismatches: Dict[str, Any] = {}
    if actual.get("numerator") != expected["numerator"]:
        mismatches["numerator"] = {"expected": expected["numerator"], "actual": actual.get("numerator")}
    if actual.get("denominator") != expected["denominator"]:
        mismatches["denominator"] = {"expected": expected["denominator"], "actual": actual.get("denominator")}
    if not _floats_equal(actual.get("value"), expected["value"], tol=1e-4):
        mismatches["value"] = {"expected": expected["value"], "actual": actual.get("value")}
    if list(actual.get("numerator_event_ids") or []) != expected["numerator_event_ids"]:
        mismatches["numerator_event_ids"] = {
            "expected": expected["numerator_event_ids"],
            "actual": actual.get("numerator_event_ids"),
        }
    if list(actual.get("denominator_event_ids") or []) != expected["denominator_event_ids"]:
        mismatches["denominator_event_ids"] = {
            "expected": expected["denominator_event_ids"],
            "actual": actual.get("denominator_event_ids"),
        }

    if mismatches:
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="REPORT_ACCOUNTING_MISMATCH",
                message=f"Recomputed metric '{metric_label}' disagrees with report.json ({', '.join(sorted(mismatches))}).",
                details={"metric": metric_label, "mismatches": mismatches},
            )
        )


def _compare_report_accounting(
    actual_report: Dict[str, Any],
    expected: Dict[str, Any],
) -> List[AuditFinding]:
    """Compare report.json verbatim against trace-recomputed accounting."""
    findings: List[AuditFinding] = []

    # 1. trace_sha256 check
    reported_trace_sha = str(actual_report.get("trace_sha256") or "").strip()
    if reported_trace_sha and reported_trace_sha != expected["trace_sha256"]:
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="REPORT_ACCOUNTING_MISMATCH",
                message="report.json trace_sha256 does not match actual trace.jsonl digest.",
                details={"expected": expected["trace_sha256"], "actual": reported_trace_sha},
            )
        )

    # 2. Optional summary section comparison (total_probes, passed_probes, etc.)
    actual_summary = actual_report.get("summary")
    if isinstance(actual_summary, dict):
        exp_sum = expected["summary"]
        summary_mismatches: Dict[str, Any] = {}
        for key in ("total_probes", "passed_probes", "error_probes", "skipped_probes"):
            if key in actual_summary and actual_summary.get(key) != exp_sum[key]:
                summary_mismatches[key] = {"expected": exp_sum[key], "actual": actual_summary.get(key)}
        if "failed_probes" in actual_summary:
            actual_failed = actual_summary.get("failed_probes")
            if actual_failed not in (exp_sum["failed_probes"], exp_sum["failed_or_nonpass_probes"]):
                summary_mismatches["failed_probes"] = {
                    "expected": exp_sum["failed_probes"],
                    "actual": actual_failed,
                }
        if "pass_rate" in actual_summary:
            exp_pr = exp_sum["pass_rate"]
            act_pr = actual_summary.get("pass_rate")
            if not (
                _floats_equal(act_pr, exp_pr, tol=1e-4)
                or (exp_pr is None and act_pr in (None, 0, 0.0))
            ):
                summary_mismatches["pass_rate"] = {"expected": exp_pr, "actual": act_pr}
        if "pass_event_ids" in actual_summary:
            if list(actual_summary.get("pass_event_ids") or []) != exp_sum["pass_event_ids"]:
                summary_mismatches["pass_event_ids"] = {
                    "expected": exp_sum["pass_event_ids"],
                    "actual": actual_summary.get("pass_event_ids"),
                }
        if "fail_event_ids" in actual_summary:
            if list(actual_summary.get("fail_event_ids") or []) != exp_sum["fail_event_ids"]:
                summary_mismatches["fail_event_ids"] = {
                    "expected": exp_sum["fail_event_ids"],
                    "actual": actual_summary.get("fail_event_ids"),
                }
        if summary_mismatches:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="REPORT_ACCOUNTING_MISMATCH",
                    message=f"report.json summary disagrees with trace.jsonl ({', '.join(sorted(summary_mismatches))}).",
                    details={"section": "summary", "mismatches": summary_mismatches},
                )
            )

    # 3. totals section comparison (standard eval/report.py schema)
    actual_totals = actual_report.get("totals")
    if isinstance(actual_totals, dict):
        exp_tot = expected["totals"]
        totals_mismatches: Dict[str, Any] = {}
        for key in (
            "event_count",
            "event_type_counts",
            "scenario_count",
            "probe_count",
            "passed_count",
            "failed_count",
            "dream_count",
            "dream_event_ids",
            "recall_count",
            "recall_event_ids",
            "consumer_count",
            "consumer_event_ids",
            "verdict_count",
            "verdict_event_ids",
        ):
            if key in actual_totals and actual_totals.get(key) != exp_tot[key]:
                totals_mismatches[key] = {"expected": exp_tot[key], "actual": actual_totals.get(key)}
        if totals_mismatches:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="REPORT_ACCOUNTING_MISMATCH",
                    message=f"report.json totals disagree with trace.jsonl ({', '.join(sorted(totals_mismatches))}).",
                    details={"section": "totals", "mismatches": totals_mismatches},
                )
            )

        # Optional Wave 2 cost_usd accounting sanity check (no false positives when absent or empty)
        if "cost_usd" in actual_totals and actual_totals.get("cost_usd") is not None:
            cost_val = actual_totals.get("cost_usd")
            known_eids = set(expected.get("known_event_ids") or [])
            cost_mismatches: Dict[str, Any] = {}
            if isinstance(cost_val, dict):
                if "total_usd" in cost_val and cost_val.get("total_usd") is not None:
                    raw_total = cost_val.get("total_usd")
                    if isinstance(raw_total, bool) or not isinstance(raw_total, (int, float)):
                        cost_mismatches["total_usd"] = {"actual": raw_total, "reason": "non_numeric"}
                    elif not math.isfinite(float(raw_total)) or float(raw_total) < -1e-9:
                        cost_mismatches["total_usd"] = {"actual": raw_total, "reason": "negative_or_non_finite"}
                if "source_event_ids" in cost_val and cost_val.get("source_event_ids") is not None:
                    src_ids = cost_val.get("source_event_ids")
                    if not isinstance(src_ids, list):
                        cost_mismatches["source_event_ids"] = {"actual": src_ids, "reason": "not_a_list"}
                    else:
                        dangling = [str(eid) for eid in src_ids if str(eid) not in known_eids]
                        if dangling:
                            cost_mismatches["source_event_ids"] = {"dangling_event_ids": dangling}
            elif isinstance(cost_val, (int, float)) and not isinstance(cost_val, bool):
                if not math.isfinite(float(cost_val)) or float(cost_val) < -1e-9:
                    cost_mismatches["cost_usd"] = {"actual": cost_val, "reason": "negative_or_non_finite"}
            else:
                cost_mismatches["cost_usd"] = {"actual": cost_val, "reason": "invalid_type"}

            if cost_mismatches:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ACCOUNTING,
                        severity="invalid",
                        code="REPORT_ACCOUNTING_MISMATCH",
                        message=f"report.json totals.cost_usd failed accounting validation ({', '.join(sorted(cost_mismatches))}).",
                        details={"section": "totals.cost_usd", "mismatches": cost_mismatches},
                    )
                )

    if not isinstance(actual_summary, dict) and not isinstance(actual_totals, dict):
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="REPORT_ACCOUNTING_MISMATCH",
                message="report.json contains neither 'totals' nor 'summary' accounting section.",
            )
        )

    # 4. metrics comparison
    actual_metrics = actual_report.get("metrics")
    if not isinstance(actual_metrics, dict):
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="REPORT_ACCOUNTING_MISMATCH",
                message="report.json is missing 'metrics' dictionary.",
            )
        )
    else:
        exp_metrics = expected["metrics"]
        all_metric_keys = sorted(set(exp_metrics.keys()) | set(actual_metrics.keys()))
        for key in all_metric_keys:
            if key not in exp_metrics:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ACCOUNTING,
                        severity="invalid",
                        code="REPORT_ACCOUNTING_MISMATCH",
                        message=f"Unexpected unverified metric '{key}' in report.json.",
                        details={"metric": key, "actual": actual_metrics.get(key)},
                    )
                )
                continue
            _compare_ratio_metric(key, actual_metrics.get(key), exp_metrics[key], findings)

    # 5. failure_buckets comparison
    actual_buckets = actual_report.get("failure_buckets")
    if not isinstance(actual_buckets, dict):
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="REPORT_ACCOUNTING_MISMATCH",
                message="report.json is missing 'failure_buckets' dictionary.",
            )
        )
    else:
        exp_buckets = expected["failure_buckets"]
        all_bucket_keys = sorted(set(exp_buckets.keys()) | set(actual_buckets.keys()))
        for b_key in all_bucket_keys:
            exp_b = exp_buckets.get(b_key)
            act_b = actual_buckets.get(b_key)
            if exp_b is None:
                # Extra bucket key is only acceptable if it has zero count
                act_cnt = act_b if isinstance(act_b, int) else (act_b.get("count") if isinstance(act_b, dict) else None)
                if act_cnt != 0:
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ACCOUNTING,
                            severity="invalid",
                            code="REPORT_ACCOUNTING_MISMATCH",
                            message=f"Unexpected non-zero failure bucket '{b_key}' in report.json.",
                            details={"bucket": b_key, "actual": act_b},
                        )
                    )
                continue
            if isinstance(act_b, int):
                if act_b != exp_b["count"]:
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ACCOUNTING,
                            severity="invalid",
                            code="REPORT_ACCOUNTING_MISMATCH",
                            message=f"Failure bucket '{b_key}' count mismatch (expected={exp_b['count']}, actual={act_b}).",
                            details={"bucket": b_key, "expected": exp_b["count"], "actual": act_b},
                        )
                    )
                continue
            if not isinstance(act_b, dict):
                findings.append(
                    AuditFinding(
                        layer=LAYER_ACCOUNTING,
                        severity="invalid",
                        code="REPORT_ACCOUNTING_MISMATCH",
                        message=f"Failure bucket '{b_key}' missing or malformed in report.json.",
                        details={"bucket": b_key, "expected": exp_b, "actual": act_b},
                    )
                )
                continue
            b_mismatches: Dict[str, Any] = {}
            if act_b.get("count") != exp_b["count"]:
                b_mismatches["count"] = {"expected": exp_b["count"], "actual": act_b.get("count")}
            if "event_ids" in act_b and list(act_b.get("event_ids") or []) != exp_b["event_ids"]:
                b_mismatches["event_ids"] = {"expected": exp_b["event_ids"], "actual": act_b.get("event_ids")}
            if "probe_ids" in act_b and list(act_b.get("probe_ids") or []) != exp_b["probe_ids"]:
                b_mismatches["probe_ids"] = {"expected": exp_b["probe_ids"], "actual": act_b.get("probe_ids")}
            if b_mismatches:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ACCOUNTING,
                        severity="invalid",
                        code="REPORT_ACCOUNTING_MISMATCH",
                        message=f"Failure bucket '{b_key}' disagrees with trace.jsonl ({', '.join(sorted(b_mismatches))}).",
                        details={"bucket": b_key, "mismatches": b_mismatches},
                    )
                )
            if "share_of_failures" in act_b:
                _compare_ratio_metric(
                    f"failure_buckets.{b_key}.share_of_failures",
                    act_b.get("share_of_failures"),
                    exp_b["share_of_failures"],
                    findings,
                )
            if "rate_of_total" in act_b:
                _compare_ratio_metric(
                    f"failure_buckets.{b_key}.rate_of_total",
                    act_b.get("rate_of_total"),
                    exp_b["rate_of_total"],
                    findings,
                )

    # 6. probes list parity
    actual_probes = actual_report.get("probes")
    if isinstance(actual_probes, list):
        exp_probes = expected["probes"]
        if len(actual_probes) != len(exp_probes):
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="REPORT_ACCOUNTING_MISMATCH",
                    message=f"report.json probe count ({len(actual_probes)}) disagrees with trace E6_VERDICT count ({len(exp_probes)}).",
                    details={"expected_count": len(exp_probes), "actual_count": len(actual_probes)},
                )
            )
        else:
            for idx, (ap, ep) in enumerate(zip(actual_probes, exp_probes)):
                if not isinstance(ap, dict):
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ACCOUNTING,
                            severity="invalid",
                            code="REPORT_ACCOUNTING_MISMATCH",
                            message=f"report.json probes[{idx}] is not a dictionary.",
                        )
                    )
                    continue
                probe_vid = str(ap.get("verdict_event_id") or ap.get("event_id") or "")
                if (
                    probe_vid != ep["verdict_event_id"]
                    or bool(ap.get("passed", False)) != ep["passed"]
                    or ap.get("failure_bucket") != ep["failure_bucket"]
                ):
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ACCOUNTING,
                            severity="invalid",
                            code="REPORT_ACCOUNTING_MISMATCH",
                            message=f"report.json probes[{idx}] disagrees with trace E6_VERDICT '{ep['verdict_event_id']}'.",
                            event_id=ep["verdict_event_id"],
                            scenario_id=ep["scenario_id"],
                            details={
                                "expected": {
                                    "verdict_event_id": ep["verdict_event_id"],
                                    "passed": ep["passed"],
                                    "failure_bucket": ep["failure_bucket"],
                                },
                                "actual": {
                                    "verdict_event_id": ap.get("verdict_event_id"),
                                    "passed": ap.get("passed"),
                                    "failure_bucket": ap.get("failure_bucket"),
                                },
                            },
                        )
                    )

    # 7. per-scenario pass_rate parity
    actual_scenarios = actual_report.get("scenarios")
    if isinstance(actual_scenarios, dict):
        exp_scenarios = expected["scenarios"]
        if set(actual_scenarios.keys()) != set(exp_scenarios.keys()):
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="REPORT_ACCOUNTING_MISMATCH",
                    message="report.json scenarios keys disagree with trace scenarios.",
                    details={
                        "expected": sorted(exp_scenarios.keys()),
                        "actual": sorted(actual_scenarios.keys()),
                    },
                )
            )
        else:
            for sid, exp_sc in exp_scenarios.items():
                act_sc = actual_scenarios.get(sid)
                if not isinstance(act_sc, dict):
                    continue
                if "passed" in act_sc and bool(act_sc.get("passed")) != exp_sc["passed"]:
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ACCOUNTING,
                            severity="invalid",
                            code="REPORT_ACCOUNTING_MISMATCH",
                            message=f"Scenario '{sid}' passed flag disagrees with trace verdicts.",
                            scenario_id=sid,
                            details={"expected": exp_sc["passed"], "actual": act_sc.get("passed")},
                        )
                    )
                if "pass_rate" in act_sc:
                    _compare_ratio_metric(
                        f"scenarios.{sid}.pass_rate",
                        act_sc.get("pass_rate"),
                        exp_sc["pass_rate"],
                        findings,
                    )

    return findings


def _resolve_source_run_dir(run_path: Path, manifest: Dict[str, Any]) -> Optional[Path]:
    """Locate the frozen source run directory for replay runs."""
    candidates: List[str] = []
    if manifest.get("source_run_dir"):
        candidates.append(str(manifest["source_run_dir"]))
    iso = manifest.get("isolation_proof")
    if isinstance(iso, dict) and iso.get("source_run_dir"):
        candidates.append(str(iso["source_run_dir"]))

    for raw in candidates:
        p = Path(raw)
        if not p.is_absolute():
            p = (run_path / p).resolve()
        if p.is_dir():
            return p.resolve()

    source_run_id = str(manifest.get("source_run_id") or "").strip()
    if source_run_id:
        sibling = (run_path.parent / source_run_id).resolve()
        if sibling.is_dir():
            return sibling

    return None


def _check_root_containment(
    raw_path: str,
    allowed_roots: List[Path],
    manifest_run_dir: Optional[str],
    current_run_path: Path,
) -> Tuple[bool, str]:
    """Verify a sandbox path lives inside allowed roots (supporting moved copies safely)."""
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        return True, ""

    norm_str = cleaned.replace("\\", "/").lower()
    if ".gemini/config" in norm_str:
        return False, f"forbidden_gemini_config_path:{cleaned}"

    p = Path(cleaned)
    if not p.is_absolute():
        for root in allowed_roots:
            resolved = (root / p).resolve()
            if _is_path_within(resolved, root):
                return True, ""
        return False, f"relative_path_escapes_sandbox:{cleaned}"

    resolved_p = p.resolve()
    for root in allowed_roots:
        if _is_path_within(resolved_p, root):
            return True, ""

    # Support runs copied to a temporary directory (e.g., during tamper testing) only if
    # the path was strictly inside the original manifest run_dir AND the mirrored subpath
    # exists inside current_run_path.
    if manifest_run_dir:
        orig_root = Path(manifest_run_dir).resolve()
        if _is_path_within(resolved_p, orig_root):
            rel = resolved_p.relative_to(orig_root)
            mirrored = (current_run_path / rel).resolve()
            if _is_path_within(mirrored, current_run_path) and mirrored.exists():
                return True, ""

    return False, f"path_outside_allowed_roots:{cleaned}"


def _extract_sandbox_repo_entries(manifest: Dict[str, Any]) -> Dict[str, List[str]]:
    """Extract scenario -> candidate path strings from manifest['sandbox_repos']."""
    out: Dict[str, List[str]] = {}
    raw = manifest.get("sandbox_repos")
    if isinstance(raw, dict):
        for sid, entry in raw.items():
            paths: List[str] = []
            if isinstance(entry, str) and entry.strip():
                paths.append(entry.strip())
            elif isinstance(entry, dict):
                for key in ("repo_rel", "repo_dir", "sandbox_repo_rel", "sandbox_repo_dir", "path"):
                    val = entry.get(key)
                    if isinstance(val, str) and val.strip():
                        paths.append(val.strip())
            if paths:
                out[str(sid)] = paths
    elif isinstance(raw, list):
        paths = [str(item).strip() for item in raw if isinstance(item, str) and item.strip()]
        if paths:
            out["__default__"] = paths
    return out


def _resolve_candidate_git_path(
    raw_path: str,
    run_path: Path,
    source_run_path: Optional[Path],
    manifest_run_dir: Optional[str],
    prefer_source: bool,
) -> Optional[Path]:
    """Resolve a candidate path string to an existing git repository directory."""
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        return None
    p = Path(cleaned)

    search_roots = [source_run_path, run_path] if prefer_source else [run_path, source_run_path]
    valid_roots = [r for r in search_roots if r is not None]

    if not p.is_absolute():
        for root in valid_roots:
            cand = (root / p).resolve()
            if (cand / ".git").exists():
                return cand
        return None

    # Check mirrored subpath inside current run_path first (handles moved-copy runs cleanly)
    if manifest_run_dir:
        orig_root = Path(manifest_run_dir).resolve()
        if _is_path_within(p, orig_root):
            rel = p.relative_to(orig_root)
            for root in valid_roots:
                cand = (root / rel).resolve()
                if (cand / ".git").exists():
                    return cand

    if (p / ".git").exists():
        return p.resolve()
    return None


def _discover_sandbox_git_repos(
    run_path: Path,
    manifest: Dict[str, Any],
    source_run_path: Optional[Path],
) -> List[Path]:
    """Discover all sandbox git repositories associated with the run."""
    mode = str(manifest.get("mode") or "run").strip().lower()
    prefer_source = mode == "replay"
    manifest_run_dir = str(manifest.get("run_dir") or "").strip() or None

    found: List[Path] = []
    seen: set[Path] = set()

    def _add(cand: Optional[Path]) -> None:
        if cand is not None and (cand / ".git").exists():
            res = cand.resolve()
            if res not in seen:
                seen.add(res)
                found.append(res)

    # 1. Explicit manifest["sandbox_repos"]
    for paths in _extract_sandbox_repo_entries(manifest).values():
        for raw in paths:
            _add(_resolve_candidate_git_path(raw, run_path, source_run_path, manifest_run_dir, prefer_source))

    # 2. isolation_proof hints
    iso = manifest.get("isolation_proof")
    if isinstance(iso, dict):
        for key in ("sandbox_repo_dir", "sandbox_root"):
            val = iso.get(key)
            if isinstance(val, str) and val.strip():
                _add(_resolve_candidate_git_path(val, run_path, source_run_path, manifest_run_dir, prefer_source))
        raw_roots = iso.get("sandbox_roots")
        if isinstance(raw_roots, list):
            for item in raw_roots:
                if isinstance(item, str) and item.strip():
                    _add(_resolve_candidate_git_path(item, run_path, source_run_path, manifest_run_dir, prefer_source))
        elif isinstance(raw_roots, dict):
            for item in raw_roots.values():
                if isinstance(item, str) and item.strip():
                    _add(_resolve_candidate_git_path(item, run_path, source_run_path, manifest_run_dir, prefer_source))

    # 3. Standard filesystem locations under run_path (and source_run_path for replay)
    roots_to_scan = [run_path]
    if source_run_path is not None:
        roots_to_scan.append(source_run_path)

    for root in roots_to_scan:
        _add(root / "sandbox_wiki")
        sandboxes_dir = root / "sandboxes"
        if sandboxes_dir.is_dir():
            for child in sorted(sandboxes_dir.iterdir()):
                if not child.is_dir():
                    continue
                _add(child / "sandbox_wiki")
                _add(child)

    return found


def _resolve_scenario_git_repo(
    scenario_id: str,
    event_payload: Dict[str, Any],
    run_path: Path,
    manifest: Dict[str, Any],
    source_run_path: Optional[Path],
) -> Optional[Path]:
    """Resolve the exact sandbox Git repository for a specific scenario event."""
    mode = str(manifest.get("mode") or "run").strip().lower()
    prefer_source = mode == "replay"
    manifest_run_dir = str(manifest.get("run_dir") or "").strip() or None

    # 1. Explicit path on the event payload
    for key in ("sandbox_repo_rel", "sandbox_repo_dir", "repo_rel", "repo_dir"):
        val = event_payload.get(key)
        if isinstance(val, str) and val.strip():
            cand = _resolve_candidate_git_path(val, run_path, source_run_path, manifest_run_dir, prefer_source)
            if cand is not None:
                return cand

    # 2. Scenario-specific entry in manifest["sandbox_repos"]
    repo_map = _extract_sandbox_repo_entries(manifest)
    for raw in repo_map.get(scenario_id, []):
        cand = _resolve_candidate_git_path(raw, run_path, source_run_path, manifest_run_dir, prefer_source)
        if cand is not None:
            return cand

    # 3. Standard per-scenario directory under sandboxes/<scenario_id>/
    roots_order = [source_run_path, run_path] if prefer_source else [run_path, source_run_path]
    for root in roots_order:
        if root is None:
            continue
        for sub in (
            root / "sandboxes" / scenario_id / "sandbox_wiki",
            root / "sandboxes" / scenario_id,
            root / "sandbox_wiki",
        ):
            if (sub / ".git").exists():
                return sub.resolve()

    # 4. Fallback to isolation_proof.sandbox_repo_dir
    iso = manifest.get("isolation_proof")
    if isinstance(iso, dict) and isinstance(iso.get("sandbox_repo_dir"), str):
        cand = _resolve_candidate_git_path(
            iso["sandbox_repo_dir"], run_path, source_run_path, manifest_run_dir, prefer_source
        )
        if cand is not None:
            return cand

    return None


def _load_declared_scenario_clock_dates(manifest: Dict[str, Any]) -> Dict[str, set[str]]:
    """Optionally read verified dataset_manifest YAML files to cross-check declared clock dates."""
    result: Dict[str, set[str]] = {}
    ds = manifest.get("dataset_manifest")
    if not isinstance(ds, dict):
        return result

    run_mode = str(manifest.get("mode") or "run").strip().lower()
    engine_cfg = manifest.get("engine_profile")
    engine_mode = str(engine_cfg.get("mode") or "dreamwiki").strip().lower() if isinstance(engine_cfg, dict) else "dreamwiki"
    skip_dream_clock = run_mode == "replay" or engine_mode == "naive_rag"
    clock_step_types = (
        ("probe", "recall", "query", "e4_recall")
        if skip_dream_clock
        else ("dream", "run_dream", "probe", "recall", "query", "e2_dream", "e4_recall")
    )

    for raw_key, expected_sha in ds.items():
        key_str = str(raw_key or "").strip()
        if not key_str.lower().endswith((".yaml", ".yml")):
            continue
        p = Path(key_str)
        if not p.is_absolute():
            p = (_REPO_ROOT / p).resolve()
        if not p.is_file():
            continue
        try:
            if expected_sha and compute_file_sha256(p) != str(expected_sha):
                continue
            parsed = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        sid = str(parsed.get("scenario_id") or parsed.get("id") or p.stem).strip()
        if not sid:
            continue
        steps = parsed.get("steps") or parsed.get("timeline") or parsed.get("events") or []
        if not isinstance(steps, list):
            continue
        dates: set[str] = set()
        for step in steps:
            if not isinstance(step, dict):
                continue
            stype = str(step.get("type") or step.get("action") or "").strip().lower()
            vdate = str(step.get("virtual_date") or step.get("date") or "").strip()[:10]
            if not _is_valid_iso_date(vdate):
                continue
            if stype in clock_step_types:
                dates.add(vdate)
        if dates:
            result[sid] = dates
    return result


def _collect_ancestors(
    start_event_id: str,
    events_by_id: Dict[str, Dict[str, Any]],
    event_order: Dict[str, int],
) -> List[Dict[str, Any]]:
    """Walk parent_ids DAG backward from start_event_id in deterministic chronological order."""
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


def _extract_prompt_text_from_blob(blob: Any) -> str:
    """Extract concatenated prompt text from a consumer prompt/interaction blob."""
    if isinstance(blob, str):
        return blob
    if not isinstance(blob, dict):
        return json.dumps(blob, ensure_ascii=False)

    parts: List[str] = []
    for key in (
        "system_prompt",
        "user_prompt",
        "prompt",
        "formatted_hint",
        "recalled_context",
        "memory_context",
        "context",
        "input",
    ):
        val = blob.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)

    messages = blob.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(content)
            elif isinstance(msg, str) and msg.strip():
                parts.append(msg)

    req = blob.get("request")
    if isinstance(req, dict):
        sub = _extract_prompt_text_from_blob(req)
        if sub.strip():
            parts.append(sub)

    if parts:
        return "\n".join(parts)
    return json.dumps(blob, ensure_ascii=False)


def _hint_appears_in_prompt(formatted_hint: str, prompt_text: str) -> bool:
    """Check whether formatted_hint (or a substantial prefix / item line) was injected into prompt."""
    hint = formatted_hint.replace("\r\n", "\n").strip()
    prompt = prompt_text.replace("\r\n", "\n")
    if not hint:
        return True
    if not prompt.strip():
        return False

    if hint in prompt:
        return True

    prefix_len = min(len(hint), 120) if len(hint) >= 40 else max(1, int(len(hint) * 0.6))
    if hint[:prefix_len] in prompt:
        return True

    # Fallback: check whether at least one substantive recalled item line appears verbatim
    item_lines = [
        ln.strip()
        for ln in hint.splitlines()
        if ln.strip().startswith("- **") and len(ln.strip()) >= 20
    ]
    if item_lines and any(ln[:80] in prompt for ln in item_lines):
        return True

    return False


def _is_budget_halted(
    manifest: Dict[str, Any],
    report_data: Optional[Dict[str, Any]],
) -> bool:
    """Detect whether a run stopped early via BudgetTracker hard circuit-breaker."""
    if bool(manifest.get("budget_halted")):
        return True
    for key in ("budget", "budget_summary"):
        b_obj = manifest.get(key)
        if isinstance(b_obj, dict) and bool(b_obj.get("halted") or b_obj.get("budget_halted")):
            return True
    if isinstance(report_data, dict):
        if bool(report_data.get("budget_halted")):
            return True
        ms = report_data.get("manifest_summary")
        if isinstance(ms, dict) and bool(ms.get("budget_halted")):
            return True
        tot = report_data.get("totals")
        if isinstance(tot, dict):
            if bool(tot.get("budget_halted")):
                return True
            cost = tot.get("cost_usd")
            if isinstance(cost, dict) and bool(cost.get("budget_halted") or cost.get("halted")):
                return True
    return False


def _validate_container_isolation_proof(
    proof: Any,
    *,
    source_label: str,
    findings: List[AuditFinding],
    event_id: Optional[str] = None,
    scenario_id: Optional[str] = None,
) -> None:
    """Verify container_isolation_proof enforces ephemeral read-only zero-host-mount boundaries."""
    if not isinstance(proof, dict) or not proof:
        findings.append(
            AuditFinding(
                layer=LAYER_ISOLATION_CLOCK,
                severity="invalid",
                code="CONTAINER_ISOLATION_BREACH",
                message=f"{source_label} is missing a valid 'container_isolation_proof' attestation for docker_agy.",
                event_id=event_id,
                scenario_id=scenario_id,
                details={"source": source_label},
            )
        )
        return

    required_true_flags = (
        "ephemeral_rm",
        "read_only_rootfs",
        "zero_host_gemini_mount",
        "zero_host_memory_mount",
    )
    failed_flags: Dict[str, Any] = {}
    for flag in required_true_flags:
        if proof.get(flag) is not True:
            failed_flags[flag] = proof.get(flag)

    if failed_flags:
        findings.append(
            AuditFinding(
                layer=LAYER_ISOLATION_CLOCK,
                severity="invalid",
                code="CONTAINER_ISOLATION_BREACH",
                message=(
                    f"{source_label} failed required container isolation flags: "
                    f"{', '.join(f'{k}={v!r}' for k, v in sorted(failed_flags.items()))}."
                ),
                event_id=event_id,
                scenario_id=scenario_id,
                details={"source": source_label, "failed_flags": failed_flags},
            )
        )

    fmd = proof.get("forbidden_mounts_detected")
    if not isinstance(fmd, list) or len(fmd) > 0:
        findings.append(
            AuditFinding(
                layer=LAYER_ISOLATION_CLOCK,
                severity="invalid",
                code="CONTAINER_ISOLATION_BREACH",
                message=(
                    f"{source_label} reported non-empty or invalid forbidden_mounts_detected={fmd!r}."
                ),
                event_id=event_id,
                scenario_id=scenario_id,
                details={"source": source_label, "forbidden_mounts_detected": fmd},
            )
        )

    if "mounts" in proof and proof.get("mounts") is not None:
        raw_mounts = proof.get("mounts")
        if not isinstance(raw_mounts, (list, tuple)):
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="CONTAINER_ISOLATION_BREACH",
                    message=f"{source_label} has malformed non-list 'mounts' field.",
                    event_id=event_id,
                    scenario_id=scenario_id,
                    details={"source": source_label, "mounts": raw_mounts},
                )
            )
        else:
            revalidated = validate_mounts_isolated([str(m) for m in raw_mounts])
            if revalidated:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="CONTAINER_ISOLATION_BREACH",
                        message=(
                            f"{source_label} contains forbidden host mount(s): {revalidated}."
                        ),
                        event_id=event_id,
                        scenario_id=scenario_id,
                        details={
                            "source": source_label,
                            "mounts": list(raw_mounts),
                            "forbidden_mounts": revalidated,
                        },
                    )
                )

    # Also guard against forbidden host paths smuggled inside container_home/workdir or docker_command args
    for path_key in ("container_home", "container_workdir"):
        val = proof.get(path_key)
        if isinstance(val, str) and val.strip():
            bad_path = validate_mounts_isolated([val])
            if bad_path:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="CONTAINER_ISOLATION_BREACH",
                        message=f"{source_label}.{path_key} references forbidden host path '{val}'.",
                        event_id=event_id,
                        scenario_id=scenario_id,
                        details={"source": source_label, "field": path_key, "value": val},
                    )
                )

    docker_cmd = proof.get("docker_command")
    if isinstance(docker_cmd, list):
        smuggled_mounts: List[str] = []
        idx = 0
        while idx < len(docker_cmd):
            tok = str(docker_cmd[idx] or "").strip()
            if tok in ("-v", "--volume", "--mount") and idx + 1 < len(docker_cmd):
                smuggled_mounts.append(str(docker_cmd[idx + 1] or ""))
                idx += 2
                continue
            if tok.startswith(("-v=", "--volume=", "--mount=")):
                smuggled_mounts.append(tok.split("=", 1)[1])
            idx += 1
        if smuggled_mounts:
            bad_cmd_mounts = validate_mounts_isolated(smuggled_mounts)
            if bad_cmd_mounts:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="CONTAINER_ISOLATION_BREACH",
                        message=(
                            f"{source_label}.docker_command contains forbidden host mount(s): {bad_cmd_mounts}."
                        ),
                        event_id=event_id,
                        scenario_id=scenario_id,
                        details={"source": source_label, "forbidden_mounts": bad_cmd_mounts},
                    )
                )


def _audit_layer2_isolation_clock(
    safe_manifest: Dict[str, Any],
    iso: Any,
    events: List[Dict[str, Any]],
    findings: List[AuditFinding],
) -> bool:
    """Audit Layer 2 container_isolation_proof whenever docker_agy or container proof is present."""
    model_profile = (
        safe_manifest.get("model_profile")
        if isinstance(safe_manifest.get("model_profile"), dict)
        else {}
    )
    uses_docker_agy = False
    for slot_name in ("consumer", "dream_triage", "dream_consolidate", "judge"):
        slot = model_profile.get(slot_name)
        if isinstance(slot, dict) and str(slot.get("provider") or "").strip().lower() == "docker_agy":
            uses_docker_agy = True
            break

    event_container_proofs: List[Tuple[Optional[str], Optional[str], Any]] = []
    for ev in events:
        if ev.get("event_type") != "E5_CONSUMER":
            continue
        payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        if str(payload.get("provider") or "").strip().lower() == "docker_agy":
            uses_docker_agy = True
        if "container_isolation_proof" in payload and payload.get("container_isolation_proof") is not None:
            event_container_proofs.append(
                (
                    str(ev.get("event_id") or "") or None,
                    str(ev.get("scenario_id") or "") or None,
                    payload.get("container_isolation_proof"),
                )
            )

    has_manifest_container_proof = (
        isinstance(iso, dict)
        and "container_isolation_proof" in iso
        and iso.get("container_isolation_proof") is not None
    )

    checked = False
    if uses_docker_agy or has_manifest_container_proof:
        checked = True
        manifest_cproof = iso.get("container_isolation_proof") if isinstance(iso, dict) else None
        _validate_container_isolation_proof(
            manifest_cproof,
            source_label="manifest.isolation_proof.container_isolation_proof",
            findings=findings,
        )

    for eid, sid, ev_cproof in event_container_proofs:
        checked = True
        _validate_container_isolation_proof(
            ev_cproof,
            source_label=f"E5_CONSUMER({eid or 'unknown'}).container_isolation_proof",
            findings=findings,
            event_id=eid,
            scenario_id=sid,
        )

    return checked


def _layer_status(findings: List[AuditFinding], layer: str) -> str:
    layer_findings = [f for f in findings if f.layer == layer]
    if any(f.severity == "invalid" for f in layer_findings):
        return "FAIL"
    if any(f.severity == "contested" for f in layer_findings):
        return "CONTESTED"
    return "PASS"


def _compute_verdict(findings: List[AuditFinding]) -> str:
    if any(f.severity == "invalid" for f in findings):
        return "INVALID"
    if any(f.severity == "contested" for f in findings):
        return "CONTESTED"
    return "VERIFIED"


def audit_run(
    run_dir: Path,
    *,
    sample_pass_count: int = 5,
    sample_seed: int = 42,
    baseline_dir: Optional[Path] = None,
    write_files: bool = True,
) -> Dict[str, Any]:
    """Execute stateless 4-layer reverse audit over an immutable causal evaluation run bundle."""
    run_path = Path(run_dir).resolve()
    manifest_path = run_path / "manifest.json"
    trace_path = run_path / "trace.jsonl"
    report_path = run_path / "report.json"
    blobs_dir = run_path / "blobs"

    findings: List[AuditFinding] = []
    manifest: Optional[Dict[str, Any]] = None
    manifest_raw = ""
    report_data: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = []
    trace_sha256 = ""

    # ------------------------------------------------------------------
    # Layer 1: L1_ACCOUNTING (artifact integrity, recomputation, DAG, blobs, secrets)
    # ------------------------------------------------------------------
    if not manifest_path.is_file():
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="MISSING_OR_CORRUPT_ARTIFACT",
                message=f"Required artifact manifest.json not found in {run_path}.",
                details={"artifact": "manifest.json"},
            )
        )
    else:
        try:
            manifest_raw = manifest_path.read_text(encoding="utf-8")
            parsed_manifest = json.loads(manifest_raw)
            if not isinstance(parsed_manifest, dict):
                raise ValueError("manifest.json root is not a JSON object")
            manifest = parsed_manifest
        except Exception as exc:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="MISSING_OR_CORRUPT_ARTIFACT",
                    message=f"Failed to parse manifest.json: {exc}",
                    details={"artifact": "manifest.json", "error": str(exc)},
                )
            )

    if not trace_path.is_file():
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="MISSING_OR_CORRUPT_ARTIFACT",
                message=f"Required artifact trace.jsonl not found in {run_path}.",
                details={"artifact": "trace.jsonl"},
            )
        )
    else:
        try:
            trace_raw = trace_path.read_text(encoding="utf-8")
            trace_sha256 = compute_file_sha256(trace_path)
            events = load_trace_events(trace_path)
            trace_leaks = detect_unredacted_secrets(trace_raw)
            if trace_leaks:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ACCOUNTING,
                        severity="invalid",
                        code="TRACE_SECRET_LEAK",
                        message=f"Unredacted secret pattern(s) detected in trace.jsonl: {', '.join(trace_leaks)}.",
                        details={"artifact": "trace.jsonl", "secret_types": trace_leaks},
                    )
                )
        except Exception as exc:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="MISSING_OR_CORRUPT_ARTIFACT",
                    message=f"Failed to parse trace.jsonl: {exc}",
                    details={"artifact": "trace.jsonl", "error": str(exc)},
                )
            )

    if not report_path.is_file():
        findings.append(
            AuditFinding(
                layer=LAYER_ACCOUNTING,
                severity="invalid",
                code="MISSING_OR_CORRUPT_ARTIFACT",
                message=f"Required artifact report.json not found in {run_path}.",
                details={"artifact": "report.json"},
            )
        )
    else:
        try:
            parsed_report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(parsed_report, dict):
                raise ValueError("report.json root is not a JSON object")
            report_data = parsed_report
        except Exception as exc:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="MISSING_OR_CORRUPT_ARTIFACT",
                    message=f"Failed to parse report.json: {exc}",
                    details={"artifact": "report.json", "error": str(exc)},
                )
            )

    # Scan manifest.json raw text for unredacted secrets
    if manifest_raw:
        manifest_leaks = detect_unredacted_secrets(manifest_raw)
        if manifest_leaks:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="MANIFEST_SECRET_LEAK",
                    message=f"Unredacted secret pattern(s) detected in manifest.json: {', '.join(manifest_leaks)}.",
                    details={"artifact": "manifest.json", "secret_types": manifest_leaks},
                )
            )

    # Independently recompute report metrics from trace.jsonl without modifying report.json
    recomputed: Optional[Dict[str, Any]] = None
    if trace_path.is_file() and trace_sha256:
        recomputed = _recompute_report_accounting(events, trace_sha256)
        if report_data is not None:
            findings.extend(_compare_report_accounting(report_data, recomputed))

    # Verify unique sequential event_ids, valid event_types, and valid ancestor parent_ids
    seen_event_ids: set[str] = set()
    events_by_id: Dict[str, Dict[str, Any]] = {}
    event_order: Dict[str, int] = {}
    expected_seq = 1
    checked_blob_shas: set[str] = set()
    blob_store = BlobStore(blobs_dir) if blobs_dir.is_dir() else None

    for idx, ev in enumerate(events):
        eid = str(ev.get("event_id") or "").strip()
        etype = str(ev.get("event_type") or "").strip()
        sid = str(ev.get("scenario_id") or "").strip() or None

        if not eid:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="NON_SEQUENTIAL_EVENT_ID",
                    message=f"Trace event at index {idx} is missing event_id.",
                    scenario_id=sid,
                    details={"index": idx},
                )
            )
        elif eid in seen_event_ids:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="DUPLICATE_EVENT_ID",
                    message=f"Duplicate event_id '{eid}' at trace index {idx}.",
                    event_id=eid,
                    scenario_id=sid,
                    details={"index": idx},
                )
            )
        else:
            m = _EVENT_ID_RE.match(eid)
            if not m or int(m.group(1)) != expected_seq:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ACCOUNTING,
                        severity="invalid",
                        code="NON_SEQUENTIAL_EVENT_ID",
                        message=f"Event '{eid}' at index {idx} breaks monotonic sequence (expected ev-{expected_seq:04d}).",
                        event_id=eid,
                        scenario_id=sid,
                        details={"index": idx, "expected_seq": expected_seq, "actual": eid},
                    )
                )
                if m:
                    expected_seq = max(expected_seq, int(m.group(1))) + 1
                else:
                    expected_seq += 1
            else:
                expected_seq += 1

        if etype not in VALID_EVENT_TYPES:
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="INVALID_EVENT_TYPE",
                    message=f"Event '{eid or idx}' has invalid event_type '{etype}'.",
                    event_id=eid or None,
                    scenario_id=sid,
                    details={"event_type": etype},
                )
            )

        raw_parents = ev.get("parent_ids")
        if raw_parents is None:
            parent_list: List[str] = []
        elif isinstance(raw_parents, list):
            parent_list = [str(p).strip() for p in raw_parents]
        else:
            parent_list = []
            findings.append(
                AuditFinding(
                    layer=LAYER_ACCOUNTING,
                    severity="invalid",
                    code="INVALID_PARENT_LINK",
                    message=f"Event '{eid or idx}' has non-list parent_ids.",
                    event_id=eid or None,
                    scenario_id=sid,
                )
            )

        for pid in parent_list:
            if not pid or pid not in seen_event_ids:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ACCOUNTING,
                        severity="invalid",
                        code="INVALID_PARENT_LINK",
                        message=f"Event '{eid or idx}' references missing or non-earlier parent_id '{pid}'.",
                        event_id=eid or None,
                        scenario_id=sid,
                        details={"parent_id": pid},
                    )
                )

        if eid:
            seen_event_ids.add(eid)
            events_by_id[eid] = ev
            event_order[eid] = idx

        # Verify every referenced blob sha256
        blob_refs = ev.get("blob_refs")
        if isinstance(blob_refs, dict):
            for ref_name, sha in blob_refs.items():
                sha_str = str(sha or "").strip().lower()
                checked_blob_shas.add(sha_str)
                if blob_store is None:
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ACCOUNTING,
                            severity="invalid",
                            code="BLOB_INTEGRITY_OR_SECRET_LEAK",
                            message=f"Blobs directory missing while verifying '{ref_name}' ({sha_str}) for event '{eid}'.",
                            event_id=eid or None,
                            scenario_id=sid,
                            details={"ref_name": str(ref_name), "sha256": sha_str, "reason": "blobs_dir_missing"},
                        )
                    )
                    continue
                ok, reason = blob_store.verify_blob(sha_str)
                if not ok:
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ACCOUNTING,
                            severity="invalid",
                            code="BLOB_INTEGRITY_OR_SECRET_LEAK",
                            message=f"Blob verification failed for '{ref_name}' on event '{eid}': {reason}.",
                            event_id=eid or None,
                            scenario_id=sid,
                            details={"ref_name": str(ref_name), "sha256": sha_str, "reason": reason},
                        )
                    )

    # Also verify any unreferenced content-addressed JSON files present in blobs/
    if blob_store is not None:
        for blob_file in sorted(blobs_dir.glob("*.json")):
            stem = blob_file.stem.lower()
            if stem in checked_blob_shas:
                continue
            if _HEX64_RE.match(stem):
                checked_blob_shas.add(stem)
                ok, reason = blob_store.verify_blob(stem)
                if not ok:
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ACCOUNTING,
                            severity="invalid",
                            code="BLOB_INTEGRITY_OR_SECRET_LEAK",
                            message=f"Unreferenced blob '{blob_file.name}' failed integrity/secret check: {reason}.",
                            details={"blob_file": blob_file.name, "sha256": stem, "reason": reason},
                        )
                    )

    # ------------------------------------------------------------------
    # Layer 2: L2_ISOLATION_CLOCK (isolation, zero git remotes, virtual clock, comparability)
    # ------------------------------------------------------------------
    safe_manifest = manifest if isinstance(manifest, dict) else {}
    budget_halted = _is_budget_halted(safe_manifest, report_data)
    run_mode = str(safe_manifest.get("mode") or "run").strip().lower()
    engine_profile = (
        safe_manifest.get("engine_profile")
        if isinstance(safe_manifest.get("engine_profile"), dict)
        else {}
    )
    engine_mode = str(engine_profile.get("mode") or "dreamwiki").strip().lower()
    source_run_path = _resolve_source_run_dir(run_path, safe_manifest) if run_mode == "replay" else None

    iso = safe_manifest.get("isolation_proof")
    if not isinstance(iso, dict) or not iso:
        findings.append(
            AuditFinding(
                layer=LAYER_ISOLATION_CLOCK,
                severity="invalid",
                code="ISOLATION_VIOLATION",
                message="manifest.json is missing a valid 'isolation_proof' attestation.",
            )
        )
    else:
        # Host config check (accepts both external_config_mounted and uses_host_gemini_config)
        has_config_flag = ("external_config_mounted" in iso) or ("uses_host_gemini_config" in iso)
        if not has_config_flag:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="ISOLATION_VIOLATION",
                    message="isolation_proof lacks host config isolation flag ('external_config_mounted' or 'uses_host_gemini_config').",
                )
            )
        else:
            if "external_config_mounted" in iso and iso.get("external_config_mounted") is not False:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="ISOLATION_VIOLATION",
                        message=f"isolation_proof.external_config_mounted must be False (got {iso.get('external_config_mounted')!r}).",
                    )
                )
            if "uses_host_gemini_config" in iso and iso.get("uses_host_gemini_config") is not False:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="ISOLATION_VIOLATION",
                        message=f"isolation_proof.uses_host_gemini_config must be False (got {iso.get('uses_host_gemini_config')!r}).",
                    )
                )

        # Personal repo check (accepts both personal_repo_accessed and uses_host_memory_repo)
        has_repo_flag = ("personal_repo_accessed" in iso) or ("uses_host_memory_repo" in iso)
        if not has_repo_flag:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="ISOLATION_VIOLATION",
                    message="isolation_proof lacks personal repo isolation flag ('personal_repo_accessed' or 'uses_host_memory_repo').",
                )
            )
        else:
            if "personal_repo_accessed" in iso and iso.get("personal_repo_accessed") is not False:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="ISOLATION_VIOLATION",
                        message=f"isolation_proof.personal_repo_accessed must be False (got {iso.get('personal_repo_accessed')!r}).",
                    )
                )
            if "uses_host_memory_repo" in iso and iso.get("uses_host_memory_repo") is not False:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="ISOLATION_VIOLATION",
                        message=f"isolation_proof.uses_host_memory_repo must be False (got {iso.get('uses_host_memory_repo')!r}).",
                    )
                )

        if "inside_run_dir" in iso and iso.get("inside_run_dir") is not True:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="ISOLATION_VIOLATION",
                    message=f"isolation_proof.inside_run_dir must be True (got {iso.get('inside_run_dir')!r}).",
                )
            )
        if "has_zero_remotes" in iso and iso.get("has_zero_remotes") is not True:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="ISOLATION_VIOLATION",
                    message=f"isolation_proof.has_zero_remotes must be True (got {iso.get('has_zero_remotes')!r}).",
                )
            )
        if "initial_wiki_card_count" in iso and int(iso.get("initial_wiki_card_count") or 0) != 0:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="ISOLATION_VIOLATION",
                    message=f"Empty sandbox brain had non-zero initial_wiki_card_count={iso.get('initial_wiki_card_count')}.",
                )
            )

        # Reject any .gemini/config path reference in isolation_proof or manifest
        iso_serialized = json.dumps(iso, ensure_ascii=False).replace("\\", "/").lower()
        if ".gemini/config" in iso_serialized:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="ISOLATION_VIOLATION",
                    message="Forbidden '.gemini/config' path detected in isolation_proof.",
                )
            )

        # Verify all declared sandbox roots live inside run_dir (or source_run_dir for replay)
        allowed_roots: List[Path] = [run_path]
        if run_mode == "replay" and source_run_path is not None:
            allowed_roots.append(source_run_path)
        manifest_run_dir = str(safe_manifest.get("run_dir") or "").strip() or None

        candidate_roots: List[Tuple[str, str]] = []
        for key in ("sandbox_repo_dir", "runtime_dir", "sandbox_root"):
            val = iso.get(key)
            if isinstance(val, str) and val.strip():
                candidate_roots.append((f"isolation_proof.{key}", val.strip()))
        raw_roots = iso.get("sandbox_roots")
        if isinstance(raw_roots, list):
            for i, val in enumerate(raw_roots):
                if isinstance(val, str) and val.strip():
                    candidate_roots.append((f"isolation_proof.sandbox_roots[{i}]", val.strip()))
        elif isinstance(raw_roots, dict):
            for k, val in raw_roots.items():
                if isinstance(val, str) and val.strip():
                    candidate_roots.append((f"isolation_proof.sandbox_roots.{k}", val.strip()))

        for sid, paths in _extract_sandbox_repo_entries(safe_manifest).items():
            for p_str in paths:
                candidate_roots.append((f"sandbox_repos.{sid}", p_str))

        for label, raw_p in candidate_roots:
            ok, reason = _check_root_containment(raw_p, allowed_roots, manifest_run_dir, run_path)
            if not ok:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="ISOLATION_VIOLATION",
                        message=f"Sandbox root '{label}' fails containment boundary: {reason}.",
                        details={"field": label, "path": raw_p, "reason": reason},
                    )
                )

    # Audit Docker container isolation proof whenever docker_agy is used or proof is present
    container_isolation_checked = _audit_layer2_isolation_clock(safe_manifest, iso, events, findings)

    # Verify every discovered sandbox git repo has ZERO configured git remotes
    checked_repos = _discover_sandbox_git_repos(run_path, safe_manifest, source_run_path)
    for repo_dir in checked_repos:
        ok, remotes, err = _git_list_remotes(repo_dir)
        if not ok:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="ISOLATION_VIOLATION",
                    message=f"Failed to inspect git remotes in sandbox repo '{repo_dir}': {err}.",
                    details={"repo": str(repo_dir), "error": err},
                )
            )
        elif remotes:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="SANDBOX_REMOTE_PRESENT",
                    message=f"Sandbox git repo '{repo_dir}' has non-empty git remotes: {remotes}.",
                    details={"repo": str(repo_dir), "remotes": remotes},
                )
            )

    # Frozen Brain Replay invariant: replay mode must contain zero E2_DREAM events
    if run_mode == "replay":
        for ev in events:
            if ev.get("event_type") == "E2_DREAM":
                eid = str(ev.get("event_id") or "")
                sid = str(ev.get("scenario_id") or "default")
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="REPLAY_CONTAINS_DREAM",
                        message=(
                            f"Replay run contains forbidden E2_DREAM event '{eid}' in scenario '{sid}'; "
                            "Frozen Brain Replay must execute only E4-E6 with zero Dream calls."
                        ),
                        event_id=eid or None,
                        scenario_id=sid,
                        details={"mode": run_mode, "event_type": "E2_DREAM"},
                    )
                )

    # Virtual clock integrity check (E2_DREAM and E4_RECALL)
    clock_events: List[Dict[str, Any]] = []
    events_by_scenario: Dict[str, List[Dict[str, Any]]] = {}
    for ev in events:
        sid = str(ev.get("scenario_id") or "default")
        events_by_scenario.setdefault(sid, []).append(ev)
        if ev.get("event_type") in ("E2_DREAM", "E4_RECALL"):
            clock_events.append(ev)
            eid = str(ev.get("event_id") or "")
            v_date = str(ev.get("virtual_date") or "").strip()
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            as_of = str(payload.get("as_of_date") or "").strip()
            if not _is_valid_iso_date(v_date) or not _is_valid_iso_date(as_of) or as_of != v_date:
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="invalid",
                        code="VIRTUAL_CLOCK_MISMATCH",
                        message=(
                            f"Event '{eid}' ({ev.get('event_type')}) has virtual_date='{v_date}' "
                            f"but payload.as_of_date='{as_of}'."
                        ),
                        event_id=eid or None,
                        scenario_id=sid,
                        details={"virtual_date": v_date, "as_of_date": as_of},
                    )
                )

    # Virtual clock frozen check across per-scenario and declared YAML dates
    declared_yaml_dates = _load_declared_scenario_clock_dates(safe_manifest)
    today_iso = datetime.date.today().isoformat()
    frozen_scenarios_reported: set[str] = set()

    for sid, sc_events in events_by_scenario.items():
        sc_clock_evs = [ev for ev in sc_events if ev.get("event_type") in ("E2_DREAM", "E4_RECALL")]
        if not sc_clock_evs:
            continue
        sc_clock_vdates = {
            str(ev.get("virtual_date") or "").strip()[:10]
            for ev in sc_clock_evs
            if _is_valid_iso_date(str(ev.get("virtual_date") or "").strip()[:10])
        }
        sc_clock_as_of = {
            str((ev.get("payload") or {}).get("as_of_date") or "").strip()[:10]
            for ev in sc_clock_evs
            if isinstance(ev.get("payload"), dict)
            and _is_valid_iso_date(str((ev.get("payload") or {}).get("as_of_date") or "").strip()[:10])
        }
        sc_e1_vdates = {
            str(ev.get("virtual_date") or "").strip()[:10]
            for ev in sc_events
            if str(ev.get("event_type") or "").startswith("E1_")
            and _is_valid_iso_date(str(ev.get("virtual_date") or "").strip()[:10])
        }
        sc_all_vdates = sc_e1_vdates | sc_clock_vdates
        yaml_dates = declared_yaml_dates.get(sid, set())

        frozen_reason = ""
        if len(sc_clock_vdates) >= 2 and len(sc_clock_as_of) <= 1:
            frozen_reason = (
                f"clock events span {len(sc_clock_vdates)} virtual_dates ({sorted(sc_clock_vdates)}) "
                f"but all as_of_date values collapsed to {sorted(sc_clock_as_of)}"
            )
        elif (not budget_halted) and len(yaml_dates) >= 2 and len(sc_clock_as_of) <= 1:
            frozen_reason = (
                f"scenario YAML defines {len(yaml_dates)} clock dates ({sorted(yaml_dates)}) "
                f"but trace as_of_date values collapsed to {sorted(sc_clock_as_of)}"
            )
        elif len(sc_clock_evs) >= 2 and len(sc_all_vdates) >= 2 and len(sc_clock_as_of) == 1:
            only_as_of = next(iter(sc_clock_as_of))
            if only_as_of == today_iso and today_iso not in sc_e1_vdates:
                frozen_reason = (
                    f"all {len(sc_clock_evs)} E2/E4 events collapsed to real today ({today_iso}) "
                    f"despite timeline spanning {sorted(sc_all_vdates)}"
                )
        elif len(sc_clock_as_of) == 1:
            only_as_of = next(iter(sc_clock_as_of))
            if only_as_of == today_iso and sc_clock_vdates and only_as_of not in sc_clock_vdates:
                frozen_reason = (
                    f"clock as_of_date frozen at real today ({today_iso}) instead of scenario virtual_date(s) {sorted(sc_clock_vdates)}"
                )

        if frozen_reason:
            frozen_scenarios_reported.add(sid)
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="VIRTUAL_CLOCK_FROZEN",
                    message=f"Virtual clock appears frozen in scenario '{sid}': {frozen_reason}.",
                    scenario_id=sid,
                    details={
                        "clock_virtual_dates": sorted(sc_clock_vdates),
                        "clock_as_of_dates": sorted(sc_clock_as_of),
                        "e1_virtual_dates": sorted(sc_e1_vdates),
                        "yaml_declared_dates": sorted(yaml_dates),
                    },
                )
            )

    # Run-wide frozen clock safeguard when multiple scenarios span >= 2 virtual dates
    if clock_events and not frozen_scenarios_reported:
        all_clock_vdates = {
            str(ev.get("virtual_date") or "").strip()[:10]
            for ev in clock_events
            if _is_valid_iso_date(str(ev.get("virtual_date") or "").strip()[:10])
        }
        all_clock_as_of = {
            str((ev.get("payload") or {}).get("as_of_date") or "").strip()[:10]
            for ev in clock_events
            if isinstance(ev.get("payload"), dict)
            and _is_valid_iso_date(str((ev.get("payload") or {}).get("as_of_date") or "").strip()[:10])
        }
        if len(all_clock_vdates) >= 2 and len(all_clock_as_of) <= 1:
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="invalid",
                    code="VIRTUAL_CLOCK_FROZEN",
                    message=(
                        f"Virtual clock frozen across entire run: E2/E4 events span {sorted(all_clock_vdates)} "
                        f"but all as_of_date values collapsed to {sorted(all_clock_as_of)}."
                    ),
                    details={
                        "all_clock_virtual_dates": sorted(all_clock_vdates),
                        "all_clock_as_of_dates": sorted(all_clock_as_of),
                    },
                )
            )

    # Single-variable comparability check when baseline_dir is provided
    comparability_info: Optional[Dict[str, Any]] = None
    if baseline_dir is not None:
        base_path = Path(baseline_dir).resolve()
        base_manifest_path = base_path / "manifest.json"
        if not base_manifest_path.is_file():
            comparability_info = {
                "baseline_dir": str(base_path),
                "baseline_manifest_found": False,
                "same_dataset_manifest": False,
                "same_code_commit": False,
            }
            findings.append(
                AuditFinding(
                    layer=LAYER_ISOLATION_CLOCK,
                    severity="contested",
                    code="COMPARABILITY_DRIFT",
                    message=f"Baseline manifest.json not found at {base_manifest_path}.",
                    details=comparability_info,
                )
            )
        else:
            try:
                base_manifest = RunManifest.load(base_manifest_path)
                same_dataset = base_manifest.get("dataset_manifest") == safe_manifest.get("dataset_manifest")
                same_code = (
                    base_manifest.get("code_commit_sha") == safe_manifest.get("code_commit_sha")
                    and base_manifest.get("dirty_diff_hash") == safe_manifest.get("dirty_diff_hash")
                )
                same_engine = base_manifest.get("engine_profile") == safe_manifest.get("engine_profile")
                same_model = base_manifest.get("model_profile") == safe_manifest.get("model_profile")
                comparability_info = {
                    "baseline_dir": str(base_path),
                    "baseline_run_id": str(base_manifest.get("run_id") or base_path.name),
                    "same_dataset_manifest": same_dataset,
                    "same_code_commit": same_code,
                    "same_engine_profile": same_engine,
                    "same_model_profile": same_model,
                }
                if not same_dataset or not same_code:
                    drift_reasons = []
                    if not same_dataset:
                        drift_reasons.append("dataset_manifest_mismatch")
                    if not same_code:
                        drift_reasons.append("code_commit_or_dirty_diff_mismatch")
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ISOLATION_CLOCK,
                            severity="contested",
                            code="COMPARABILITY_DRIFT",
                            message=f"Baseline comparability check failed ({', '.join(drift_reasons)}).",
                            details=comparability_info,
                        )
                    )
                if not same_engine and not same_model:
                    findings.append(
                        AuditFinding(
                            layer=LAYER_ISOLATION_CLOCK,
                            severity="warning",
                            code="MULTI_VARIABLE_DIFF",
                            message="Both engine_profile and model_profile changed between baseline and candidate.",
                            details=comparability_info,
                        )
                    )
            except Exception as exc:
                comparability_info = {"baseline_dir": str(base_path), "error": str(exc)}
                findings.append(
                    AuditFinding(
                        layer=LAYER_ISOLATION_CLOCK,
                        severity="contested",
                        code="COMPARABILITY_DRIFT",
                        message=f"Failed to load baseline manifest.json: {exc}",
                        details=comparability_info,
                    )
                )

    # ------------------------------------------------------------------
    # Layer 3: L3_CAUSAL_TRACE (all FAILs + seeded PASS sample reverse inspection)
    # ------------------------------------------------------------------
    verdict_events = [ev for ev in events if ev.get("event_type") == "E6_VERDICT"]
    fail_verdicts = [ev for ev in verdict_events if not _verdict_passed(ev.get("payload") or {})]
    pass_verdicts = [ev for ev in verdict_events if _verdict_passed(ev.get("payload") or {})]

    rng = random.Random(sample_seed)
    if sample_pass_count <= 0:
        sampled_pass: List[Dict[str, Any]] = []
    elif len(pass_verdicts) <= sample_pass_count:
        sampled_pass = list(pass_verdicts)
    else:
        sampled_pass = rng.sample(pass_verdicts, sample_pass_count)
        pass_order = {str(ev.get("event_id") or ""): i for i, ev in enumerate(pass_verdicts)}
        sampled_pass.sort(key=lambda ev: pass_order.get(str(ev.get("event_id") or ""), 0))

    audited_fail_event_ids = [str(ev.get("event_id") or "") for ev in fail_verdicts]
    audited_pass_event_ids = [str(ev.get("event_id") or "") for ev in sampled_pass]
    audited_verdicts = fail_verdicts + sampled_pass

    verified_commits: set[str] = set()
    checked_recall_ids: set[str] = set()
    checked_dream_ids: set[str] = set()
    verified_dream_diffs: Dict[str, str] = {}
    verified_freshness_items = 0

    half_life_days = float(engine_profile.get("volatile_half_life_days", 90.0))
    decay_floor = float(engine_profile.get("volatile_decay_floor", 0.75))

    for v_ev in audited_verdicts:
        v_eid = str(v_ev.get("event_id") or "")
        sid = str(v_ev.get("scenario_id") or "default")
        v_payload = v_ev.get("payload") if isinstance(v_ev.get("payload"), dict) else {}

        # 1. Verdict consistency against whitebox & consumer sub-checks
        passed_bool = _verdict_passed(v_payload)
        raw_verdict_str = str(v_payload.get("verdict") or "").strip().upper()
        wb_passed = _extract_subcheck_passed(v_payload, "whitebox", "whitebox_passed")
        cons_passed = _extract_subcheck_passed(v_payload, "consumer", "consumer_passed")
        ent_passed = _extract_subcheck_passed(v_payload, "entropy", "entropy_passed")
        judge_passed = _extract_subcheck_passed(v_payload, "judge", "judge_passed")

        if raw_verdict_str in ("PASS", "FAIL") and "passed" in v_payload:
            if (raw_verdict_str == "PASS") != bool(v_payload.get("passed")):
                findings.append(
                    AuditFinding(
                        layer=LAYER_CAUSAL_TRACE,
                        severity="contested",
                        code="VERDICT_EVIDENCE_CONTRADICTION",
                        message=(
                            f"E6_VERDICT '{v_eid}' has conflicting verdict='{raw_verdict_str}' "
                            f"and passed={v_payload.get('passed')!r}."
                        ),
                        event_id=v_eid,
                        scenario_id=sid,
                        details={"verdict": raw_verdict_str, "passed": v_payload.get("passed")},
                    )
                )

        if passed_bool:
            contradictions: List[str] = []
            if wb_passed is False:
                contradictions.append("whitebox.passed=False")
            if cons_passed is False:
                contradictions.append("consumer.passed=False")
            if ent_passed is False:
                contradictions.append("entropy.passed=False")
            if judge_passed is False:
                contradictions.append("judge.passed=False")
            if contradictions:
                findings.append(
                    AuditFinding(
                        layer=LAYER_CAUSAL_TRACE,
                        severity="contested",
                        code="VERDICT_EVIDENCE_CONTRADICTION",
                        message=(
                            f"E6_VERDICT '{v_eid}' reported PASS despite failing evidence: "
                            f"{', '.join(contradictions)}."
                        ),
                        event_id=v_eid,
                        scenario_id=sid,
                        details={
                            "verdict": raw_verdict_str or "PASS",
                            "whitebox_passed": wb_passed,
                            "consumer_passed": cons_passed,
                            "entropy_passed": ent_passed,
                            "judge_passed": judge_passed,
                        },
                    )
                )

        # 2. Walk parent_ids DAG backward to E5_CONSUMER, E4_RECALL, E2_DREAM
        ancestors = _collect_ancestors(v_eid, events_by_id, event_order)
        consumer_evs = [ev for ev in ancestors if ev.get("event_type") == "E5_CONSUMER"]
        recall_evs = [ev for ev in ancestors if ev.get("event_type") == "E4_RECALL"]
        dream_evs = [ev for ev in ancestors if ev.get("event_type") == "E2_DREAM"]

        consumer_ev = consumer_evs[-1] if consumer_evs else None
        recall_ev = recall_evs[-1] if recall_evs else None

        # 3. Inspect E4_RECALL formatted_hint blob & E5_CONSUMER prompt/response blobs
        formatted_hint_text = ""
        recall_blob_data: Optional[Dict[str, Any]] = None
        if recall_ev is not None:
            r_payload = recall_ev.get("payload") if isinstance(recall_ev.get("payload"), dict) else {}
            r_blob_refs = recall_ev.get("blob_refs") if isinstance(recall_ev.get("blob_refs"), dict) else {}
            hint_sha = (
                r_blob_refs.get("formatted_hint_blob")
                or r_blob_refs.get("hint_blob")
                or r_blob_refs.get("recall_blob")
                or r_payload.get("formatted_hint_blob")
            )
            if blob_store is not None:
                candidate_shas: List[str] = []
                if hint_sha:
                    candidate_shas.append(str(hint_sha))
                for ref_sha in r_blob_refs.values():
                    s_val = str(ref_sha or "").strip()
                    if s_val and s_val not in candidate_shas:
                        candidate_shas.append(s_val)
                for cand_sha in candidate_shas:
                    try:
                        loaded = blob_store.get_json(cand_sha)
                        if isinstance(loaded, dict) and ("formatted_hint" in loaded or "items" in loaded):
                            recall_blob_data = loaded
                            formatted_hint_text = str(loaded.get("formatted_hint") or "")
                            break
                        if isinstance(loaded, str) and not formatted_hint_text:
                            formatted_hint_text = loaded
                    except Exception:
                        continue
            if not formatted_hint_text and isinstance(r_payload.get("formatted_hint"), str):
                formatted_hint_text = str(r_payload["formatted_hint"])

        if consumer_ev is not None:
            c_eid = str(consumer_ev.get("event_id") or "")
            c_payload = consumer_ev.get("payload") if isinstance(consumer_ev.get("payload"), dict) else {}
            c_blob_refs = consumer_ev.get("blob_refs") if isinstance(consumer_ev.get("blob_refs"), dict) else {}

            prompt_parts: List[str] = []
            if blob_store is not None:
                seen_c_shas: set[str] = set()
                # Inspect all blob_refs on E5_CONSUMER; classify prompt vs response blobs flexibly
                prompt_shas: List[str] = []
                response_shas: List[str] = []
                other_shas: List[str] = []

                all_c_refs: List[Tuple[str, Any]] = list(c_blob_refs.items())
                for fallback_key in (
                    "prompt_blob",
                    "request_blob",
                    "input_blob",
                    "consumer_blob",
                    "response_blob",
                    "output_blob",
                ):
                    if fallback_key not in c_blob_refs and c_payload.get(fallback_key):
                        all_c_refs.append((fallback_key, c_payload[fallback_key]))

                for ref_key, raw_sha in all_c_refs:
                    sha = str(raw_sha or "").strip()
                    if not sha or sha in seen_c_shas:
                        continue
                    seen_c_shas.add(sha)
                    k_low = str(ref_key).lower()
                    is_resp_only = any(tok in k_low for tok in ("response", "output", "answer")) and not any(
                        tok in k_low for tok in ("prompt", "request", "input", "io", "interaction")
                    )
                    if is_resp_only:
                        response_shas.append(sha)
                    elif any(
                        tok in k_low
                        for tok in ("prompt", "request", "input", "message", "consumer", "llm", "io", "interaction")
                    ):
                        prompt_shas.append(sha)
                    else:
                        other_shas.append(sha)

                for sha in prompt_shas or other_shas:
                    try:
                        blob_obj = blob_store.get_json(sha)
                        extracted = _extract_prompt_text_from_blob(blob_obj)
                        if extracted.strip():
                            prompt_parts.append(extracted)
                    except Exception:
                        pass

                for sha in response_shas:
                    try:
                        blob_store.get_json(sha)
                    except Exception:
                        pass

            if not prompt_parts:
                for inline_key in ("user_prompt", "prompt", "system_prompt"):
                    val = c_payload.get(inline_key)
                    if isinstance(val, str) and val.strip():
                        prompt_parts.append(val)

            prompt_text = "\n".join(prompt_parts)
            if formatted_hint_text.strip() and not _hint_appears_in_prompt(formatted_hint_text, prompt_text):
                findings.append(
                    AuditFinding(
                        layer=LAYER_CAUSAL_TRACE,
                        severity="contested",
                        code="HINT_NOT_INJECTED_IN_PROMPT",
                        message=(
                            f"E4_RECALL produced non-empty formatted_hint ({len(formatted_hint_text)} chars) "
                            f"that was not found in E5_CONSUMER '{c_eid}' prompt payload."
                        ),
                        event_id=c_eid,
                        scenario_id=sid,
                        details={
                            "verdict_event_id": v_eid,
                            "recall_event_id": str(recall_ev.get("event_id") or "") if recall_ev else None,
                            "hint_preview": formatted_hint_text[:120],
                        },
                    )
                )

        # 4. E4_RECALL Git commit existence & volatile freshness math spot-check (dreamwiki mode)
        if recall_ev is not None and engine_mode == "dreamwiki":
            r_eid = str(recall_ev.get("event_id") or "")
            if r_eid not in checked_recall_ids:
                checked_recall_ids.add(r_eid)
                r_payload = recall_ev.get("payload") if isinstance(recall_ev.get("payload"), dict) else {}
                r_commit = str(r_payload.get("repo_commit_sha") or "").strip()
                repo_dir = _resolve_scenario_git_repo(sid, r_payload, run_path, safe_manifest, source_run_path)

                if not r_commit or repo_dir is None or not _git_commit_exists(repo_dir, r_commit):
                    findings.append(
                        AuditFinding(
                            layer=LAYER_CAUSAL_TRACE,
                            severity="invalid",
                            code="MISSING_SANDBOX_COMMIT",
                            message=(
                                f"E4_RECALL '{r_eid}' references missing or unverifiable sandbox commit "
                                f"'{r_commit}'."
                            ),
                            event_id=r_eid,
                            scenario_id=sid,
                            details={
                                "repo_commit_sha": r_commit,
                                "sandbox_repo": str(repo_dir) if repo_dir else None,
                            },
                        )
                    )
                else:
                    verified_commits.add(r_commit)

                # Spot-check freshness_factor math on recalled items
                diagnostics = r_payload.get("diagnostics") if isinstance(r_payload.get("diagnostics"), dict) else {}
                if "apply_freshness_decay" in diagnostics and diagnostics["apply_freshness_decay"] is not None:
                    apply_decay = bool(diagnostics["apply_freshness_decay"])
                else:
                    apply_decay = bool(engine_profile.get("enable_volatile_decay", True))

                items = r_payload.get("items")
                if not isinstance(items, list) and isinstance(recall_blob_data, dict):
                    items = recall_blob_data.get("items")
                as_of_obj = _parse_iso_date(r_payload.get("as_of_date") or recall_ev.get("virtual_date"))

                if isinstance(items, list):
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        volatility = str(item.get("volatility") or "").strip().lower()
                        recorded_factor = item.get("freshness_factor")
                        if recorded_factor is None:
                            continue

                        if apply_decay and volatility == "volatile":
                            verified_freshness_items += 1
                            age_days: Optional[int] = None
                            item_verified = _parse_iso_date(item.get("verified_at") or item.get("updated"))
                            if as_of_obj is not None and item_verified is not None:
                                age_days = max(0, (as_of_obj - item_verified).days)
                            elif item.get("age_days") is not None:
                                try:
                                    age_days = max(0, int(item["age_days"]))
                                except (TypeError, ValueError):
                                    age_days = None

                            expected_factor = compute_freshness_factor(
                                "volatile",
                                age_days,
                                half_life_days=half_life_days,
                                decay_floor=decay_floor,
                            )
                            try:
                                actual_factor = float(recorded_factor)
                            except (TypeError, ValueError):
                                actual_factor = -1.0

                            if abs(actual_factor - expected_factor) > _FRESHNESS_TOLERANCE:
                                findings.append(
                                    AuditFinding(
                                        layer=LAYER_CAUSAL_TRACE,
                                        severity="invalid",
                                        code="FRESHNESS_MATH_MISMATCH",
                                        message=(
                                            f"E4_RECALL '{r_eid}' volatile item '{item.get('slug')}' has "
                                            f"freshness_factor={recorded_factor} vs expected={expected_factor} "
                                            f"(age_days={age_days})."
                                        ),
                                        event_id=r_eid,
                                        scenario_id=sid,
                                        details={
                                            "slug": item.get("slug"),
                                            "volatility": volatility,
                                            "age_days": age_days,
                                            "recorded_age_days": item.get("age_days"),
                                            "recorded_freshness_factor": recorded_factor,
                                            "expected_freshness_factor": expected_factor,
                                            "half_life_days": half_life_days,
                                            "decay_floor": decay_floor,
                                        },
                                    )
                                )
                        elif (not apply_decay) or volatility in ("timeless", "evolving"):
                            try:
                                actual_factor = float(recorded_factor)
                            except (TypeError, ValueError):
                                actual_factor = -1.0
                            if abs(actual_factor - 1.0) > _FRESHNESS_TOLERANCE:
                                findings.append(
                                    AuditFinding(
                                        layer=LAYER_CAUSAL_TRACE,
                                        severity="invalid",
                                        code="FRESHNESS_MATH_MISMATCH",
                                        message=(
                                            f"E4_RECALL '{r_eid}' item '{item.get('slug')}' "
                                            f"(volatility={volatility}, apply_decay={apply_decay}) "
                                            f"has unexpected freshness_factor={recorded_factor} (expected 1.0)."
                                        ),
                                        event_id=r_eid,
                                        scenario_id=sid,
                                        details={
                                            "slug": item.get("slug"),
                                            "volatility": volatility,
                                            "apply_freshness_decay": apply_decay,
                                            "recorded_freshness_factor": recorded_factor,
                                            "expected_freshness_factor": 1.0,
                                        },
                                    )
                                )

        # 5. Verify ancestor E2_DREAM git commits and git diff --stat
        for d_ev in dream_evs:
            d_eid = str(d_ev.get("event_id") or "")
            if d_eid in checked_dream_ids:
                continue
            checked_dream_ids.add(d_eid)
            d_sid = str(d_ev.get("scenario_id") or sid)
            d_payload = d_ev.get("payload") if isinstance(d_ev.get("payload"), dict) else {}
            before_sha = str(d_payload.get("repo_commit_before") or "").strip()
            after_sha = str(d_payload.get("repo_commit_after") or "").strip()
            repo_dir = _resolve_scenario_git_repo(d_sid, d_payload, run_path, safe_manifest, source_run_path)

            before_ok = bool(repo_dir and before_sha and _git_commit_exists(repo_dir, before_sha))
            after_ok = bool(repo_dir and after_sha and _git_commit_exists(repo_dir, after_sha))
            if not before_ok:
                findings.append(
                    AuditFinding(
                        layer=LAYER_CAUSAL_TRACE,
                        severity="invalid",
                        code="MISSING_SANDBOX_COMMIT",
                        message=f"E2_DREAM '{d_eid}' repo_commit_before '{before_sha}' not found in sandbox Git.",
                        event_id=d_eid,
                        scenario_id=d_sid,
                        details={"field": "repo_commit_before", "commit": before_sha, "sandbox_repo": str(repo_dir) if repo_dir else None},
                    )
                )
            else:
                verified_commits.add(before_sha)

            if not after_ok:
                findings.append(
                    AuditFinding(
                        layer=LAYER_CAUSAL_TRACE,
                        severity="invalid",
                        code="MISSING_SANDBOX_COMMIT",
                        message=f"E2_DREAM '{d_eid}' repo_commit_after '{after_sha}' not found in sandbox Git.",
                        event_id=d_eid,
                        scenario_id=d_sid,
                        details={"field": "repo_commit_after", "commit": after_sha, "sandbox_repo": str(repo_dir) if repo_dir else None},
                    )
                )
            else:
                verified_commits.add(after_sha)

            if before_ok and after_ok and repo_dir is not None:
                diff_ok, diff_stat = _git_diff_stat(repo_dir, before_sha, after_sha)
                if not diff_ok:
                    findings.append(
                        AuditFinding(
                            layer=LAYER_CAUSAL_TRACE,
                            severity="invalid",
                            code="SANDBOX_GIT_DIFF_FAILED",
                            message=f"git diff --stat {before_sha[:10]}..{after_sha[:10]} failed for E2_DREAM '{d_eid}': {diff_stat}.",
                            event_id=d_eid,
                            scenario_id=d_sid,
                            details={"before": before_sha, "after": after_sha, "error": diff_stat},
                        )
                    )
                else:
                    verified_dream_diffs[d_eid] = diff_stat or "(no file changes)"

    # ------------------------------------------------------------------
    # Layer 4: L4_VERDICT (final deterministic adjudication & output)
    # ------------------------------------------------------------------
    verdict = _compute_verdict(findings)
    invalid_count = sum(1 for f in findings if f.severity == "invalid")
    contested_count = sum(1 for f in findings if f.severity == "contested")
    warning_count = sum(1 for f in findings if f.severity == "warning")

    if verdict == "INVALID":
        rationale = f"Found {invalid_count} invalid integrity/isolation/clock/commit finding(s)."
    elif verdict == "CONTESTED":
        rationale = f"Found 0 invalid findings and {contested_count} contested causal/comparability finding(s)."
    else:
        rationale = "All four audit layers passed with zero invalid or contested findings."

    run_id = str(safe_manifest.get("run_id") or (report_data or {}).get("run_id") or run_path.name)
    recomputed_pass_rate = (
        recomputed["metrics"]["overall_pass_rate"]["value"]
        if recomputed and isinstance(recomputed.get("metrics"), dict)
        else None
    )

    findings_dicts = [f.to_dict() for f in findings]

    audit_result: Dict[str, Any] = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "run_id": run_id,
        "run_dir": str(run_path),
        "audited_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "verdict": verdict,
        "summary": {
            "verdict": verdict,
            "budget_halted": budget_halted,
            "total_findings": len(findings),
            "invalid_count": invalid_count,
            "contested_count": contested_count,
            "warning_count": warning_count,
            "total_events": len(events),
            "total_verdicts": len(verdict_events),
            "audited_fail_count": len(audited_fail_event_ids),
            "audited_pass_count": len(audited_pass_event_ids),
            "sample_pass_count": int(sample_pass_count),
            "sample_seed": int(sample_seed),
        },
        "layers": {
            LAYER_ACCOUNTING: {
                "status": _layer_status(findings, LAYER_ACCOUNTING),
                "finding_count": sum(1 for f in findings if f.layer == LAYER_ACCOUNTING),
                "checked_events": len(events),
                "checked_blobs": len(checked_blob_shas),
                "recomputed_pass_rate": recomputed_pass_rate,
                "findings": [f for f in findings_dicts if f["layer"] == LAYER_ACCOUNTING],
            },
            LAYER_ISOLATION_CLOCK: {
                "status": _layer_status(findings, LAYER_ISOLATION_CLOCK),
                "finding_count": sum(1 for f in findings if f.layer == LAYER_ISOLATION_CLOCK),
                "checked_repos": [str(r) for r in checked_repos],
                "checked_clock_events": len(clock_events),
                "container_isolation_checked": container_isolation_checked,
                "comparability": comparability_info,
                "findings": [f for f in findings_dicts if f["layer"] == LAYER_ISOLATION_CLOCK],
            },
            LAYER_CAUSAL_TRACE: {
                "status": _layer_status(findings, LAYER_CAUSAL_TRACE),
                "finding_count": sum(1 for f in findings if f.layer == LAYER_CAUSAL_TRACE),
                "audited_fail_event_ids": audited_fail_event_ids,
                "audited_pass_event_ids": audited_pass_event_ids,
                "verified_commits_count": len(verified_commits),
                "verified_dream_diffs_count": len(verified_dream_diffs),
                "verified_freshness_items": verified_freshness_items,
                "findings": [f for f in findings_dicts if f["layer"] == LAYER_CAUSAL_TRACE],
            },
            LAYER_VERDICT: {
                "status": verdict,
                "verdict": verdict,
                "finding_count": 0,
                "rationale": rationale,
            },
        },
        "audited_fail_event_ids": audited_fail_event_ids,
        "audited_pass_event_ids": audited_pass_event_ids,
        "findings": findings_dicts,
    }

    if write_files and run_path.is_dir():
        (run_path / "audit_report.json").write_text(
            json.dumps(audit_result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (run_path / "audit_report.md").write_text(
            render_audit_markdown(audit_result),
            encoding="utf-8",
            newline="\n",
        )

    return audit_result


def _fmt_event_ids(ids: List[str], limit: int = 12) -> str:
    if not ids:
        return "-"
    if len(ids) <= limit:
        return ", ".join(f"`{x}`" for x in ids)
    head = ", ".join(f"`{x}`" for x in ids[:limit])
    return f"{head} (+{len(ids) - limit} more)"


def render_audit_markdown(audit: Dict[str, Any]) -> str:
    """Render structured reverse-audit result into a concise human/agent-readable Markdown verdict."""
    run_id = str(audit.get("run_id") or "unknown")
    verdict = str(audit.get("verdict") or "INVALID")
    summary = audit.get("summary") or {}
    layers = audit.get("layers") or {}
    findings = audit.get("findings") or []

    l1 = layers.get(LAYER_ACCOUNTING) or {}
    l2 = layers.get(LAYER_ISOLATION_CLOCK) or {}
    l3 = layers.get(LAYER_CAUSAL_TRACE) or {}
    l4 = layers.get(LAYER_VERDICT) or {}

    lines: List[str] = [
        f"# DreamWiki Causal Eval Reverse Audit - `{run_id}`",
        "",
        f"- **Verdict**: `{verdict}`",
        f"- **Audit Schema Version**: `{audit.get('audit_schema_version', AUDIT_SCHEMA_VERSION)}`",
        f"- **Run Directory**: `{audit.get('run_dir', '')}`",
        f"- **Audited At**: `{audit.get('audited_at', '')}`",
        f"- **Rationale**: {l4.get('rationale', '')}",
        "",
        "## Audit Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Verdict | `{verdict}` |",
        *(["| Budget Halted (Partial Run) | `True` |"] if summary.get("budget_halted") else []),
        f"| Invalid Findings | {summary.get('invalid_count', 0)} |",
        f"| Contested Findings | {summary.get('contested_count', 0)} |",
        f"| Warning Findings | {summary.get('warning_count', 0)} |",
        f"| Total Trace Events | {summary.get('total_events', 0)} |",
        f"| Total E6 Verdicts | {summary.get('total_verdicts', 0)} |",
        f"| Audited FAIL Verdicts (100%) | {summary.get('audited_fail_count', 0)} |",
        f"| Audited PASS Sample (seed={summary.get('sample_seed', 42)}) | {summary.get('audited_pass_count', 0)} |",
        "",
        "## Four-Layer Verification Status",
        "",
        "| Layer | Status | Findings | Scope Checked |",
        "|---|---|---|---|",
        (
            f"| `{LAYER_ACCOUNTING}` | `{l1.get('status', 'FAIL')}` | {l1.get('finding_count', 0)} | "
            f"events={l1.get('checked_events', 0)}, blobs={l1.get('checked_blobs', 0)} |"
        ),
        (
            f"| `{LAYER_ISOLATION_CLOCK}` | `{l2.get('status', 'FAIL')}` | {l2.get('finding_count', 0)} | "
            f"repos={len(l2.get('checked_repos') or [])}, clock_events={l2.get('checked_clock_events', 0)}"
            f"{', container_isolation=checked' if l2.get('container_isolation_checked') else ''} |"
        ),
        (
            f"| `{LAYER_CAUSAL_TRACE}` | `{l3.get('status', 'FAIL')}` | {l3.get('finding_count', 0)} | "
            f"commits={l3.get('verified_commits_count', 0)}, dream_diffs={l3.get('verified_dream_diffs_count', 0)}, "
            f"freshness_items={l3.get('verified_freshness_items', 0)} |"
        ),
        f"| `{LAYER_VERDICT}` | `{l4.get('status', verdict)}` | {l4.get('finding_count', 0)} | final adjudication |",
        "",
        "## Audited Verdict Coordinates",
        "",
        f"- **Audited FAIL Event IDs**: {_fmt_event_ids(audit.get('audited_fail_event_ids') or [])}",
        f"- **Audited PASS Sample Event IDs**: {_fmt_event_ids(audit.get('audited_pass_event_ids') or [])}",
    ]

    comp = l2.get("comparability")
    if isinstance(comp, dict):
        lines.extend(
            [
                "",
                "## Baseline Comparability",
                "",
                f"- **Baseline Dir**: `{comp.get('baseline_dir', '')}`",
                f"- **Same Dataset Manifest**: `{comp.get('same_dataset_manifest')}`",
                f"- **Same Code Commit**: `{comp.get('same_code_commit')}`",
                f"- **Same Engine Profile**: `{comp.get('same_engine_profile')}`",
                f"- **Same Model Profile**: `{comp.get('same_model_profile')}`",
            ]
        )

    lines.extend(["", "## Findings", ""])
    if not findings:
        lines.append("No integrity, isolation, clock, or causal-trace issues detected.")
    else:
        lines.extend(
            [
                "| Severity | Layer | Code | Event ID | Scenario | Message |",
                "|---|---|---|---|---|---|",
            ]
        )
        for item in findings:
            sev = str(item.get("severity") or "").upper()
            layer = str(item.get("layer") or "")
            code = str(item.get("code") or "")
            eid = f"`{item['event_id']}`" if item.get("event_id") else "-"
            sid = f"`{item['scenario_id']}`" if item.get("scenario_id") else "-"
            msg = str(item.get("message") or "").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{sev}` | `{layer}` | `{code}` | {eid} | {sid} | {msg} |")

    lines.append("")
    return "\n".join(lines)


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "AuditFinding",
    "LAYER_ACCOUNTING",
    "LAYER_CAUSAL_TRACE",
    "LAYER_ISOLATION_CLOCK",
    "LAYER_VERDICT",
    "audit_run",
    "render_audit_markdown",
]
