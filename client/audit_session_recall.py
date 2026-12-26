#!/usr/bin/env python3
"""Zero-dependency AGY session memory telemetry auditor for DreamWiki Before/After comparisons.

Scans local Antigravity (AGY) JSONL transcripts without exporting private text,
computing aggregate metrics:
  - Human main sessions vs subagent/Swarm sessions
  - Subagent L0 injection waste (count & KB)
  - PreInvocation recall trigger rate, avg KB, pointer vs excerpt split
  - L3 hits & estimated same-session self-echo rate
  - Compaction CHECKPOINT count & post-CHECKPOINT L0 recovery rate
  - Active MCP memory_* tool call count & error count
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

L0_TAG = "<personal_memory_l0_index>"
PULSE_TAG = "<personal_memory_recent_pulse>"
BROWSER_CKPT_MARKER = "# Browser Session Checkpoint"
EXCERPT_MARKER = "[Personal Memory Recall"
POINTER_MARKER = "[MemPtr]"
WEAK_POINTER_MARKER = "[MemPtr?]"
WIKILINK_SLUG_RE = re.compile(r"\[\[([^\]|#]+)")
L3_MARKER_RE = re.compile(r"\[L3\s*[·\-]|L3-pending|L3-raw")
MCP_MEM_TOOL_RE = re.compile(
    r"\b(memory_index|memory_search_raw|memory_search|memory_read|memory_graph|memory_write|memory_dream|memory_clip|memory_quarantine|memory_verify_card|memory_audit_stale|memory_audit_health|memory_flag_stale)\b"
)


def _decode_arg_str(val: Any) -> str:
    """Unwrap AGY transcript JSON-encoded tool arg strings safely."""
    if not isinstance(val, str):
        return ""
    s = val.strip()
    if not s:
        return ""
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded.strip()
        except Exception:
            return s[1:-1].replace("\\\\", "\\").strip()
    return s


def _is_browser_checkpoint(obj: Dict[str, Any]) -> bool:
    return (
        BROWSER_CKPT_MARKER in str(obj.get("content") or "")
        or BROWSER_CKPT_MARKER in str(obj.get("summary") or "")
    )


def _extract_first_timestamp(path: Path) -> Optional[datetime.datetime]:
    """Read the first step's creation timestamp from a transcript without scanning the full file."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for _ in range(25):
                ln = f.readline(65536)
                if not ln:
                    break
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                for k in ("created_at", "createdAt", "timestamp", "ts"):
                    raw = obj.get(k)
                    if isinstance(raw, str) and raw.strip():
                        dt = _parse_iso_dt(raw)
                        if dt is not None:
                            return dt
    except OSError:
        return None
    return None


def _extract_memory_read_target(tc: Dict[str, Any]) -> Optional[str]:
    """Return requested slug/target if tool_call invokes memory_read, else None."""
    tc_name = str(tc.get("name") or tc.get("tool_name") or "").strip()
    args = tc.get("args") or tc.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}

    if tc_name == "memory_read":
        raw = _decode_arg_str(args.get("target") or args.get("slug") or "")
        return Path(raw.strip("[]")).stem.lower() if raw else ""

    if tc_name == "call_mcp_tool":
        tn = _decode_arg_str(args.get("ToolName") or args.get("tool_name") or "")
        if tn == "memory_read":
            inner = args.get("Arguments") or args.get("arguments") or {}
            if isinstance(inner, str):
                try:
                    inner = json.loads(inner)
                except Exception:
                    inner = {}
            if isinstance(inner, dict):
                raw = _decode_arg_str(inner.get("target") or inner.get("slug") or "")
                return Path(raw.strip("[]")).stem.lower() if raw else ""
            return ""
    return None


def _is_memory_hub_tool_call(tc: Dict[str, Any]) -> bool:
    """Return True if an AGY PLANNER_RESPONSE tool_call invokes a memory-hub MCP tool."""
    tc_name = str(tc.get("name") or tc.get("tool_name") or "").strip()
    if MCP_MEM_TOOL_RE.search(tc_name):
        return True
    if tc_name == "call_mcp_tool":
        args = tc.get("args") or tc.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if isinstance(args, dict):
            srv = _decode_arg_str(args.get("ServerName") or args.get("server_name") or "").lower()
            tn = _decode_arg_str(args.get("ToolName") or args.get("tool_name") or "")
            if srv == "memory-hub" or MCP_MEM_TOOL_RE.search(tn):
                return True
    return False


def _parse_iso_dt(raw: str) -> Optional[datetime.datetime]:
    s = (raw or "").strip()
    if not s:
        return None
    try:
        dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def _normalize_snippet(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _discover_transcripts(brain_dir: Path) -> List[Path]:
    if not brain_dir.exists():
        return []
    found: List[Path] = []
    # Standard AGY layout: <brain>/<conv_id>/.system_generated/logs/transcript.jsonl
    for p in sorted(brain_dir.glob("*/.system_generated/logs/transcript.jsonl")):
        if p.is_file():
            found.append(p)
    if found:
        return found
    # Fallback for flat/synthetic test directories containing *.jsonl directly
    for p in sorted(brain_dir.glob("*.jsonl")):
        if p.is_file():
            found.append(p)
    return found


def _analyze_transcript(path: Path) -> Dict[str, Any]:
    session_id = path.parent.parent.parent.name if path.parent.name == "logs" else path.stem
    stat = path.stat()
    mtime_dt = datetime.datetime.fromtimestamp(stat.st_mtime)

    user_inputs: List[str] = []
    l0_injections = 0
    l0_chars = 0
    recent_pulse_injections = 0
    recall_injections = 0
    recall_chars = 0
    pointer_injections = 0
    high_pointer_injections = 0
    weak_pointer_injections = 0
    weak_only_pointer_injections = 0
    excerpt_injections = 0
    l3_hits = 0
    l3_self_echo_hits = 0
    checkpoint_count = 0
    checkpoint_recovered_count = 0
    browser_checkpoint_count = 0
    pending_checkpoint = False
    mcp_memory_calls = 0
    mcp_memory_errors = 0
    memory_read_calls = 0
    no_pointer_direct_read_calls = 0
    surfaced_pointer_slugs: set = set()
    pending_tool_is_mcp: List[bool] = []
    first_dt = _extract_first_timestamp(path)

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []

    for ln in lines:
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        etype = str(obj.get("type") or obj.get("role") or "").strip().upper()
        content = obj.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False) if content is not None else ""

        if etype in ("USER_INPUT", "USER"):
            pending_tool_is_mcp.clear()
            norm_u = _normalize_snippet(content)
            if norm_u:
                user_inputs.append(norm_u)
            continue

        if etype == "CHECKPOINT":
            if _is_browser_checkpoint(obj):
                browser_checkpoint_count += 1
            else:
                checkpoint_count += 1
                pending_checkpoint = True
            continue

        if etype == "SYSTEM_MESSAGE":
            if L0_TAG in content:
                l0_injections += 1
                l0_chars += len(content)
                if PULSE_TAG in content:
                    recent_pulse_injections += 1
                if pending_checkpoint:
                    checkpoint_recovered_count += 1
                    pending_checkpoint = False
            has_high_pointer = POINTER_MARKER in content
            has_weak_pointer = WEAK_POINTER_MARKER in content
            is_pointer = has_high_pointer or has_weak_pointer
            is_excerpt = EXCERPT_MARKER in content
            if is_pointer or is_excerpt:
                recall_injections += 1
                recall_chars += len(content)
                if is_pointer:
                    pointer_injections += 1
                    if has_high_pointer:
                        high_pointer_injections += 1
                    if has_weak_pointer:
                        weak_pointer_injections += 1
                        if not has_high_pointer:
                            weak_only_pointer_injections += 1
                if is_excerpt:
                    excerpt_injections += 1
                for m in WIKILINK_SLUG_RE.findall(content):
                    sl = Path(str(m).strip()).stem.lower()
                    if sl:
                        surfaced_pointer_slugs.add(sl)
                if L3_MARKER_RE.search(content):
                    # Count L3 bullet lines inside this recall block
                    l3_lines = [
                        row for row in content.splitlines()
                        if L3_MARKER_RE.search(row)
                        and (row.lstrip().startswith("-") or POINTER_MARKER in row or WEAK_POINTER_MARKER in row)
                    ]
                    hit_cnt = max(1, len(l3_lines))
                    l3_hits += hit_cnt
                    norm_block = _normalize_snippet(content)
                    # Detect same-session self-echo via session id match or substantial overlap with prior user turn in this session
                    echo_matched = False
                    if session_id and len(session_id) >= 6 and session_id.lower() in norm_block:
                        echo_matched = True
                    else:
                        for prev_u in user_inputs[-8:]:
                            probe = prev_u[:36].strip()
                            if len(probe) >= 16 and probe in norm_block:
                                echo_matched = True
                                break
                    if echo_matched:
                        l3_self_echo_hits += hit_cnt
            continue

        # Modern AGY transcripts emit MCP invocations inside PLANNER_RESPONSE.tool_calls
        if etype == "PLANNER_RESPONSE":
            pending_tool_is_mcp.clear()
            tool_calls = obj.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    is_mem = _is_memory_hub_tool_call(tc)
                    pending_tool_is_mcp.append(is_mem)
                    if is_mem:
                        mcp_memory_calls += 1
                        read_target = _extract_memory_read_target(tc)
                        if read_target is not None:
                            memory_read_calls += 1
                            if not read_target or read_target not in surfaced_pointer_slugs:
                                no_pointer_direct_read_calls += 1
            continue

        if etype in ("GENERIC", "MCP_TOOL") and pending_tool_is_mcp:
            is_mem = pending_tool_is_mcp.pop(0)
            if is_mem:
                status_u = str(obj.get("status") or "").strip().upper()
                if (
                    status_u == "ERROR"
                    or obj.get("isError") is True
                    or "Card not found:" in content
                    or '"isError": true' in content
                ):
                    mcp_memory_errors += 1
            continue

        # Backward-compatible counting for legacy/synthetic TOOL_CALL / MCP_CALL / TOOL_RESULT records
        tool_name = str(obj.get("tool_name") or obj.get("name") or "")
        if etype in ("TOOL_CALL", "MCP_CALL") and (
            MCP_MEM_TOOL_RE.search(tool_name) or MCP_MEM_TOOL_RE.search(content)
        ):
            mcp_memory_calls += 1
            if tool_name == "memory_read" or "memory_read" in content:
                memory_read_calls += 1
                args_obj = obj.get("arguments") or obj.get("args") or {}
                raw_tgt = ""
                if isinstance(args_obj, dict):
                    raw_tgt = _decode_arg_str(args_obj.get("target") or args_obj.get("slug") or "")
                tgt_slug = Path(raw_tgt.strip("[]")).stem.lower() if raw_tgt else ""
                if not tgt_slug or tgt_slug not in surfaced_pointer_slugs:
                    no_pointer_direct_read_calls += 1
            if "Card not found:" in content or obj.get("isError") is True:
                mcp_memory_errors += 1
        elif etype in ("TOOL_RESULT", "MCP_RESULT") and (
            "Card not found:" in content or (obj.get("isError") is True and MCP_MEM_TOOL_RE.search(str(obj)))
        ):
            mcp_memory_errors += 1

    return {
        "session_id_hash": session_id[:8],
        "mtime": mtime_dt.isoformat(timespec="seconds"),
        "created_at": first_dt.isoformat(timespec="seconds") if first_dt is not None else "",
        "is_human": len(user_inputs) > 0,
        "user_turns": len(user_inputs),
        "l0_injections": l0_injections,
        "l0_chars": l0_chars,
        "recent_pulse_injections": recent_pulse_injections,
        "recall_injections": recall_injections,
        "recall_chars": recall_chars,
        "pointer_injections": pointer_injections,
        "high_pointer_injections": high_pointer_injections,
        "weak_pointer_injections": weak_pointer_injections,
        "weak_only_pointer_injections": weak_only_pointer_injections,
        "excerpt_injections": excerpt_injections,
        "l3_hits": l3_hits,
        "l3_self_echo_hits": l3_self_echo_hits,
        "checkpoint_count": checkpoint_count,
        "checkpoint_recovered_count": checkpoint_recovered_count,
        "browser_checkpoint_count": browser_checkpoint_count,
        "mcp_memory_calls": mcp_memory_calls,
        "mcp_memory_errors": mcp_memory_errors,
        "memory_read_calls": memory_read_calls,
        "no_pointer_direct_read_calls": no_pointer_direct_read_calls,
    }


def scan_agy_sessions(
    brain_dir: Path,
    *,
    since: Optional[datetime.datetime] = None,
    until: Optional[datetime.datetime] = None,
    window_mode: str = "created",
) -> List[Dict[str, Any]]:
    sessions: List[Dict[str, Any]] = []
    mode = (window_mode or "created").strip().lower()
    for tpath in _discover_transcripts(brain_dir):
        try:
            mtime_dt = datetime.datetime.fromtimestamp(tpath.stat().st_mtime)
        except OSError:
            continue
        if mode == "created":
            ref_dt = _extract_first_timestamp(tpath) or mtime_dt
        else:
            ref_dt = mtime_dt
        if since is not None and ref_dt < since:
            continue
        if until is not None and ref_dt > until:
            continue
        sessions.append(_analyze_transcript(tpath))
    return sessions


def compute_metrics(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    human = [s for s in sessions if s["is_human"]]
    subagents = [s for s in sessions if not s["is_human"]]

    human_turns = sum(s["user_turns"] for s in human)
    recall_injections = sum(s["recall_injections"] for s in human)
    recall_chars = sum(s["recall_chars"] for s in human)
    pointer_injections = sum(s["pointer_injections"] for s in human)
    high_pointer_injections = sum(s.get("high_pointer_injections", 0) for s in human)
    weak_pointer_injections = sum(s.get("weak_pointer_injections", 0) for s in human)
    weak_only_pointer_injections = sum(s.get("weak_only_pointer_injections", 0) for s in human)
    excerpt_injections = sum(s["excerpt_injections"] for s in human)

    l3_hits = sum(s["l3_hits"] for s in human)
    l3_self_echo_hits = sum(s["l3_self_echo_hits"] for s in human)

    subagent_l0_injections = sum(s["l0_injections"] for s in subagents)
    subagent_l0_chars = sum(s["l0_chars"] for s in subagents)

    human_l0_injections = sum(s["l0_injections"] for s in human)
    human_pulse_injections = sum(s["recent_pulse_injections"] for s in human)

    checkpoints = sum(s["checkpoint_count"] for s in sessions)
    checkpoints_recovered = sum(s["checkpoint_recovered_count"] for s in sessions)
    browser_checkpoints = sum(s.get("browser_checkpoint_count", 0) for s in sessions)

    mcp_calls = sum(s["mcp_memory_calls"] for s in sessions)
    mcp_errors = sum(s["mcp_memory_errors"] for s in sessions)
    memory_read_calls = sum(s.get("memory_read_calls", 0) for s in sessions)
    direct_read_calls = sum(s.get("no_pointer_direct_read_calls", 0) for s in sessions)
    direct_read_ratio = round(direct_read_calls / memory_read_calls, 4) if memory_read_calls else 0.0

    return {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "total_sessions": len(sessions),
        "human_sessions": len(human),
        "subagent_sessions": len(subagents),
        "human_turns": human_turns,
        "human_l0_injections": human_l0_injections,
        "human_pulse_injections": human_pulse_injections,
        "subagent_l0_injections": subagent_l0_injections,
        "subagent_l0_kb": round(subagent_l0_chars / 1024.0, 2),
        "recall_injections": recall_injections,
        "pointer_injections": pointer_injections,
        "high_pointer_injections": high_pointer_injections,
        "weak_pointer_injections": weak_pointer_injections,
        "weak_only_pointer_injections": weak_only_pointer_injections,
        "excerpt_injections": excerpt_injections,
        "preinvocation_trigger_rate": round(recall_injections / max(1, human_turns), 4),
        "avg_recall_chars": round(recall_chars / max(1, recall_injections), 1) if recall_injections else 0.0,
        "avg_recall_kb": round((recall_chars / max(1, recall_injections)) / 1024.0, 3) if recall_injections else 0.0,
        "avg_recall_kb_per_turn": round((recall_chars / max(1, human_turns)) / 1024.0, 3) if human_turns else 0.0,
        "l3_hits": l3_hits,
        "l3_self_echo_hits": l3_self_echo_hits,
        "l3_self_echo_rate": round(l3_self_echo_hits / max(1, l3_hits), 4) if l3_hits else 0.0,
        "checkpoint_count": checkpoints,
        "checkpoint_recovered_count": checkpoints_recovered,
        "checkpoint_recovery_rate": round(checkpoints_recovered / max(1, checkpoints), 4) if checkpoints else 1.0,
        "browser_checkpoint_count": browser_checkpoints,
        "mcp_memory_calls": mcp_calls,
        "mcp_memory_errors": mcp_errors,
        "memory_read_calls": memory_read_calls,
        "direct_read_calls": direct_read_calls,
        "direct_read_ratio": direct_read_ratio,
    }


def _format_summary(metrics: Dict[str, Any]) -> str:
    browser_ckpts = metrics.get("browser_checkpoint_count", 0)
    ckpt_suffix = f" (browser_ckpts={browser_ckpts} isolated)" if browser_ckpts else ""
    lines = [
        "=== DreamWiki AGY Session Memory Telemetry Audit ===",
        f"Sessions          : {metrics['total_sessions']} total ({metrics['human_sessions']} human, {metrics['subagent_sessions']} subagent)",
        f"Human turns       : {metrics['human_turns']}",
        f"Recall injections : {metrics['recall_injections']} (trigger={metrics['preinvocation_trigger_rate']*100:.1f}%, pointer={metrics['pointer_injections']} [high={metrics.get('high_pointer_injections', 0)}, weak_only={metrics.get('weak_only_pointer_injections', 0)}], excerpt={metrics['excerpt_injections']})",
        f"Recall payload    : {metrics['avg_recall_kb']:.3f} KB/hit ({metrics['avg_recall_kb_per_turn']:.3f} KB/turn)",
        f"L3 self-echo      : {metrics['l3_self_echo_hits']}/{metrics['l3_hits']} ({metrics['l3_self_echo_rate']*100:.1f}%)",
        f"Subagent L0 waste : {metrics['subagent_l0_injections']} injections ({metrics['subagent_l0_kb']:.2f} KB)",
        f"CHECKPOINT recov. : {metrics['checkpoint_recovered_count']}/{metrics['checkpoint_count']} ({metrics['checkpoint_recovery_rate']*100:.1f}%){ckpt_suffix}",
        f"MCP memory_*      : {metrics['mcp_memory_calls']} calls, {metrics['mcp_memory_errors']} errors | direct_read={metrics.get('direct_read_calls', 0)}/{metrics.get('memory_read_calls', 0)} ({metrics.get('direct_read_ratio', 0.0)*100:.1f}%)",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit AGY transcript memory injection telemetry for DreamWiki Before/After comparisons."
    )
    parser.add_argument(
        "--brain-dir",
        type=Path,
        default=Path.home() / ".gemini" / "antigravity" / "brain",
        help="Path to AGY brain directory (default: ~/.gemini/antigravity/brain).",
    )
    parser.add_argument(
        "--since",
        default="",
        help="Include transcripts on or after ISO timestamp (e.g. 2026-12-12T22:00).",
    )
    parser.add_argument(
        "--until",
        default="",
        help="Include transcripts on or before ISO timestamp.",
    )
    parser.add_argument(
        "--window-mode",
        choices=["created", "mtime"],
        default="created",
        help="Timestamp used for --since/--until filtering: 'created' (first step created_at, fallback mtime) or 'mtime'.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write privacy-safe aggregate JSON baseline.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout summary when writing --out-json.")
    args = parser.parse_args(argv)

    since_dt = _parse_iso_dt(args.since) if args.since else None
    until_dt = _parse_iso_dt(args.until) if args.until else None
    sessions = scan_agy_sessions(args.brain_dir, since=since_dt, until=until_dt, window_mode=args.window_mode)
    metrics = compute_metrics(sessions)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.quiet:
        print(_format_summary(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
