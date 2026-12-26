"""Unit tests for client/mem_hook.py post-compaction L0 recovery and recall merging."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

HOOK_PATH = Path(__file__).resolve().parents[1] / "mem_hook.py"


def _load_mem_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location("mem_hook_under_test", HOOK_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "STATE_FILE", tmp_path / "memory-hub-hook-state.json")
    return mod


def _write_transcript(path: Path, entries: List[Dict[str, Any]]) -> str:
    lines = [json.dumps(item, ensure_ascii=False) for item in entries]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_preinvocation_zero_checkpoint_skips_l0_and_preserves_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 1: 0-checkpoint transcript makes 0 /l0-index calls and preserves normal /recall."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "transcript.jsonl",
        [
            {"type": "SYSTEM_MESSAGE", "step_index": 0, "content": "<personal_memory_l0_index>\nL0\n</personal_memory_l0_index>"},
            {"type": "USER_INPUT", "step_index": 1, "content": "Explain SDD"},
        ],
    )

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        if path == "/recall":
            return {"formatted_hint": "[Soft Hint] SDD card"}
        raise AssertionError(f"Unexpected HTTP call: {method} {path}")

    monkeypatch.setattr(mod, "_http_json", fake_http)

    out = mod._do_recall(
        "agy",
        "PreInvocation",
        {
            "conversationId": "conv-1",
            "lastUserInput": "Explain SDD",
            "transcriptPath": transcript,
        },
    )

    assert calls == [("POST", "/recall")]
    assert out == {"injectSteps": [{"systemMessage": {"systemMessage": "[Soft Hint] SDD card"}}]}


def test_mid_turn_compaction_injects_l0_once_and_dedupes_second_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 2: Mid-turn compaction (lastUserInput already recalled) injects L0 once; second call is a 0-HTTP no-op."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "transcript.jsonl",
        [
            {"type": "USER_INPUT", "step_index": 1, "content": "Refactor hook"},
            {"type": "CHECKPOINT", "step_index": 414, "summary": "compacted"},
            {"type": "PLANNER_RESPONSE", "step_index": 415, "content": "Continuing tool loop"},
        ],
    )

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        if path.startswith("/l0-index"):
            return {"content": "# L0 Map\n- [[local-memory-hub]]", "recent_pulse": "[Recent 72h Pulse]\n- pulse item"}
        if path == "/recall":
            return {"formatted_hint": "[MemPtr] [[sdd-methodology]] (0.81) -> memory_read('sdd-methodology')"}
        return None

    monkeypatch.setattr(mod, "_http_json", fake_http)

    # Pre-populate recall_bucket & seen_coords as if invocationNum=0 already recalled this user input
    digest = mod.hashlib.sha1(b"Refactor hook").hexdigest()[:16]
    mod._save_state(
        {
            "recall": {"agy:conv-2": digest},
            "ingest": {},
            "l0_ckpt": {},
            "l0_init": {"agy:conv-2": 1},
            "seen_coords": {"agy:conv-2": {"slugs": ["sdd-methodology"], "raw_refs": []}},
        }
    )

    payload = {
        "conversationId": "conv-2",
        "lastUserInput": "Refactor hook",
        "transcriptPath": transcript,
    }

    first = mod._do_recall("agy", "PreInvocation", payload)
    assert calls == [("GET", "/l0-index?include_recent=true"), ("POST", "/recall")]
    assert len(first["injectSteps"]) == 2
    injected = first["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "<personal_memory_l0_index>" in injected
    assert "<personal_memory_recent_pulse>" in injected
    assert "# L0 Map" in injected

    calls.clear()
    second = mod._do_recall("agy", "PreInvocation", payload)
    assert second == {}
    assert calls == []


def test_turn_start_compaction_with_new_user_input_merges_l0_and_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 3: Turn-start compaction + brand-new lastUserInput returns 2 injectSteps (L0 first, soft-hint second)."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "transcript.jsonl",
        [
            {"type": "SYSTEM_MESSAGE", "step_index": 413, "content": "prev hint"},
            {"type": "CHECKPOINT", "step_index": 414, "summary": "compacted"},
            {"type": "USER_INPUT", "step_index": 415, "content": "New turn question"},
        ],
    )

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        if path.startswith("/l0-index"):
            return {"content": "# L0 Index Body"}
        if path == "/recall":
            return {"formatted_hint": "[Personal Memory Recall · Soft Hints]\n- [[sdd-methodology]]"}
        return None

    monkeypatch.setattr(mod, "_http_json", fake_http)

    out = mod._do_recall(
        "agy",
        "PreInvocation",
        {
            "conversationId": "conv-3",
            "lastUserInput": "New turn question",
            "transcriptPath": transcript,
        },
    )

    assert calls == [("GET", "/l0-index?include_recent=true"), ("POST", "/recall")]
    steps = out["injectSteps"]
    assert len(steps) == 2
    assert "<personal_memory_l0_index>" in steps[0]["systemMessage"]["systemMessage"]
    assert "[Personal Memory Recall · Soft Hints]" in steps[1]["systemMessage"]["systemMessage"]


def test_prose_mention_in_user_input_after_checkpoint_does_not_suppress_l0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 4: Mentioning <personal_memory_l0_index> in USER_INPUT after CHECKPOINT must not suppress recovery."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "transcript.jsonl",
        [
            {"type": "CHECKPOINT", "step_index": 120, "summary": "compacted"},
            {
                "type": "USER_INPUT",
                "step_index": 121,
                "content": "Please restore <personal_memory_l0_index> after compaction",
            },
        ],
    )

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        if path.startswith("/l0-index"):
            return {"content": "# Restored L0"}
        if path == "/recall":
            return {}
        return None

    monkeypatch.setattr(mod, "_http_json", fake_http)

    out = mod._do_recall(
        "agy",
        "PreInvocation",
        {
            "conversationId": "conv-4",
            "lastUserInput": "",
            "transcriptPath": transcript,
        },
    )

    assert calls == [("GET", "/l0-index?include_recent=true")]
    assert len(out["injectSteps"]) == 1
    assert "<personal_memory_l0_index>" in out["injectSteps"][0]["systemMessage"]["systemMessage"]


def test_existing_system_message_l0_after_checkpoint_suppresses_even_with_empty_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 5: Existing SYSTEM_MESSAGE with L0 tag after CHECKPOINT suppresses recovery even with empty state."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "transcript.jsonl",
        [
            {"type": "CHECKPOINT", "step_index": 200, "summary": "compacted"},
            {
                "type": "SYSTEM_MESSAGE",
                "step_index": 201,
                "content": "<personal_memory_l0_index>\nAlready recovered\n</personal_memory_l0_index>",
            },
        ],
    )

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        return None

    monkeypatch.setattr(mod, "_http_json", fake_http)

    assert not mod.STATE_FILE.exists()
    out = mod._do_recall(
        "agy",
        "PreInvocation",
        {
            "conversationId": "conv-5",
            "lastUserInput": "",
            "transcriptPath": transcript,
        },
    )

    assert out == {}
    assert calls == []


def test_second_checkpoint_at_higher_step_triggers_l0_recovery_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 6: A second CHECKPOINT at a higher step_index triggers L0 recovery once again."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    t_path = tmp_path / "transcript.jsonl"
    _write_transcript(
        t_path,
        [
            {"type": "CHECKPOINT", "step_index": 100, "summary": "first compaction"},
            {"type": "PLANNER_RESPONSE", "step_index": 101, "content": "working"},
        ],
    )

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        if path.startswith("/l0-index"):
            return {"content": "# L0 Fresh"}
        return {}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    payload = {
        "conversationId": "conv-6",
        "lastUserInput": "",
        "transcriptPath": str(t_path),
    }

    first = mod._do_recall("agy", "PreInvocation", payload)
    assert len(first["injectSteps"]) == 1
    assert calls == [("GET", "/l0-index?include_recent=true")]

    # Simulate L0 injection recorded after first checkpoint, followed by a second compaction
    _write_transcript(
        t_path,
        [
            {"type": "CHECKPOINT", "step_index": 100, "summary": "first compaction"},
            {
                "type": "SYSTEM_MESSAGE",
                "step_index": 102,
                "content": "<personal_memory_l0_index>\n# L0 Fresh\n</personal_memory_l0_index>",
            },
            {"type": "CHECKPOINT", "step_index": 520, "summary": "second compaction"},
            {"type": "PLANNER_RESPONSE", "step_index": 521, "content": "still working"},
        ],
    )

    calls.clear()
    second = mod._do_recall("agy", "PreInvocation", payload)
    assert calls == [("GET", "/l0-index?include_recent=true")]
    assert len(second["injectSteps"]) == 1
    assert "# L0 Fresh" in second["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Immediate repeat at step 520 is suppressed by state
    calls.clear()
    third = mod._do_recall("agy", "PreInvocation", payload)
    assert third == {}
    assert calls == []


def test_transient_l0_failure_does_not_advance_state_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 7: Transient /l0-index failure (None / empty) does not advance l0_ckpt and retries next invocation."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "transcript.jsonl",
        [
            {"type": "CHECKPOINT", "step_index": 305, "summary": "compacted"},
        ],
    )

    responses: List[Optional[Dict[str, Any]]] = [None, {"content": "   "}, {"content": "# Recovered L0"}]
    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        if path.startswith("/l0-index"):
            return responses.pop(0)
        return {}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    payload = {
        "conversationId": "conv-7",
        "lastUserInput": "",
        "transcriptPath": transcript,
    }

    # Attempt 1: network timeout -> None
    assert mod._do_recall("agy", "PreInvocation", payload) == {}
    assert mod._load_state().get("l0_ckpt", {}).get("agy:conv-7") is None

    # Attempt 2: empty content -> still does not advance state
    assert mod._do_recall("agy", "PreInvocation", payload) == {}
    assert mod._load_state().get("l0_ckpt", {}).get("agy:conv-7") is None

    # Attempt 3: server healthy -> injects L0 and persists step 305
    third = mod._do_recall("agy", "PreInvocation", payload)
    assert len(third["injectSteps"]) == 1
    assert "# Recovered L0" in third["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert mod._load_state()["l0_ckpt"]["agy:conv-7"] == 305
    assert calls == [
        ("GET", "/l0-index?include_recent=true"),
        ("GET", "/l0-index?include_recent=true"),
        ("GET", "/l0-index?include_recent=true"),
    ]


def test_codex_user_prompt_submit_unchanged_and_skips_l0_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex UserPromptSubmit never triggers AGY CHECKPOINT L0 recovery and keeps hookSpecificOutput."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "transcript.jsonl",
        [{"type": "CHECKPOINT", "step_index": 99}],
    )

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        if path == "/recall":
            return {"formatted_hint": "[Soft Hint] codex hint"}
        raise AssertionError(f"Unexpected call for codex: {method} {path}")

    monkeypatch.setattr(mod, "_http_json", fake_http)

    out = mod._do_recall(
        "codex",
        "UserPromptSubmit",
        {
            "session_id": "codex-1",
            "prompt": "Check deploy pipeline",
            "transcript_path": transcript,
        },
    )

    assert calls == [("POST", "/recall")]
    assert out == {
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": "[Soft Hint] codex hint",
        }
    }


def test_l0_ckpt_state_bucket_pruned_to_80_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """l0_ckpt state bucket is bounded to the most recent 80 keys alongside recall and ingest."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    state = {
        "recall": {f"r-{i}": f"h-{i}" for i in range(95)},
        "ingest": {f"i-{i}": {"hash": f"h-{i}", "ts": i} for i in range(95)},
        "l0_ckpt": {f"agy:c-{i}": i for i in range(95)},
    }
    mod._save_state(state)
    loaded = mod._load_state()
    assert len(loaded["recall"]) == 80
    assert len(loaded["ingest"]) == 80
    assert len(loaded["l0_ckpt"]) == 80
    assert "agy:c-0" not in loaded["l0_ckpt"]
    assert loaded["l0_ckpt"]["agy:c-94"] == 94


def test_browser_session_checkpoint_ignored_with_zero_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1: Browser subagent CHECKPOINT (# Browser Session Checkpoint) makes 0 HTTP calls and never injects L0."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "browser_subagent.jsonl",
        [
            {
                "type": "CHECKPOINT",
                "step_index": 12,
                "content": "# Browser Session Checkpoint\nCurrent URL: https://example.com\nAction log...",
            },
            {"type": "PLANNER_RESPONSE", "step_index": 13, "content": "Clicking login button"},
        ],
    )

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        return {"content": "# Should not be fetched"}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    assert mod._find_unrecovered_checkpoint(transcript) is None
    out = mod._do_recall(
        "agy",
        "PreInvocation",
        {
            "conversationId": "browser-sub-1",
            "lastUserInput": "",
            "transcriptPath": transcript,
        },
    )
    assert out == {}
    assert calls == []


def test_agy_stop_blocks_subagent_empty_user_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2: AGY Stop with empty user_input (subagent/Swarm worker) makes 0 /ingest HTTP calls."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    transcript = _write_transcript(
        tmp_path / "subagent.jsonl",
        [
            {"type": "SYSTEM_MESSAGE", "step_index": 0, "content": "Subagent system prompt"},
            {"type": "PLANNER_RESPONSE", "step_index": 1, "content": "Subagent completed detailed research report with many tokens."},
        ],
    )

    calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path, payload))
        return {"status": "accepted"}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    out = mod._do_stop(
        "agy",
        {
            "conversationId": "sub-stop-1",
            "terminationReason": "NO_TOOL_CALL",
            "transcriptPath": transcript,
            "lastUserInput": "",
        },
    )
    assert out == {}
    assert calls == []


def test_agy_stop_human_sends_stable_turn_key_across_async_wakeups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2: Human AGY Stop emits identical turn_key across async subagent wakeups in the same turn, and a new turn_key on the next turn."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    t_path = tmp_path / "human_async.jsonl"

    calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path, payload))
        return {"status": "accepted"}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    # Stop #1: Parent launches async subagent and stops to wait
    _write_transcript(
        t_path,
        [
            {"type": "USER_INPUT", "step_index": 10, "content": "Analyze both pipelines in parallel"},
            {"type": "PLANNER_RESPONSE", "step_index": 11, "content": "Launched two research subagents; waiting for results."},
        ],
    )
    mod._do_stop(
        "agy",
        {
            "conversationId": "human-async-1",
            "terminationReason": "NO_TOOL_CALL",
            "transcriptPath": str(t_path),
            "lastUserInput": "Analyze both pipelines in parallel",
        },
    )

    # Stop #2: Subagent finishes and parent wakes up in the same user turn with final synthesis
    _write_transcript(
        t_path,
        [
            {"type": "USER_INPUT", "step_index": 10, "content": "Analyze both pipelines in parallel"},
            {"type": "PLANNER_RESPONSE", "step_index": 11, "content": "Launched two research subagents; waiting for results."},
            {"type": "PLANNER_RESPONSE", "step_index": 15, "content": "Final synthesis: both pipelines converged cleanly."},
        ],
    )
    mod._do_stop(
        "agy",
        {
            "conversationId": "human-async-1",
            "terminationReason": "NO_TOOL_CALL",
            "transcriptPath": str(t_path),
            "lastUserInput": "Analyze both pipelines in parallel",
        },
    )

    # Stop #3: Next human turn (even with identical text) has a higher step_index -> distinct turn_key
    _write_transcript(
        t_path,
        [
            {"type": "USER_INPUT", "step_index": 10, "content": "Analyze both pipelines in parallel"},
            {"type": "PLANNER_RESPONSE", "step_index": 15, "content": "Final synthesis: both pipelines converged cleanly."},
            {"type": "USER_INPUT", "step_index": 20, "content": "Analyze both pipelines in parallel"},
            {"type": "PLANNER_RESPONSE", "step_index": 21, "content": "Second run complete."},
        ],
    )
    mod._do_stop(
        "agy",
        {
            "conversationId": "human-async-1",
            "terminationReason": "NO_TOOL_CALL",
            "transcriptPath": str(t_path),
            "lastUserInput": "Analyze both pipelines in parallel",
        },
    )

    assert len(calls) == 3
    tk1 = calls[0][2]["turn_key"]
    tk2 = calls[1][2]["turn_key"]
    tk3 = calls[2][2]["turn_key"]
    assert tk1.startswith("turn-")
    assert tk1 == tk2
    assert tk3 != tk1
    assert "Final synthesis" in calls[1][2]["assistant_output"]



def test_long_session_pulse_delta_respects_cooldown_and_advances_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8 (v4.3): Long session skips pulse_since within cooldown, piggybacks 1-line [Pulse Delta] after cooldown without re-sending L0, and advances cursor."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, "PULSE_DELTA_ENABLED", True)
    monkeypatch.setattr(mod, "PULSE_DELTA_COOLDOWN_SEC", 900)
    transcript = _write_transcript(
        tmp_path / "long_sess.jsonl",
        [{"type": "USER_INPUT", "step_index": 1, "content": "First turn"}],
    )

    now_box = [1_700_000_000]
    monkeypatch.setattr(mod.time, "time", lambda: now_box[0])

    recall_payloads: List[Dict[str, Any]] = []
    l0_calls = 0

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        nonlocal l0_calls
        if path.startswith("/l0-index"):
            l0_calls += 1
            return {
                "content": "# L0 Map",
                "recent_pulse": "[Recent 72h Pulse]\n- [2026-12-20 digest agy/DreamWiki #aaaa1111 2t] Initial",
                "recent_pulse_cursor": "2026-12-20T10:00:00+00:00",
            }
        if path == "/recall":
            recall_payloads.append(dict(payload or {}))
            if (payload or {}).get("pulse_since") == "2026-12-20T10:00:00+00:00":
                return {
                    "formatted_hint": "[MemPtr] [[local-memory-hub]] (0.81) -> memory_read('local-memory-hub')",
                    "pulse_delta": "[Pulse Delta] [2026-12-20 StoryWeave #bbbb2222] StoryWeave V3 拍板 Route C",
                    "pulse_cursor": "2026-12-20T10:20:00+00:00",
                }
            return {"formatted_hint": ""}
        return {}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    # Turn 1: injects L0 + stores initial pulse_cursor; does NOT send pulse_since on the same turn
    out1 = mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "long-1", "lastUserInput": "Turn one query", "transcriptPath": transcript},
    )
    assert l0_calls == 1
    assert len(out1["injectSteps"]) == 1  # only L0
    assert "pulse_since" not in recall_payloads[0]
    st1 = mod._load_state()
    assert st1["pulse_cursor"]["agy:long-1"]["cursor"] == "2026-12-20T10:00:00+00:00"

    # Turn 2 (+5 min < 15 min cooldown): no pulse_since, no L0 re-send
    now_box[0] += 300
    mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "long-1", "lastUserInput": "Turn two query", "transcriptPath": transcript},
    )
    assert l0_calls == 1
    assert "pulse_since" not in recall_payloads[1]

    # Turn 3 (+16 min >= 15 min cooldown): piggybacks pulse_since on /recall, injects 1-line [Pulse Delta], advances cursor, zero L0 re-send
    now_box[0] += 700
    out3 = mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "long-1", "lastUserInput": "Turn three query", "transcriptPath": transcript},
    )
    assert l0_calls == 1
    assert recall_payloads[2].get("pulse_since") == "2026-12-20T10:00:00+00:00"
    assert len(out3["injectSteps"]) == 1
    msg3 = out3["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[MemPtr] [[local-memory-hub]]" in msg3
    assert "[Pulse Delta] [2026-12-20 StoryWeave #bbbb2222]" in msg3
    assert "<personal_memory_l0_index>" not in msg3
    st3 = mod._load_state()
    assert st3["pulse_cursor"]["agy:long-1"]["cursor"] == "2026-12-20T10:20:00+00:00"


def test_checkpoint_resets_pulse_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8 (v4.3): Post-CHECKPOINT compaction recovery refreshes pulse_cursor to the newly fetched L0 cursor."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    t_path = tmp_path / "ckpt_pulse.jsonl"
    _write_transcript(
        t_path,
        [
            {"type": "USER_INPUT", "step_index": 1, "content": "Before compaction"},
            {"type": "CHECKPOINT", "step_index": 250, "summary": "compacted"},
            {"type": "PLANNER_RESPONSE", "step_index": 251, "content": "Resuming"},
        ],
    )

    mod._save_state(
        {
            "recall": {},
            "ingest": {},
            "l0_ckpt": {},
            "l0_init": {"agy:ckpt-1": 100},
            "seen_coords": {"agy:ckpt-1": {"slugs": ["old-card"], "raw_refs": []}},
            "pulse_cursor": {
                "agy:ckpt-1": {"cursor": "2026-12-19T08:00:00+00:00", "last_check_ts": 100}
            },
        }
    )

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        if path.startswith("/l0-index"):
            return {
                "content": "# Fresh L0",
                "recent_pulse": "[Recent 72h Pulse]\n- fresh item",
                "recent_pulse_cursor": "2026-12-20T14:30:00+00:00",
            }
        return {"formatted_hint": ""}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    out = mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "ckpt-1", "lastUserInput": "", "transcriptPath": str(t_path)},
    )
    assert len(out["injectSteps"]) == 1
    assert "<personal_memory_l0_index>" in out["injectSteps"][0]["systemMessage"]["systemMessage"]
    st = mod._load_state()
    assert st["pulse_cursor"]["agy:ckpt-1"]["cursor"] == "2026-12-20T14:30:00+00:00"
    assert "agy:ckpt-1" not in st["seen_coords"]


def test_client_version_drift_notice_and_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 (008): Server client_version > local CLIENT_VERSION injects 1-line upgrade hint via /l0-index (0 extra RTT) and throttles 24h."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, "CLIENT_VERSION", "4.2.0")
    monkeypatch.setattr(mod, "BASE_URLS", ["http://127.0.0.1:8788"])

    now_box = [1_700_000_000]
    monkeypatch.setattr(mod.time, "time", lambda: now_box[0])

    http_calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        http_calls.append((method, path))
        if path.startswith("/l0-index"):
            return {
                "content": "# L0 Map",
                "recent_pulse": "[Recent 72h Pulse]\n- item",
                "recent_pulse_cursor": "2026-12-23T00:00:00+00:00",
                "client_version": "4.3.0",
            }
        if path == "/recall":
            return {"formatted_hint": ""}
        return {}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    t1 = _write_transcript(
        tmp_path / "drift_1.jsonl",
        [{"type": "USER_INPUT", "step_index": 1, "content": "Hello"}],
    )

    # First session: injects L0 + 1-line drift upgrade notice with zero extra HTTP requests
    out1 = mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "drift-c1", "lastUserInput": "Hello", "transcriptPath": t1},
    )
    assert http_calls == [("GET", "/l0-index?include_recent=true"), ("POST", "/recall")]
    msg1 = out1["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[DreamWiki Client Update]" in msg1
    assert "4.2.0" in msg1 and "4.3.0" in msg1
    assert "http://127.0.0.1:8788/client/mem_hook.py" in msg1

    # Second session 2 hours later (< 24h cooldown): L0 injected, drift notice suppressed
    now_box[0] += 7200
    t2 = _write_transcript(
        tmp_path / "drift_2.jsonl",
        [{"type": "USER_INPUT", "step_index": 1, "content": "Second session"}],
    )
    out2 = mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "drift-c2", "lastUserInput": "Second session", "transcriptPath": t2},
    )
    msg2 = out2["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "<personal_memory_l0_index>" in msg2
    assert "[DreamWiki Client Update]" not in msg2

    # Third session > 24 hours later: drift notice fires again
    now_box[0] += 86400
    t3 = _write_transcript(
        tmp_path / "drift_3.jsonl",
        [{"type": "USER_INPUT", "step_index": 1, "content": "Next day"}],
    )
    out3 = mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "drift-c3", "lastUserInput": "Next day", "transcriptPath": t3},
    )
    msg3 = out3["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[DreamWiki Client Update]" in msg3

    # When client matches server version, no notice is ever emitted
    monkeypatch.setattr(mod, "CLIENT_VERSION", "4.3.0")
    now_box[0] += 90000
    out4 = mod._do_session_start("codex")
    assert "[DreamWiki Client Update]" not in out4["hookSpecificOutput"]["additionalContext"]


def test_claude_code_lifecycle_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R10 (008 P03): Claude Code SessionStart, UserPromptSubmit, and nested-JSONL Stop hooks work end-to-end."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path, payload))
        if path.startswith("/l0-index"):
            return {
                "content": "# Claude L0 Map",
                "recent_pulse": "[Recent 72h Pulse]\n- recent item",
                "recent_pulse_cursor": "2026-12-23T01:00:00+00:00",
                "client_version": mod.CLIENT_VERSION,
            }
        if path == "/recall":
            return {
                "formatted_hint": "[MemPtr] [[project-helix]] (0.85) -> memory_read('project-helix')",
                "items": [{"slug": "project-helix"}],
                "raw_items": [],
            }
        if path == "/ingest":
            return {"status": "accepted"}
        return {}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    # 1. SessionStart injects L0 + initializes pulse_cursor
    ss = mod._do_session_start("claude", {"hook_event_name": "SessionStart", "session_id": "claude-sess-1"})
    assert ss["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert "<personal_memory_l0_index>" in ss["hookSpecificOutput"]["additionalContext"]
    st = mod._load_state()
    assert st["pulse_cursor"]["claude:claude-sess-1"]["cursor"] == "2026-12-23T01:00:00+00:00"

    # 2. UserPromptSubmit recalls with harness="claude" and returns hookSpecificOutput
    rec = mod._do_recall(
        "claude",
        "UserPromptSubmit",
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "claude-sess-1",
            "prompt": "What port does Project Helix use?",
            "cwd": "/tmp/ws-claude",
        },
    )
    assert rec["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "project-helix" in rec["hookSpecificOutput"]["additionalContext"]
    recall_payload = [c[2] for c in calls if c[1] == "/recall"][0]
    assert recall_payload["harness"] == "claude"
    assert recall_payload["exclude_session_id"] == "claude-sess-1"

    # 3. Stop extracts real human prompt and assistant text from Claude Code's nested JSONL transcript (ignoring tool_use/tool_result)
    claude_transcript = _write_transcript(
        tmp_path / "claude_transcript.jsonl",
        [
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "Project Helix binds internal sync to port 9483."}],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu_1", "name": "memory_write", "input": {}}],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "saved ok"}],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Saved Project Helix port 9483 into DreamWiki memory."}],
                },
            },
        ],
    )
    out_stop = mod._do_stop(
        "claude",
        {
            "hook_event_name": "Stop",
            "session_id": "claude-sess-1",
            "transcript_path": claude_transcript,
            "cwd": "/tmp/ws-claude",
            "stop_hook_active": False,
        },
    )
    assert out_stop == {}
    ingest_payload = [c[2] for c in calls if c[1] == "/ingest"][0]
    assert ingest_payload["harness"] == "claude"
    assert "9483" in ingest_payload["user_input"]
    assert "tool_result" not in ingest_payload["user_input"]
    assert "Saved Project Helix port 9483" in ingest_payload["assistant_output"]


def test_read_timeout_does_not_replay_to_backup_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 (v4.4): POST /recall read timeout after TCP connect MUST NOT replay to backup URL; connect failure still fails over."""
    import http.server
    import threading
    import time as _time

    mod = _load_mem_hook(tmp_path, monkeypatch)
    hit_counts = {"slow": 0, "backup": 0}

    class SlowHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            hit_counts["slow"] += 1
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            _time.sleep(0.45)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"formatted_hint": "late"}')
            except OSError:
                pass

        def log_message(self, format, *args):
            pass

    class FastBackupHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            hit_counts["backup"] += 1
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"formatted_hint": "from-backup"}')

        def log_message(self, format, *args):
            pass

    slow_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    backup_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FastBackupHandler)
    t1 = threading.Thread(target=slow_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=backup_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()

    try:
        slow_url = f"http://127.0.0.1:{slow_srv.server_address[1]}"
        backup_url = f"http://127.0.0.1:{backup_srv.server_address[1]}"
        monkeypatch.setattr(mod, "BASE_URLS", [slow_url, backup_url])

        # 1. Slow server accepts TCP connect, then exceeds read timeout -> MUST NOT replay POST /recall to backup
        res = mod._http_json("POST", "/recall", payload={"query": "hello"}, timeout=0.15)
        assert res is None
        assert hit_counts["slow"] == 1
        assert hit_counts["backup"] == 0

        # 2. Unreachable primary port (connect refused) -> MUST fail over to backup URL
        dead_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FastBackupHandler)
        dead_port = dead_srv.server_address[1]
        dead_srv.server_close()
        monkeypatch.setattr(mod, "BASE_URLS", [f"http://127.0.0.1:{dead_port}", backup_url])
        res2 = mod._http_json("POST", "/recall", payload={"query": "hello"}, timeout=0.5)
        assert res2 == {"formatted_hint": "from-backup"}
        assert hit_counts["backup"] == 1
    finally:
        slow_srv.shutdown()
        backup_srv.shutdown()
        slow_srv.server_close()
        backup_srv.server_close()


def test_workspace_opt_out_and_silent_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2/R3 (v4.4): disabled_workspaces, .dreamwiki-ignore, and DREAMWIKI_HOOK_SILENT=1 make 0 HTTP calls; default clean-room recall omits pulse_since and sets include_raw=never."""
    mod = _load_mem_hook(tmp_path, monkeypatch)
    assert mod.CLIENT_VERSION == "4.4.0"
    assert mod.PULSE_DELTA_ENABLED is False
    assert mod.POINTER_INCLUDE_RAW == "never"

    calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path, payload))
        if path.startswith("/l0-index"):
            return {"content": "# L0", "recent_pulse_cursor": "2026-12-26T00:00:00+00:00"}
        return {"formatted_hint": ""}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    # 1. disabled_workspaces suppresses SessionStart, PreInvocation, Stop
    monkeypatch.setattr(mod, "DISABLED_WORKSPACES", ["SecretSandbox"])
    assert mod._do_session_start("codex", {"cwd": r"d:\projects\SecretSandbox"}) == {}
    assert mod._do_recall("agy", "PreInvocation", {"conversationId": "c1", "lastUserInput": "hello", "workspacePaths": [r"d:\projects\SecretSandbox"]}) == {}
    assert mod._do_stop("agy", {"conversationId": "c1", "lastUserInput": "hello", "lastAssistantMessage": "world" * 10, "workspacePaths": [r"d:\projects\SecretSandbox"]}) == {}
    assert calls == []

    # 2. .dreamwiki-ignore marker file suppresses all hooks
    monkeypatch.setattr(mod, "DISABLED_WORKSPACES", [])
    ignored_dir = tmp_path / "ignored_repo"
    ignored_dir.mkdir()
    (ignored_dir / ".dreamwiki-ignore").write_text("", encoding="utf-8")
    assert mod._do_recall("agy", "PreInvocation", {"conversationId": "c2", "lastUserInput": "hello", "cwd": str(ignored_dir)}) == {}
    assert calls == []

    # 3. DREAMWIKI_HOOK_SILENT=1 suppresses all hooks globally
    monkeypatch.setenv("DREAMWIKI_HOOK_SILENT", "1")
    normal_dir = tmp_path / "normal_repo"
    normal_dir.mkdir()
    assert mod._do_recall("agy", "PreInvocation", {"conversationId": "c3", "lastUserInput": "hello", "cwd": str(normal_dir)}) == {}
    assert calls == []
    monkeypatch.delenv("DREAMWIKI_HOOK_SILENT", raising=False)

    # 4. Normal workspace sends include_raw="never" and omits pulse_since by default
    mod._do_recall("agy", "PreInvocation", {"conversationId": "c4", "lastUserInput": "Cleanroom query", "cwd": str(normal_dir)})
    recall_calls = [c for c in calls if c[1] == "/recall"]
    assert len(recall_calls) == 1
    assert recall_calls[0][2]["include_raw"] == "never"
    assert "pulse_since" not in recall_calls[0][2]


def test_audit_counts_weak_only_and_direct_read(tmp_path: Path) -> None:
    """R5 (v4.4): audit_session_recall counts [MemPtr?] weak-only injections and autonomous direct_read_ratio."""
    audit_path = Path(__file__).resolve().parents[1] / "audit_session_recall.py"
    spec = importlib.util.spec_from_file_location("audit_session_recall_under_test", audit_path)
    assert spec is not None and spec.loader is not None
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    t_path = tmp_path / "sess_v44.jsonl"
    _write_transcript(
        t_path,
        [
            {"type": "USER_INPUT", "step_index": 0, "content": "Check VoicePilot and StoryWeave"},
            {
                "type": "SYSTEM_MESSAGE",
                "step_index": 1,
                "content": "[MemPtr?] [[voice-pilot]] VoicePilot (0.59 weak) -> memory_read('voice-pilot')",
            },
            {
                "type": "SYSTEM_MESSAGE",
                "step_index": 2,
                "content": "[MemPtr] [[storyweave]] StoryWeave (0.78) -> memory_read('storyweave')",
            },
            {
                "type": "PLANNER_RESPONSE",
                "step_index": 3,
                "tool_calls": [
                    {
                        "name": "call_mcp_tool",
                        "args": {
                            "ServerName": "memory-hub",
                            "ToolName": "memory_read",
                            "Arguments": {"slug": "storyweave"},
                        },
                    },
                    {
                        "name": "call_mcp_tool",
                        "args": {
                            "ServerName": "memory-hub",
                            "ToolName": "memory_read",
                            "Arguments": {"slug": "homelab-infra"},
                        },
                    },
                ],
            },
        ],
    )
    sessions = audit.scan_agy_sessions(tmp_path)
    metrics = audit.compute_metrics(sessions)
    assert metrics["pointer_injections"] == 2
    assert metrics["high_pointer_injections"] == 1
    assert metrics["weak_pointer_injections"] == 1
    assert metrics["weak_only_pointer_injections"] == 1
    assert metrics["memory_read_calls"] == 2
    assert metrics["direct_read_calls"] == 1
    assert metrics["direct_read_ratio"] == 0.5



