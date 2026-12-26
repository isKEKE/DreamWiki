"""Offline regression suite for DreamWiki v4.1.0 (Iteration 004 Wave 1: P01 + P02).

Covers:
- P01 (Server): L3 exclude_session_id zero self-echo in /recall while preserving same-session
  detail recovery in explicit memory_search_raw / /raw/search; Windows drive workspace label
  normalization; pointer sparse format (<=2 lines, <=320 chars, compact JIT hints) & session
  dedup (exclude_slugs / exclude_raw_refs) + excerpt backward compatibility; deterministic 72h
  recent pulse on GET /l0-index?include_recent=true; MCP memory_read target/slug alias;
  Dream Worker JSON repair + 1-time corrective retry, poison batch quarantine, and backlog
  scheduler round expansion.
- P02 (Client & Docs): AGY SessionStart `{}` blocking 100% of subagent L0 leakage; lazy first-turn
  L0 + 72h pulse + pointer recall + session dedup; CHECKPOINT compaction-epoch atomic recovery
  with dedup & turn recall_bucket reset (including invocationNum > 0) and idempotency; Stop hook
  unbounded reverse scan on 180-step turns with mid-turn CHECKPOINT; Pi memory-hub.ts contract;
  audit_session_recall.py synthetic telemetry accuracy and privacy safety.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = Path(__file__).resolve().parents[1]
CLIENT_DIR = REPO_ROOT / "client"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from dream_worker import _extract_json_obj, _repair_json_text  # noqa: E402
from embeddings import EmbeddingProvider  # noqa: E402
from indexer import _normalize_workspace_label, chunk_raw_turn  # noqa: E402


class DeterministicTokenProvider(EmbeddingProvider):
    """Offline deterministic embedding provider for v4.1 tests."""

    provider_kind = "deterministic_v41"

    def __init__(self, model_name: str = "Qwen3-Embedding-0.6B-Q8_0", dim: int = 32) -> None:
        super().__init__(model_name=model_name)
        self.dim = dim
        self.embed_status = "ready"
        self.embed_error = ""

    def is_ready(self) -> bool:
        return True

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in (text or "").lower().split():
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:2], "little") % self.dim
            sign = 1.0 if (h[2] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            vec[0] = 1.0
            norm = 1.0
        return vec / norm

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        return [self._vec(t) for t in texts]


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("wiki/profile", "wiki/ideas", "wiki/concepts", "wiki/projects", "wiki/decisions", "episodes", "raw"):
        (repo_dir / sub).mkdir(parents=True, exist_ok=True)
    (repo_dir / "index.md").write_text(
        "# Memory Index\n\n- [[alpha-architecture]] — Alpha Architecture\n- [[beta-ops]] — Beta Ops\n",
        encoding="utf-8",
    )
    (repo_dir / "log.md").write_text("# Memory Log\n", encoding="utf-8")
    (repo_dir / "SCHEMA.md").write_text("# Schema\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.local"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)


@pytest.fixture()
def v41_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo_dir = tmp_path / "repo"
    index_dir = tmp_path / "index"
    inbox_dir = tmp_path / "inbox"
    models_dir = tmp_path / "models"
    _init_temp_git_repo(repo_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    (inbox_dir / "pending").mkdir(parents=True, exist_ok=True)
    (inbox_dir / "archive").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("MEMORY_REPO_DIR", str(repo_dir))
    monkeypatch.setenv("MEMORY_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("MEMORY_INBOX_DIR", str(inbox_dir))
    monkeypatch.setenv("MEMORY_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MEMORY_API_TOKEN", "")
    monkeypatch.setenv("GIT_REMOTE_URL", "")
    monkeypatch.setenv("DREAM_ENABLED", "false")
    monkeypatch.setenv("L3_RAW_ENABLED", "true")
    monkeypatch.setenv("RECALL_POINTER_INCLUDE_RAW", "auto")
    monkeypatch.setenv("RECALL_L1_MIN_CAL_VEC", "0.0")
    monkeypatch.delenv("MEMORY_RECALL_FORMAT", raising=False)
    monkeypatch.delenv("RECENT_PULSE_HOURS", raising=False)
    monkeypatch.delenv("EMBED_ENDPOINTS", raising=False)

    import dream_worker
    import indexer
    import server

    importlib.reload(indexer)
    importlib.reload(dream_worker)
    importlib.reload(server)

    provider = DeterministicTokenProvider()
    server.index.embedder = provider
    server.index.embed_status = "ready"
    server.index.rebuild(with_embeddings=True)

    client = TestClient(server.app)
    return {
        "client": client,
        "server": server,
        "indexer": indexer,
        "dream_worker": dream_worker,
        "repo_dir": repo_dir,
        "inbox_dir": inbox_dir,
        "index_dir": index_dir,
    }


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v41_l3_exclude_session_and_workspace_norm(v41_env) -> None:
    """V1/V2 (R1, R5): /recall exclude_session_id eliminates L3 self-echo while memory_search_raw keeps current session searchable; bare Windows drives normalize to global."""
    # 1. Windows bare drive / URI normalization
    assert _normalize_workspace_label("") == "global"
    assert _normalize_workspace_label("n:") == "global"
    assert _normalize_workspace_label("n:\\") == "global"
    assert _normalize_workspace_label("N:/") == "global"
    assert _normalize_workspace_label("C:\\") == "global"
    assert _normalize_workspace_label("file:///c%3A/") == "global"
    assert _normalize_workspace_label(r"d:\projects\DreamWiki") == "DreamWiki"
    assert _normalize_workspace_label("/srv/work/AgentLab/") == "AgentLab"

    chunks_dirty = chunk_raw_turn(
        {
            "harness": "antigravity",
            "session_id": "sess-norm",
            "workspace": "n:",
            "user_input": "Check Windows drive normalization handling",
            "assistant_output": "Normalized workspace label should never leak bare n: tags.",
        },
        source_tier="raw_pending",
    )
    assert chunks_dirty
    assert "| global]" in chunks_dirty[0]["content"]
    assert "| n:]" not in chunks_dirty[0]["content"]

    client = v41_env["client"]
    # 2. Ingest two pending turns with distinct session_ids on a unique token absent from L1
    r1 = client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-current",
            "workspace": "n:",
            "user_input": "Configure QUANTUM_RELAY_PORT_9142 for current active task",
            "assistant_output": "QUANTUM_RELAY_PORT_9142 is bound to localhost relay in sess-current.",
        },
    )
    assert r1.status_code == 202

    r2 = client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-other",
            "workspace": r"d:\projects\RelayLab",
            "user_input": "Earlier benchmark of QUANTUM_RELAY_PORT_9142 throughput",
            "assistant_output": "QUANTUM_RELAY_PORT_9142 reached 14k req/s in sess-other.",
        },
    )
    assert r2.status_code == 202

    # 3. Automatic /recall with exclude_session_id="sess-current" must exclude sess-current 100%
    rec = client.post(
        "/recall",
        json={
            "query": "QUANTUM_RELAY_PORT_9142 relay",
            "top_k": 5,
            "min_score": 0.35,
            "force": True,
            "include_raw": "auto",
            "exclude_session_id": "sess-current",
        },
    ).json()
    assert rec["raw_items"]
    assert all(rit["session_id"] != "sess-current" for rit in rec["raw_items"])
    assert any(rit["session_id"] == "sess-other" for rit in rec["raw_items"])

    # 4. Explicit MCP memory_search_raw and POST /raw/search keep current session searchable (CD-04)
    raw_http = client.post(
        "/raw/search",
        json={"query": "QUANTUM_RELAY_PORT_9142 sess-current", "top_k": 5, "min_score": 0.1},
    ).json()
    assert any(it["session_id"] == "sess-current" for it in raw_http["items"])

    mcp_raw = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "memory_search_raw", "arguments": {"query": "QUANTUM_RELAY_PORT_9142"}},
        },
    ).json()
    raw_payload = json.loads(mcp_raw["result"]["content"][0]["text"])
    assert any(it["session_id"] == "sess-current" for it in raw_payload["items"])


def test_v41_pointer_format_and_session_dedup(v41_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """V1 (R1, R2): pointer format caps <=2 lines & <=320 chars with compact JIT flags, respects min_score, dedupes exclude_slugs/raw_refs, and preserves excerpt default."""
    client = v41_env["client"]
    old_date = (datetime.date.today() - datetime.timedelta(days=120)).isoformat()

    # Create 3 cards: one stale volatile, one external untrusted, one normal active
    cards = [
        {
            "category": "decisions",
            "slug": "nebula-cache-tuning",
            "title": "Nebula Cache Tuning Decision",
            "content": "## Strategy\nNebula cache tuning pipeline uses lock-free ring buffers and adaptive eviction.",
            "status": "validated",
            "trust": "user_verified",
            "volatility": "volatile",
            "verified_at": old_date,
            "push": False,
        },
        {
            "category": "concepts",
            "slug": "nebula-cache-notes",
            "title": "Nebula Cache External Benchmark Notes",
            "content": "## External\nNebula cache tuning benchmark clip from blog post with long prose explanation " + ("details " * 40),
            "status": "exploring",
            "trust": "external_untrusted",
            "volatility": "evolving",
            "push": False,
        },
        {
            "category": "projects",
            "slug": "nebula-cache-runtime",
            "title": "Nebula Cache Runtime Service",
            "content": "## Runtime\nNebula cache tuning service runs on edge nodes with zero-copy serialization.",
            "status": "active",
            "trust": "user_verified",
            "volatility": "evolving",
            "push": False,
        },
    ]
    for c in cards:
        assert client.post("/cards", json=c).status_code == 200

    # 1. Default server /recall stays backward-compatible `excerpt`
    ex_res = client.post(
        "/recall",
        json={"query": "Nebula cache tuning strategy benchmark runtime", "top_k": 5, "min_score": 0.25, "force": True},
    ).json()
    assert ex_res["diagnostics"]["recall_format"] == "excerpt"
    assert "[Personal Memory Recall" in ex_res["formatted_hint"]
    assert len(ex_res["items"]) == 3

    # 2. Requesting recall_format="pointer" emits <= 2 lines, <= 320 chars, compact JIT flags, no 700-char prose
    ptr_res = client.post(
        "/recall",
        json={
            "query": "Nebula cache tuning strategy benchmark runtime",
            "top_k": 5,
            "min_score": 0.25,
            "force": True,
            "recall_format": "pointer",
        },
    ).json()
    hint = ptr_res["formatted_hint"]
    lines = [ln for ln in hint.splitlines() if ln.strip()]
    assert 1 <= len(lines) <= 2
    assert len(hint) <= 320
    assert all(ln.startswith("[MemPtr]") for ln in lines)
    assert len(ptr_res["items"]) + len(ptr_res["raw_items"]) <= 2
    assert "[Personal Memory Recall" not in hint
    # At least one of our surfaced cards has stale or T1 warning
    if any(it["slug"] == "nebula-cache-tuning" for it in ptr_res["items"]):
        assert "⚠stale" in hint
    if any(it["slug"] == "nebula-cache-notes" for it in ptr_res["items"]):
        assert "⚠T1" in hint

    # 3. Session dedup: excluding already surfaced slugs prevents repeat emission
    first_slugs = [it["slug"] for it in ptr_res["items"]]
    ptr_res2 = client.post(
        "/recall",
        json={
            "query": "Nebula cache tuning strategy benchmark runtime",
            "top_k": 5,
            "min_score": 0.25,
            "force": True,
            "recall_format": "pointer",
            "exclude_slugs": first_slugs,
        },
    ).json()
    second_slugs = [it["slug"] for it in ptr_res2["items"]]
    assert not (set(first_slugs) & set(second_slugs))

    # 4. In pointer mode, raw_pending strictly obeys high min_score (never bypasses) and respects exclude_raw_refs
    client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-other-pending",
            "workspace": r"d:\projects\Nebula",
            "user_input": "Unrelated grocery list apples bananas oranges",
            "assistant_output": "Added apples bananas oranges to grocery list.",
        },
    )
    low_match = client.post(
        "/recall",
        json={
            "query": "Nebula cache tuning kernel scheduler",
            "top_k": 2,
            "min_score": 0.92,
            "force": True,
            "include_raw": "always",
            "recall_format": "pointer",
        },
    ).json()
    assert low_match["raw_items"] == []

    # Verify exclude_raw_refs suppresses already-shown L3 turn
    client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-l3-dedup",
            "workspace": r"d:\projects\Zeta",
            "user_input": "ZETA_HYPERION_TOKEN_7781 latency measurement",
            "assistant_output": "ZETA_HYPERION_TOKEN_7781 measured 4.2ms p99.",
        },
    )
    l3_first = client.post(
        "/recall",
        json={
            "query": "ZETA_HYPERION_TOKEN_7781 latency",
            "top_k": 2,
            "min_score": 0.35,
            "force": True,
            "recall_format": "pointer",
            "exclude_session_id": "sess-caller",
        },
    ).json()
    assert len(l3_first["raw_items"]) == 1
    seen_uid = l3_first["raw_items"][0]["turn_uid"]
    l3_second = client.post(
        "/recall",
        json={
            "query": "ZETA_HYPERION_TOKEN_7781 latency",
            "top_k": 2,
            "min_score": 0.35,
            "force": True,
            "recall_format": "pointer",
            "exclude_session_id": "sess-caller",
            "exclude_raw_refs": [seen_uid],
        },
    ).json()
    assert l3_second["raw_items"] == []

    # 5. Server env override MEMORY_RECALL_FORMAT=pointer is reflected in /health
    monkeypatch.setenv("MEMORY_RECALL_FORMAT", "pointer")
    health = client.get("/health").json()
    assert health["version"] == v41_env["server"].VERSION
    assert health["default_recall_format"] == "pointer"
    assert health["recent_pulse_hours"] == 72


def test_v41_recent_pulse_endpoint(v41_env) -> None:
    """V2 (R3): GET /l0-index?include_recent=true returns deterministic zero-LLM 72h pulse (<=10 lines, <=900 chars) without breaking default /l0-index."""
    client = v41_env["client"]
    repo_dir = v41_env["repo_dir"]
    today_s = datetime.date.today().isoformat()
    old_s = (datetime.date.today() - datetime.timedelta(days=15)).isoformat()

    # Add one recent episode and one stale episode (outside 72h)
    (repo_dir / f"episodes/{today_s}-sprint-review.md").write_text(
        f"---\ntitle: Sprint Review & Pointer Architecture\nstatus: active\nscope: global\nupdated: {today_s}\n---\n\nSummary.\n",
        encoding="utf-8",
    )
    (repo_dir / f"episodes/{old_s}-ancient-note.md").write_text(
        f"---\ntitle: Ancient Two Week Old Episode\nstatus: active\nscope: global\nupdated: {old_s}\n---\n\nOld.\n",
        encoding="utf-8",
    )
    v41_env["server"].index.rebuild(with_embeddings=False)

    # Ingest two recent turns in the same session (with bare n: workspace to verify normalization)
    for idx in range(2):
        client.post(
            "/ingest",
            json={
                "harness": "antigravity",
                "session_id": "sess-pulse-abc123",
                "workspace": "n:",
                "user_input": f"Turn {idx + 1}: designing coordinate-first memory pulse summary",
                "assistant_output": "Agreed on deterministic zero-LLM 72h pulse aggregation.",
            },
        )

    # Backward-compatible GET /l0-index (no query params)
    plain = client.get("/l0-index").json()
    assert "content" in plain and "Memory Index" in plain["content"]
    assert "recent_pulse" not in plain

    # Opt-in include_recent=true
    with_pulse = client.get("/l0-index?include_recent=true&recent_hours=72").json()
    assert with_pulse["content"] == plain["content"]
    pulse_text = with_pulse["recent_pulse"]
    assert pulse_text
    assert len(pulse_text.splitlines()) <= 10
    assert len(pulse_text) <= 900
    assert f"{today_s}-sprint-review" in pulse_text
    assert f"{old_s}-ancient-note" not in pulse_text
    assert "antigravity/global" in pulse_text
    assert "/n:" not in pulse_text
    assert with_pulse["recent_pulse_meta"]["hours"] == 72


def test_v41_mcp_memory_read_slug_alias(v41_env) -> None:
    """V2 (R6): MCP memory_read accepts both `target` and `slug` alias without returning 'Card not found: None'."""
    client = v41_env["client"]
    assert (
        client.post(
            "/cards",
            json={
                "category": "concepts",
                "slug": "coordinate-first-design",
                "title": "Coordinate-First Design",
                "content": "Pointer-first recall keeps strong models focused.",
                "push": False,
            },
        ).status_code
        == 200
    )

    # Call with `slug` alias
    r_slug = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {"name": "memory_read", "arguments": {"slug": "coordinate-first-design"}},
        },
    ).json()
    assert r_slug["result"]["isError"] is False
    assert "Coordinate-First Design" in r_slug["result"]["content"][0]["text"]

    # Call with original `target`
    r_target = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {"name": "memory_read", "arguments": {"target": "coordinate-first-design"}},
        },
    ).json()
    assert r_target["result"]["isError"] is False
    assert "Coordinate-First Design" in r_target["result"]["content"][0]["text"]

    # Call with neither -> explicit helpful error (not 'Card not found: None')
    r_empty = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": {"name": "memory_read", "arguments": {}},
        },
    ).json()
    assert r_empty["result"]["isError"] is True
    assert "None" not in r_empty["result"]["content"][0]["text"]


def test_v41_dream_json_repair_retry_and_backlog(v41_env) -> None:
    """V3 (R4): Dream repairs malformed JSON, retries once on parse error, isolates poison batches, and expands scheduler rounds on backlog."""
    dw = v41_env["server"].dream_worker
    inbox_dir = v41_env["inbox_dir"]

    # 1. Structural repair handles trailing commas, fences, and unescaped newlines inside strings
    broken_json = '```json\n{"worth_recording": true,\n "skip_reason": "line1\nline2",\n "items": [1, 2,],\n}\n```'
    repaired = _repair_json_text(broken_json)
    parsed = _extract_json_obj(broken_json)
    assert parsed["worth_recording"] is True
    assert parsed["items"] == [1, 2]
    assert "line1\nline2" in parsed["skip_reason"]
    assert repaired.startswith("{")

    # 2. _call_llm_json executes 1 corrective retry when attempt 1 returns unrepairable JSON
    call_stages: List[str] = []

    def retry_caller(stage, model, sys_p, user_p, max_tok, effort):
        call_stages.append(stage)
        if not stage.endswith("_json_retry"):
            return {"parsed": None, "raw_response": '{"worth_recording": true, broken_syntax'}
        return {"parsed": None, "raw_response": '{"worth_recording": false, "skip_reason": "recovered_after_retry"}'}

    dw.cfg_overrides = {"llm_caller": retry_caller}
    (inbox_dir / "pending" / "001-retry.json").write_text(
        json.dumps(
            {
                "harness": "antigravity",
                "session_id": "s-retry",
                "user_input": "Testing JSON syntax recovery retry",
                "assistant_output": "Should succeed on retry attempt.",
            }
        ),
        encoding="utf-8",
    )
    res_retry = dw.run_dream(dry_run=False, as_of_date=datetime.date(2026, 12, 17))
    assert res_retry["status"] == "skipped_noise"
    assert res_retry["skip_reason"] == "recovered_after_retry"
    assert call_stages == ["triage", "triage_json_retry"]

    # 3. Poison batch quarantine after DREAM_POISON_MAX_FAILURES (2) unblocks subsequent batches
    def always_bad_for_poison(stage, model, sys_p, user_p, max_tok, effort):
        if "POISON_PAYLOAD_MARKER" in user_p:
            return {"parsed": None, "raw_response": "{totally broken unrecoverable"}
        return {"parsed": {"worth_recording": False, "skip_reason": "clean_batch_ok"}, "raw_response": "{}"}

    dw.cfg_overrides = {"llm_caller": always_bad_for_poison, "poison_max_failures": 2, "max_batch_items": 1}
    (inbox_dir / "pending" / "001-poison.json").write_text(
        json.dumps({"harness": "agy", "user_input": "POISON_PAYLOAD_MARKER", "assistant_output": "bad batch"}),
        encoding="utf-8",
    )
    (inbox_dir / "pending" / "002-healthy.json").write_text(
        json.dumps({"harness": "agy", "user_input": "Normal healthy turn", "assistant_output": "healthy output"}),
        encoding="utf-8",
    )

    # First failure increments counter without discarding
    fail1 = dw.run_dream(dry_run=False, max_items=1, as_of_date=datetime.date(2026, 12, 17))
    assert fail1["status"] == "error"
    assert fail1["failure_count"] == 1
    assert (inbox_dir / "pending" / "001-poison.json").exists()

    # Second failure isolates poison batch into inbox/failed_batches/
    fail2 = dw.run_dream(dry_run=False, max_items=1, as_of_date=datetime.date(2026, 12, 17))
    assert fail2["status"] == "poison_quarantined"
    assert "001-poison.json" in fail2["quarantined_files"]
    assert not (inbox_dir / "pending" / "001-poison.json").exists()
    assert (inbox_dir / "failed_batches" / "001-poison.json").exists()

    # Next run immediately processes 002-healthy.json without being blocked!
    ok_next = dw.run_dream(dry_run=False, max_items=1, as_of_date=datetime.date(2026, 12, 17))
    assert ok_next["status"] == "skipped_noise"
    assert ok_next["skip_reason"] == "clean_batch_ok"

    # 4. Backlog scheduler round expansion
    cfg = dw._cfg()
    assert dw.compute_scheduler_rounds("weekday_scheduled", 10, cfg) == 3
    assert dw.compute_scheduler_rounds("weekday_scheduled", 40, cfg) == 8
    assert dw.compute_scheduler_rounds("weekend_batch", 10, cfg) == 1
    assert dw.compute_scheduler_rounds("weekend_batch", 120, cfg) == 8


def test_v41_dream_tiered_reasoning_effort_env(v41_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-stage DREAM_TRIAGE_REASONING_EFFORT and DREAM_CONSOLIDATE_REASONING_EFFORT override global fallback."""
    monkeypatch.setenv("DREAM_MODEL", "gemini-4-helium")
    monkeypatch.setenv("DREAM_TRIAGE_MODEL", "gemini-4-helium")
    monkeypatch.setenv("DREAM_CONSOLIDATE_MODEL", "gemini-4-neon")
    monkeypatch.setenv("DREAM_REASONING_EFFORT", "medium")
    monkeypatch.setenv("DREAM_TRIAGE_REASONING_EFFORT", "low")
    monkeypatch.delenv("DREAM_CONSOLIDATE_REASONING_EFFORT", raising=False)

    dw = v41_env["server"].dream_worker
    inbox_dir = v41_env["inbox_dir"]

    recorded_calls: List[Tuple[str, str, str]] = []

    def fake_caller(stage, model, sys_p, user_p, max_tok, effort):
        recorded_calls.append((stage, model, effort))
        if stage == "connection_test":
            return {"ok": True, "greeting": "dream-ready"}
        if stage == "triage":
            return {"worth_recording": True, "skip_reason": "", "topic_hints": ["test"], "candidate_slugs": []}
        return {"episode_summary": "ok", "cards": [], "index_updates": []}

    dw.cfg_overrides = {"llm_caller": fake_caller}

    cfg = dw._cfg()
    assert cfg["triage_reasoning_effort"] == "low"
    assert cfg["consolidate_reasoning_effort"] == "medium"

    st = dw.status()["config"]
    assert st["triage_reasoning_effort"] == "low"
    assert st["consolidate_reasoning_effort"] == "medium"

    test_res = dw.test_llm_connection()
    assert test_res["ok"] is True
    assert test_res["triage_reasoning_effort"] == "low"
    assert test_res["consolidate_reasoning_effort"] == "medium"
    assert recorded_calls == [
        ("connection_test", "gemini-4-helium", "low"),
        ("connection_test", "gemini-4-neon", "medium"),
    ]

    # Explicit consolidate override takes precedence over global DREAM_REASONING_EFFORT
    monkeypatch.setenv("DREAM_CONSOLIDATE_REASONING_EFFORT", "high")
    recorded_calls.clear()
    (inbox_dir / "pending" / "001-tiered.json").write_text(
        json.dumps({"harness": "agy", "user_input": "tiered test", "assistant_output": "verified"}),
        encoding="utf-8",
    )
    dw.run_dream(dry_run=True, as_of_date=datetime.date(2026, 12, 19))
    assert recorded_calls == [
        ("triage", "gemini-4-helium", "low"),
        ("consolidate", "gemini-4-neon", "high"),
    ]


def test_v41_mem_hook_agy_subagent_zero_l0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """V4 (R7): AGY SessionStart returns {} and subagent PreInvocation (empty lastUserInput) makes 0 HTTP calls; Codex keeps SessionStart L0+pulse."""
    monkeypatch.setenv("MEMORY_HUB_URLS", "http://127.0.0.1:8788")
    mod = _load_module("mem_hook_v41_sub", CLIENT_DIR / "mem_hook.py")
    monkeypatch.setattr(mod, "STATE_FILE", tmp_path / "state.json")

    calls: List[Tuple[str, str]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path))
        if path.startswith("/l0-index"):
            return {"content": "# L0 Map", "recent_pulse": "[Recent 72h Pulse]\n- recent item"}
        return {}

    monkeypatch.setattr(mod, "_http_json", fake_http)

    # AGY SessionStart -> {} with 0 HTTP calls
    assert mod._do_session_start("agy") == {}
    assert calls == []

    # AGY subagent PreInvocation (no lastUserInput, no CHECKPOINT) -> {} with 0 HTTP calls
    sub_transcript = tmp_path / "sub.jsonl"
    sub_transcript.write_text('{"type": "PLANNER_RESPONSE", "content": "subagent step"}\n', encoding="utf-8")
    assert (
        mod._do_recall(
            "agy",
            "PreInvocation",
            {"conversationId": "sub-01", "lastUserInput": "", "transcriptPath": str(sub_transcript)},
        )
        == {}
    )
    assert calls == []

    # Codex SessionStart keeps L0 + 72h pulse
    cdx = mod._do_session_start("codex")
    assert calls == [("GET", "/l0-index?include_recent=true")]
    ctx = cdx["hookSpecificOutput"]["additionalContext"]
    assert "<personal_memory_l0_index>" in ctx
    assert "<personal_memory_recent_pulse>" in ctx

    # Device detection contains no hardcoded LAN IP
    src = (CLIENT_DIR / "mem_hook.py").read_text(encoding="utf-8")
    assert "192.168." not in src
    assert mod._detect_device()


def test_v41_mem_hook_turn1_l0_pointer_and_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """V4 (R7): Human Turn 1 lazily injects L0+72h pulse then pointer hint (default min_score=0.62, pointer, exclude_session_id); Turn 2 dedupes seen slugs/raw_refs."""
    monkeypatch.delenv("MEMORY_HUB_MIN_SCORE", raising=False)
    monkeypatch.delenv("MEMORY_HUB_RECALL_FORMAT", raising=False)
    monkeypatch.delenv("MEMORY_HUB_INCLUDE_RECENT", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    mod = _load_module("mem_hook_v41_turn1", CLIENT_DIR / "mem_hook.py")
    monkeypatch.setattr(mod, "STATE_FILE", tmp_path / "state.json")

    assert mod.MIN_SCORE == 0.62
    assert mod.RECALL_FORMAT == "pointer"
    assert mod.INCLUDE_RECENT is True

    transcript = tmp_path / "human.jsonl"
    transcript.write_text('{"type": "USER_INPUT", "step_index": 0, "content": "Review memory recall"}\n', encoding="utf-8")

    recorded: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        recorded.append((method, path, payload))
        if path.startswith("/l0-index"):
            return {"content": "# L0 Map", "recent_pulse": "[Recent 72h Pulse]\n- today work"}
        if path == "/recall":
            if not (payload or {}).get("exclude_slugs"):
                return {
                    "formatted_hint": "[MemPtr] [[local-memory-hub]] DreamWiki (0.81) -> memory_read('local-memory-hub')",
                    "items": [{"slug": "local-memory-hub"}],
                    "raw_items": [{"turn_uid": "raw-uid-1"}],
                }
            return {"formatted_hint": "", "items": [], "raw_items": []}
        return None

    monkeypatch.setattr(mod, "_http_json", fake_http)

    # Turn 1: injects L0+pulse first, pointer second
    t1 = mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "conv-human-1", "lastUserInput": "Review memory recall", "transcriptPath": str(transcript)},
    )
    assert len(t1["injectSteps"]) == 2
    assert "<personal_memory_l0_index>" in t1["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "<personal_memory_recent_pulse>" in t1["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[MemPtr]" in t1["injectSteps"][1]["systemMessage"]["systemMessage"]

    recall_req1 = recorded[1][2]
    assert recall_req1 is not None
    assert recall_req1["recall_format"] == "pointer"
    assert recall_req1["min_score"] == 0.62
    assert recall_req1["exclude_session_id"] == "conv-human-1"
    assert recall_req1["exclude_slugs"] == []

    # Turn 2 (new user input): skips L0, sends previously surfaced slug & raw_ref for dedup
    recorded.clear()
    t2 = mod._do_recall(
        "agy",
        "PreInvocation",
        {"conversationId": "conv-human-1", "lastUserInput": "Follow-up on DreamWiki recall", "transcriptPath": str(transcript)},
    )
    assert t2 == {}
    assert len(recorded) == 1
    assert recorded[0][1] == "/recall"
    recall_req2 = recorded[0][2]
    assert recall_req2 is not None
    assert "local-memory-hub" in recall_req2["exclude_slugs"]
    assert "raw-uid-1" in recall_req2["exclude_raw_refs"]


def test_v41_mem_hook_compaction_epoch_recovery_and_dedup_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """V4 (R11): New CHECKPOINT (even with invocationNum > 0 & same lastUserInput) atomically restores L0+72h pulse, clears seen_coords & recall_bucket, and is idempotent on repeat."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    mod = _load_module("mem_hook_v41_ckpt", CLIENT_DIR / "mem_hook.py")
    monkeypatch.setattr(mod, "STATE_FILE", tmp_path / "state.json")

    transcript = tmp_path / "compacted.jsonl"
    transcript.write_text(
        "\n".join(
            [
                json.dumps({"type": "USER_INPUT", "step_index": 1, "content": "Long refactor task"}),
                json.dumps({"type": "CHECKPOINT", "step_index": 240, "summary": "context compacted"}),
                json.dumps({"type": "PLANNER_RESPONSE", "step_index": 241, "content": "continuing"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    digest = hashlib.sha1(b"Long refactor task").hexdigest()[:16]
    mod._save_state(
        {
            "recall": {"agy:conv-c": digest},
            "ingest": {},
            "l0_ckpt": {},
            "l0_init": {"agy:conv-c": 100},
            "seen_coords": {"agy:conv-c": {"slugs": ["already-seen-card"], "raw_refs": ["old-ref"]}},
        }
    )

    calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.7):
        calls.append((method, path, payload))
        if path.startswith("/l0-index"):
            return {"content": "# Fresh L0", "recent_pulse": "[Recent 72h Pulse]\n- active pulse"}
        if path == "/recall":
            return {
                "formatted_hint": "[MemPtr] [[already-seen-card]] (0.88) -> memory_read('already-seen-card')",
                "items": [{"slug": "already-seen-card"}],
                "raw_items": [],
            }
        return None

    monkeypatch.setattr(mod, "_http_json", fake_http)

    payload = {
        "conversationId": "conv-c",
        "invocationNum": 4,
        "lastUserInput": "Long refactor task",
        "transcriptPath": str(transcript),
    }

    # First call after CHECKPOINT: restores L0+pulse AND resets seen_coords & recall_bucket so recall fires with empty exclude_slugs
    first = mod._do_recall("agy", "PreInvocation", payload)
    assert len(first["injectSteps"]) == 2
    l0_msg = first["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "<personal_memory_l0_index>" in l0_msg
    assert "<personal_memory_recent_pulse>" in l0_msg
    assert calls[0][1] == "/l0-index?include_recent=true"
    assert calls[1][1] == "/recall"
    assert calls[1][2]["exclude_slugs"] == []
    assert calls[1][2]["exclude_raw_refs"] == []

    # Second call in same epoch: 0 HTTP calls, completely idempotent
    calls.clear()
    second = mod._do_recall("agy", "PreInvocation", payload)
    assert second == {}
    assert calls == []

    # Verify _save_state prunes ALL 5 state buckets to <= 80 entries
    big_state = {
        bucket: {f"k-{i}": i for i in range(95)}
        for bucket in mod.STATE_BUCKETS
    }
    mod._save_state(big_state)
    loaded = mod._load_state()
    for bucket in mod.STATE_BUCKETS:
        assert len(loaded[bucket]) == 80
        assert "k-0" not in loaded[bucket]
        assert loaded[bucket]["k-94"] == 94


def test_v41_mem_hook_stop_long_turn_over_60_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """V4 (R11): Stop _extract_last_exchange accurately recovers USER_INPUT and PLANNER_RESPONSE across 180+ steps containing CHECKPOINT and SYSTEM_MESSAGE."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    mod = _load_module("mem_hook_v41_stop", CLIENT_DIR / "mem_hook.py")

    entries: List[Dict[str, Any]] = [
        {"type": "USER_INPUT", "step_index": 0, "content": "Initial 180-step architecture refactoring prompt"},
    ]
    for i in range(1, 185):
        if i == 90:
            entries.append({"type": "CHECKPOINT", "step_index": i, "content": "Compaction summary text"})
        elif i == 91:
            entries.append({"type": "SYSTEM_MESSAGE", "step_index": i, "content": "<personal_memory_l0_index>L0</personal_memory_l0_index>"})
        else:
            entries.append({"type": "TOOL_CALL", "step_index": i, "tool_name": "read_file", "content": f"step {i}"})
    entries.append({"type": "PLANNER_RESPONSE", "step_index": 185, "content": "Completed all 180 steps cleanly."})

    t_path = tmp_path / "long_turn.jsonl"
    t_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

    last_user, last_assistant = mod._extract_last_exchange(str(t_path))
    assert last_user == "Initial 180-step architecture refactoring prompt"
    assert last_assistant == "Completed all 180 steps cleanly."


def test_v41_pi_extension_contract() -> None:
    """V6 (R8): Static contract verification for client/pi/memory-hub.ts."""
    ts_src = (CLIENT_DIR / "pi" / "memory-hub.ts").read_text(encoding="utf-8")
    for token in (
        'recallFormat: RecallFormat = "pointer"',
        "let minScore = 0.62",
        "/l0-index?include_recent=true",
        "exclude_session_id",
        "exclude_slugs",
        "exclude_raw_refs",
        "recall_format: CLIENT_CFG.recallFormat",
        "headers.Authorization = `Bearer ${CLIENT_CFG.token}`",
        "<personal_memory_recent_pulse>",
    ):
        assert token in ts_src, f"Missing expected contract token in memory-hub.ts: {token}"


def test_v41_audit_script_synthetic(tmp_path: Path) -> None:
    """V4 (R9): client/audit_session_recall.py computes accurate privacy-safe metrics over synthetic transcripts."""
    audit_mod = _load_module("audit_session_recall_test", CLIENT_DIR / "audit_session_recall.py")

    brain = tmp_path / "brain"
    # Session 1: Human session with 2 turns, 1 CHECKPOINT recovered, 1 L3 self-echo, 1 pointer, 1 MCP call + error
    s1_log = brain / "sess-human-1111" / ".system_generated" / "logs" / "transcript.jsonl"
    s1_log.parent.mkdir(parents=True, exist_ok=True)
    s1_entries = [
        {"type": "SYSTEM_MESSAGE", "content": "<personal_memory_l0_index>\nL0\n</personal_memory_l0_index>\n<personal_memory_recent_pulse>\npulse\n</personal_memory_recent_pulse>"},
        {"type": "USER_INPUT", "content": "SECRET_PRIVATE_PHRASE_XYZ discussing memory hub recall latency"},
        {
            "type": "SYSTEM_MESSAGE",
            "content": "[Personal Memory Recall · Soft Hints]\n- [L3 · Recent Unconsolidated · 2026-12-16]: SECRET_PRIVATE_PHRASE_XYZ discussing memory hub",
        },
        {"type": "CHECKPOINT", "step_index": 50, "summary": "compacted"},
        {"type": "SYSTEM_MESSAGE", "content": "<personal_memory_l0_index>\nL0 restored\n</personal_memory_l0_index>"},
        {"type": "USER_INPUT", "content": "Second question about pointer mode"},
        {"type": "SYSTEM_MESSAGE", "content": "[MemPtr] [[local-memory-hub]] DreamWiki (0.80) -> memory_read('local-memory-hub')"},
        {"type": "TOOL_CALL", "tool_name": "memory_read", "content": "memory_read(slug='local-memory-hub')"},
        {"type": "TOOL_RESULT", "content": "Card not found: None", "isError": True},
    ]
    s1_log.write_text("\n".join(json.dumps(e) for e in s1_entries) + "\n", encoding="utf-8")

    # Session 2: Subagent session with 0 USER_INPUT and wasted L0 injection
    s2_log = brain / "sess-sub-2222" / ".system_generated" / "logs" / "transcript.jsonl"
    s2_log.parent.mkdir(parents=True, exist_ok=True)
    s2_entries = [
        {"type": "SYSTEM_MESSAGE", "content": "<personal_memory_l0_index>\n" + ("X" * 1024) + "\n</personal_memory_l0_index>"},
        {"type": "PLANNER_RESPONSE", "content": "Subagent finished"},
    ]
    s2_log.write_text("\n".join(json.dumps(e) for e in s2_entries) + "\n", encoding="utf-8")

    out_json = tmp_path / "baseline.json"
    rc = audit_mod.main(["--brain-dir", str(brain), "--out-json", str(out_json), "--quiet"])
    assert rc == 0
    assert out_json.exists()

    raw_json_text = out_json.read_text(encoding="utf-8")
    assert "SECRET_PRIVATE_PHRASE_XYZ" not in raw_json_text  # privacy-safe: no user prompt prose leaked

    metrics = json.loads(raw_json_text)
    assert metrics["total_sessions"] == 2
    assert metrics["human_sessions"] == 1
    assert metrics["subagent_sessions"] == 1
    assert metrics["human_turns"] == 2
    assert metrics["recall_injections"] == 2
    assert metrics["pointer_injections"] == 1
    assert metrics["excerpt_injections"] == 1
    assert metrics["l3_hits"] == 1
    assert metrics["l3_self_echo_hits"] == 1
    assert metrics["l3_self_echo_rate"] == 1.0
    assert metrics["subagent_l0_injections"] == 1
    assert metrics["subagent_l0_kb"] >= 1.0
    assert metrics["checkpoint_count"] == 1
    assert metrics["checkpoint_recovered_count"] == 1
    assert metrics["checkpoint_recovery_rate"] == 1.0
    assert metrics["mcp_memory_calls"] == 1
    assert metrics["mcp_memory_errors"] == 1


def test_v41_ingest_turn_key_in_place_replacement(v41_env) -> None:
    """R2: /ingest with matching (harness, session_id, turn_key) overwrites pending JSON & L3 chunks in-place without duplicates."""
    client = v41_env["client"]
    srv = v41_env["server"]
    pending_dir = v41_env["inbox_dir"] / "pending"

    r1 = client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-async-99",
            "workspace": r"d:\projects\DreamWiki",
            "turn_key": "turn-a1b2c3d4",
            "user_input": "Run parallel subagents to audit ASYNC_TOKEN_OMEGA",
            "assistant_output": "ASYNC_TOKEN_OMEGA draft step: waiting on two background subagents.",
        },
    )
    assert r1.status_code == 202
    d1 = r1.json()
    assert d1["queued"] is True
    assert d1["replaced"] is False
    assert len(list(pending_dir.glob("*.json"))) == 1

    # Second wakeup in same turn overwrites in-place and purges old L3 draft chunk
    r2 = client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-async-99",
            "workspace": r"d:\projects\DreamWiki",
            "turn_key": "turn-a1b2c3d4",
            "user_input": "Run parallel subagents to audit ASYNC_TOKEN_OMEGA",
            "assistant_output": "ASYNC_TOKEN_OMEGA final synthesis: all checks passed cleanly.",
        },
    )
    assert r2.status_code == 202
    d2 = r2.json()
    assert d2["queued"] is True
    assert d2["replaced"] is True
    assert d2["id"] == d1["id"]
    assert len(list(pending_dir.glob("*.json"))) == 1

    # Simulate restart by clearing in-memory turn_key cache; 3rd wakeup still finds & replaces on disk
    srv._TURN_KEY_FILES.clear()
    r3 = client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-async-99",
            "workspace": r"d:\projects\DreamWiki",
            "turn_key": "turn-a1b2c3d4",
            "user_input": "Run parallel subagents to audit ASYNC_TOKEN_OMEGA",
            "assistant_output": "ASYNC_TOKEN_OMEGA verified final conclusion after third wakeup.",
        },
    )
    assert r3.status_code == 202
    d3 = r3.json()
    assert d3["replaced"] is True
    assert d3["id"] == d1["id"]
    assert len(list(pending_dir.glob("*.json"))) == 1

    raw_hits = client.post(
        "/raw/search",
        json={"query": "ASYNC_TOKEN_OMEGA", "top_k": 5, "min_score": 0.1},
    ).json()["items"]
    assert len(raw_hits) == 1
    assert "verified final conclusion" in raw_hits[0]["content"]
    assert "draft step" not in raw_hits[0]["content"]

    # Distinct turn_key creates a new pending file
    r4 = client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-async-99",
            "workspace": r"d:\projects\DreamWiki",
            "turn_key": "turn-next9999",
            "user_input": "Follow-up turn on ASYNC_TOKEN_OMEGA",
            "assistant_output": "Recorded separate follow-up turn cleanly.",
        },
    )
    assert r4.status_code == 202
    assert r4.json()["replaced"] is False
    assert len(list(pending_dir.glob("*.json"))) == 2


def test_v41_pointer_format_includes_compact_date_within_budget(v41_env) -> None:
    """R4: L1 [MemPtr] pointers include compact @YYYY-MM-DD (preferring verified_at) while staying <=2 lines and <=320 chars."""
    client = v41_env["client"]
    cards = [
        {
            "category": "decisions",
            "slug": "chronos-pointer-date-check",
            "title": "Chronos Pointer Date Tagging Architecture",
            "content": "## Budget Enforcement\nChronos pointer date tagging ensures temporal awareness in sparse recall lines.",
            "status": "validated",
            "trust": "user_verified",
            "volatility": "evolving",
            "verified_at": "2026-10-15",
            "push": False,
        },
        {
            "category": "concepts",
            "slug": "chronos-secondary-card-notes",
            "title": "Chronos Secondary Reference Notes With Long Title",
            "content": "## Long Section Heading Name\nChronos pointer date tagging secondary reference notes for multi-line budget checks.",
            "status": "active",
            "trust": "user_verified",
            "volatility": "evolving",
            "verified_at": "2026-11-02",
            "push": False,
        },
    ]
    for c in cards:
        assert client.post("/cards", json=c).status_code == 200

    res = client.post(
        "/recall",
        json={
            "query": "Chronos pointer date tagging architecture reference",
            "top_k": 5,
            "min_score": 0.25,
            "force": True,
            "recall_format": "pointer",
        },
    ).json()
    hint = res["formatted_hint"]
    lines = [ln for ln in hint.splitlines() if ln.strip()]
    assert 1 <= len(lines) <= 2
    assert len(hint) <= 320
    assert "@2026-10-15" in hint
    assert "-> memory_read('chronos-pointer-date-check')" in hint


def test_v41_dream_stage4_reverse_supersedes_backfill_and_profile_quarantine(
    v41_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5: Stage 4 deterministically backfills superseded_by on obsolete wiki cards without washing verified_at, routing wiki/profile/* to Quarantine."""
    client = v41_env["client"]
    dw = v41_env["server"].dream_worker
    inbox_dir = v41_env["inbox_dir"]
    repo_dir = v41_env["repo_dir"]

    monkeypatch.setenv("QUARANTINE_CORE_INDEX", "true")
    monkeypatch.setenv("ARCHIVE_RAW_TO_GIT", "false")

    old_date = "2026-08-01"
    assert (
        client.post(
            "/cards",
            json={
                "category": "decisions",
                "slug": "old-gateway-choice",
                "title": "Old Gateway Choice",
                "content": "Original gateway body prose that must remain verbatim.",
                "status": "validated",
                "trust": "user_verified",
                "volatility": "volatile",
                "verified_at": old_date,
                "push": False,
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/cards",
            json={
                "category": "profile",
                "slug": "core-identity-habit",
                "title": "Core Identity Habit",
                "content": "Profile core habit that requires Quarantine approval before mutation.",
                "status": "validated",
                "trust": "user_verified",
                "volatility": "timeless",
                "verified_at": old_date,
                "push": False,
            },
        ).status_code
        == 200
    )

    (inbox_dir / "pending" / "001-supersede.json").write_text(
        json.dumps(
            {
                "harness": "antigravity",
                "session_id": "s-sup-1",
                "user_input": "We replaced old-gateway-choice with new-gateway-choice.",
                "assistant_output": "Adopted new-gateway-choice superseding old-gateway-choice.",
            }
        ),
        encoding="utf-8",
    )

    def fake_caller(stage, model, sys_p, user_p, max_tok, effort):
        if stage == "triage":
            return {
                "worth_recording": True,
                "skip_reason": "",
                "existing_cards_to_load": ["old-gateway-choice"],
                "planned_topics": ["New Gateway Choice"],
            }
        return {
            "summary": "Adopted new-gateway-choice superseding old-gateway-choice",
            "card_operations": [
                {
                    "action": "upsert",
                    "category": "decisions",
                    "slug": "new-gateway-choice",
                    "title": "New Gateway Choice",
                    "status": "exploring",
                    "scope": "global",
                    "trust": "self_conversation",
                    "volatility": "evolving",
                    "superseded_by": None,
                    "tags": ["gateway"],
                    "related": ["old-gateway-choice", "core-identity-habit"],
                    "relations": [
                        {"to": "old-gateway-choice", "type": "supersedes"},
                        {"to": "core-identity-habit", "type": "supersedes"},
                    ],
                    "content": "Switched to the unified Tailscale gateway replacing old-gateway-choice and updating habit.",
                }
            ],
            "episode": {"create": False},
            "updated_index_md": None,
        }

    dw.cfg_overrides = {"llm_caller": fake_caller}
    res = dw.run_dream(dry_run=False, as_of_date=datetime.date(2026, 12, 20))
    assert res["status"] == "ok"

    # 1. Normal wiki/decisions card got deterministic reverse superseded_by backfill without washing verified_at
    backfilled = res["gate_decisions"]["backfilled_superseded_cards"]
    assert any(b["slug"] == "old-gateway-choice" and b["superseded_by"] == "new-gateway-choice" for b in backfilled)
    old_card = client.get("/cards/old-gateway-choice").json()
    assert old_card["superseded_by"] == "new-gateway-choice"
    assert old_card["verified_at"] == old_date
    old_disk = (repo_dir / "wiki/decisions/old-gateway-choice.md").read_text(encoding="utf-8")
    assert "Original gateway body prose that must remain verbatim." in old_disk

    # Superseded old card is filtered out of default /recall
    rec = client.post(
        "/recall",
        json={"query": "Old Gateway Choice original gateway body", "top_k": 5, "min_score": 0.1, "force": True},
    ).json()
    assert all(it["slug"] != "old-gateway-choice" for it in rec["items"])

    # 2. wiki/profile/* card was NOT directly mutated on disk; instead staged to Quarantine
    prof_card = client.get("/cards/core-identity-habit").json()
    assert not prof_card["superseded_by"]
    assert any(
        q.get("target_path") == "wiki/profile/core-identity-habit.md"
        for q in res["quarantined_proposals"]
    )


def test_v41_audit_script_agy_planner_mcp_browser_ckpt_and_created_window(tmp_path: Path) -> None:
    """R3: audit_session_recall.py parses PLANNER_RESPONSE.tool_calls MCP invocations, isolates Browser Checkpoints, and defaults to created_at windowing."""
    audit_mod = _load_module("audit_session_recall_v41_r3", CLIENT_DIR / "audit_session_recall.py")
    brain = tmp_path / "brain"

    # Session A: real AGY format with PLANNER_RESPONSE.tool_calls calling call_mcp_tool(memory-hub) + non-MCP read_file containing 'Card not found:'
    s_a = brain / "sess-agy-real-1" / ".system_generated" / "logs" / "transcript.jsonl"
    s_a.parent.mkdir(parents=True, exist_ok=True)
    s_a.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {"type": "USER_INPUT", "created_at": "2026-12-18T10:00:00Z", "content": "Inspect memory hub cards"},
                {
                    "type": "SYSTEM_MESSAGE",
                    "created_at": "2026-12-18T10:00:01Z",
                    "content": "[MemPtr] [[local-memory-hub]] DreamWiki (0.84 @2026-12-18) -> memory_read('local-memory-hub')",
                },
                {
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-18T10:00:02Z",
                    "tool_calls": [
                        {
                            "name": "call_mcp_tool",
                            "args": {"ServerName": '"memory-hub"', "ToolName": '"memory_read"', "Arguments": '{"slug":"local-memory-hub"}'},
                        },
                        {
                            "name": "call_mcp_tool",
                            "args": {"ServerName": '"memory-hub"', "ToolName": '"memory_search_raw"', "Arguments": '{"query":"test"}'},
                        },
                        {
                            "name": "read_file",
                            "args": {"Path": '"server/tests/test_dreamwiki_v41.py"'},
                        },
                    ],
                },
                {"type": "GENERIC", "status": "DONE", "content": "OK"},
                {"type": "GENERIC", "status": "ERROR", "content": "Card not found: missing-slug"},
                {"type": "GENERIC", "status": "DONE", "content": 'assert "Card not found:" in text'},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Session B: browser subagent with # Browser Session Checkpoint (must NOT pollute main checkpoint_count)
    s_b = brain / "sess-browser-2" / ".system_generated" / "logs" / "transcript.jsonl"
    s_b.parent.mkdir(parents=True, exist_ok=True)
    s_b.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {"type": "CHECKPOINT", "created_at": "2026-12-18T11:00:00Z", "content": "# Browser Session Checkpoint\nURL: https://example.com"},
                {"type": "PLANNER_RESPONSE", "created_at": "2026-12-18T11:00:05Z", "content": "Navigating"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Session C: old session created on 2026-12-10 (file mtime is now) with old excerpt recall
    s_c = brain / "sess-old-touched-3" / ".system_generated" / "logs" / "transcript.jsonl"
    s_c.parent.mkdir(parents=True, exist_ok=True)
    s_c.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {"type": "USER_INPUT", "created_at": "2026-12-10T08:00:00Z", "content": "Old v4.0 prompt"},
                {"type": "SYSTEM_MESSAGE", "created_at": "2026-12-10T08:00:01Z", "content": "[Personal Memory Recall · Soft Hints]\n- old excerpt"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Default window_mode="created" filters out Session C despite fresh file mtime
    out_created = tmp_path / "created.json"
    rc = audit_mod.main(["--brain-dir", str(brain), "--since", "2026-12-17T00:00", "--out-json", str(out_created), "--quiet"])
    assert rc == 0
    m_created = json.loads(out_created.read_text(encoding="utf-8"))
    assert m_created["total_sessions"] == 2
    assert m_created["pointer_injections"] == 1
    assert m_created["excerpt_injections"] == 0
    assert m_created["checkpoint_count"] == 0
    assert m_created["browser_checkpoint_count"] == 1
    assert m_created["mcp_memory_calls"] == 2
    assert m_created["mcp_memory_errors"] == 1

    # Explicit --window-mode mtime includes Session C
    out_mtime = tmp_path / "mtime.json"
    rc2 = audit_mod.main(
        ["--brain-dir", str(brain), "--since", "2026-12-17T00:00", "--window-mode", "mtime", "--out-json", str(out_mtime), "--quiet"]
    )
    assert rc2 == 0
    m_mtime = json.loads(out_mtime.read_text(encoding="utf-8"))
    assert m_mtime["total_sessions"] == 3
    assert m_mtime["excerpt_injections"] == 1
