"""Offline regression suite for DreamWiki v4.0.0 (Iteration 003 Wave 1: P01 + P02).

Covers:
- P01: Multi-endpoint single-space failover (300ms connect fast-fail + 30s cooldown recovery),
  asymmetric query/document prefixes, endpoint parity verification, SQLite float16 vector
  persistence & model-switch rebuild, section-level recall, and anti-drift cosine calibration.
- P02: Turn-Pair contextual envelope L3 cold-tier chunking, real-time /ingest zero-amnesia
  indexing, raw/ + archive/ deduplication, sovereign L1-over-L3 tiered recall & memory_search_raw
  MCP tool, Dream Stage 4 deterministic [[wikilink]] pruning, Pi extension Bearer auth parity,
  and verify_embed_parity.py CLI behavior.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from embeddings import (  # noqa: E402
    EmbeddingProvider,
    OpenAICompatFailoverProvider,
    resolve_model_profile,
    verify_endpoint_parity,
)
from indexer import MemoryIndex, _pack_f16_vec, _unpack_f16_vec, chunk_raw_turn  # noqa: E402


def _deterministic_vec(text: str, dim: int = 32) -> List[float]:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in (text or "").lower().split():
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:2], "little") % dim
        sign = 1.0 if (h[2] & 1) == 0 else -1.0
        vec[idx] += sign
    if float(np.linalg.norm(vec)) == 0.0:
        vec[0] = 1.0
    vec /= float(np.linalg.norm(vec))
    return vec.tolist()


class CountingProvider(EmbeddingProvider):
    """Deterministic test provider counting query and document embedding calls."""

    provider_kind = "counting_mock"

    def __init__(self, model_name: str = "Qwen3-Embedding-0.6B-Q8_0", dim: int = 32) -> None:
        super().__init__(model_name=model_name)
        self.dim = dim
        self.query_calls: List[str] = []
        self.doc_calls: List[str] = []
        self.embed_status = "ready"
        self.embed_error = ""

    def is_ready(self) -> bool:
        return True

    def embed_query(self, text: str) -> np.ndarray:
        formatted = self.profile.format_query(text)
        self.query_calls.append(formatted)
        return np.asarray(_deterministic_vec(text, dim=self.dim), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for t in texts:
            formatted = self.profile.format_document(t)
            self.doc_calls.append(formatted)
            out.append(np.asarray(_deterministic_vec(t, dim=self.dim), dtype=np.float32))
        return out


class FixedMapProvider(EmbeddingProvider):
    """Maps substring keys to exact unit vectors for deterministic calibration and section tests."""

    provider_kind = "fixed_map"

    def __init__(self, model_name: str, mapping: Dict[str, List[float]], default_vec: List[float]) -> None:
        super().__init__(model_name=model_name)
        self.mapping = mapping
        self.default_vec = default_vec
        self.embed_status = "ready"
        self.embed_error = ""

    def is_ready(self) -> bool:
        return True

    def _lookup(self, text: str) -> np.ndarray:
        for key, raw in self.mapping.items():
            if key in text:
                arr = np.asarray(raw, dtype=np.float32)
                return arr / float(np.linalg.norm(arr))
        arr = np.asarray(self.default_vec, dtype=np.float32)
        return arr / float(np.linalg.norm(arr))

    def embed_query(self, text: str) -> np.ndarray:
        return self._lookup(text)

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        return [self._lookup(t) for t in texts]


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("wiki/profile", "wiki/ideas", "wiki/concepts", "wiki/projects", "wiki/decisions", "episodes", "raw"):
        (repo_dir / sub).mkdir(parents=True, exist_ok=True)
    (repo_dir / "index.md").write_text(
        "# Test L0 Index\n\n## Core\n- [[core-pref]] (active): core engineering preferences\n",
        encoding="utf-8",
    )
    (repo_dir / "log.md").write_text("# Memory Log\n", encoding="utf-8")
    (repo_dir / "SCHEMA.md").write_text("# Schema\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Bot"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.local"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)


@pytest.fixture()
def v40_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo_dir = tmp_path / "repo"
    index_dir = tmp_path / "index"
    inbox_dir = tmp_path / "inbox"
    models_dir = tmp_path / "models"
    _init_temp_git_repo(repo_dir)
    (inbox_dir / "pending").mkdir(parents=True, exist_ok=True)
    (inbox_dir / "archive").mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("MEMORY_REPO_DIR", str(repo_dir))
    monkeypatch.setenv("MEMORY_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("MEMORY_INBOX_DIR", str(inbox_dir))
    monkeypatch.setenv("MEMORY_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("GIT_REMOTE_URL", "")
    monkeypatch.setenv("MEMORY_API_TOKEN", "")
    monkeypatch.setenv("EMBED_ENDPOINTS", "")
    monkeypatch.setenv("EMBED_MODEL", "Qwen3-Embedding-0.6B-Q8_0")
    monkeypatch.setenv("L3_RAW_ENABLED", "true")
    monkeypatch.setenv("L3_AUTO_FALLBACK_MAX_ITEMS", "2")
    monkeypatch.setenv("L3_PENDING_RECALL_MIN_SCORE", "0.42")
    monkeypatch.setenv("L3_ARCHIVE_RECALL_MIN_SCORE", "0.45")
    monkeypatch.setenv("ARCHIVE_RAW_TO_GIT", "true")
    monkeypatch.setenv("UI_LOCALE", "en")

    import embeddings
    import indexer
    import quarantine
    import connectors
    import dream_worker
    import server

    importlib.reload(embeddings)
    importlib.reload(indexer)
    importlib.reload(quarantine)
    importlib.reload(connectors)
    importlib.reload(dream_worker)
    importlib.reload(server)

    monkeypatch.setattr(server.index, "load_embedder_async", lambda: None)
    monkeypatch.setattr(server.dream_worker, "start_scheduler", lambda: None)

    client = TestClient(server.app)
    return {
        "client": client,
        "server": server,
        "indexer": indexer,
        "dream_worker": dream_worker,
        "repo_dir": repo_dir,
        "index_dir": index_dir,
        "inbox_dir": inbox_dir,
        "models_dir": models_dir,
    }


# ---------------------------------------------------------------------------
# P01 Tests: Failover Provider, Prefixes, Persistence, Section Recall, Fusion
# ---------------------------------------------------------------------------


def test_p01_embedder_failover_and_cooldown():
    clock_now = [100.0]
    primary_online = [False]
    fallback_online = [True]
    hit_log: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        hit_log.append(host)
        if host == "win-gpu.local":
            if not primary_online[0]:
                raise httpx.ConnectTimeout("primary GPU offline", request=request)
        if host == "nas-cpu.local":
            if not fallback_online[0]:
                raise httpx.ConnectError("fallback CPU offline", request=request)
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        data = [{"index": i, "embedding": _deterministic_vec(t, dim=16)} for i, t in enumerate(inputs)]
        return httpx.Response(200, json={"object": "list", "data": data, "model": body["model"]})

    provider = OpenAICompatFailoverProvider(
        endpoints=["http://win-gpu.local:8089/v1", "http://nas-cpu.local:8089/v1"],
        model_name="Qwen3-Embedding-0.6B-Q8_0",
        connect_timeout_ms=300.0,
        cooldown_s=30.0,
        transport=httpx.MockTransport(handler),
        clock=lambda: clock_now[0],
    )

    # Call 1: primary down -> fails over to NAS CPU seamlessly in the same call
    v1 = provider.embed_query("local voice synthesis pipeline")
    assert v1.shape == (16,)
    assert hit_log == ["win-gpu.local", "nas-cpu.local"]
    st1 = provider.status()
    assert st1["embed_status"] == "ready"
    assert "nas-cpu.local" in st1["active_endpoint"]
    assert st1["endpoints"][0]["state"] == "cooldown"
    assert st1["endpoints"][0]["cooldown_remaining_s"] == pytest.approx(30.0, abs=0.2)

    # Call 2 within cooldown (t=110s): skips cooling primary completely, hits NAS directly
    hit_log.clear()
    clock_now[0] = 110.0
    docs = provider.embed_documents(["doc one", "doc two"])
    assert len(docs) == 2
    assert hit_log == ["nas-cpu.local"]

    # Call 3 after cooldown expires (t=131s) and primary wakes up: auto-recovers back to Win GPU
    hit_log.clear()
    primary_online[0] = True
    clock_now[0] = 131.0
    v3 = provider.embed_query("recover to GPU")
    assert v3.shape == (16,)
    assert hit_log == ["win-gpu.local"]
    st3 = provider.status()
    assert "win-gpu.local" in st3["active_endpoint"]
    assert st3["endpoints"][0]["state"] == "up"

    # Total outage raises clean error and marks degraded_fts_only
    primary_online[0] = False
    fallback_online[0] = False
    clock_now[0] = 200.0
    with pytest.raises(RuntimeError, match="All embedding endpoints failed"):
        provider.embed_query("nobody home")
    assert provider.status()["embed_status"] == "degraded_fts_only"


def test_p01_embedder_asymmetric_prefixes_and_parity():
    captured_inputs: List[str] = []

    def handler_a(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        captured_inputs.extend(inputs)
        data = [{"index": i, "embedding": _deterministic_vec(t, dim=24)} for i, t in enumerate(inputs)]
        return httpx.Response(200, json={"data": data})

    def handler_b_same(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        data = []
        for i, t in enumerate(inputs):
            base = np.asarray(_deterministic_vec(t, dim=24), dtype=np.float32)
            # Tiny FP16/CPU rounding jitter (< 1e-3) must still pass cosine > 0.999
            jittered = base + np.full_like(base, 1e-4)
            jittered /= float(np.linalg.norm(jittered))
            data.append({"index": i, "embedding": jittered.tolist()})
        return httpx.Response(200, json={"data": data})

    def handler_b_divergent(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        data = [{"index": i, "embedding": _deterministic_vec("completely-different-" + t, dim=24)} for i, t in enumerate(inputs)]
        return httpx.Response(200, json={"data": data})

    qwen_prov = OpenAICompatFailoverProvider(
        endpoints=["http://win.local:8089/v1"],
        model_name="Qwen3-Embedding-0.6B-Q8_0",
        transport=httpx.MockTransport(handler_a),
    )
    qwen_prov.embed_query("为什么弃用 ElevenLabs")
    qwen_prov.embed_documents(["IndexTTS 2.5 本地推理"])
    assert captured_inputs[0].startswith("Instruct: ")
    assert "\nQuery: 为什么弃用 ElevenLabs" in captured_inputs[0]
    assert captured_inputs[1] == "IndexTTS 2.5 本地推理"

    e5_prof = resolve_model_profile("intfloat/multilingual-e5-small")
    assert e5_prof.format_query("hello") == "query: hello"
    assert e5_prof.format_document("world") == "passage: world"
    assert e5_prof.cosine_floor == pytest.approx(0.70)

    parity_ok = verify_endpoint_parity(
        "http://win.local:8089/v1",
        "http://nas.local:8089/v1",
        "Qwen3-Embedding-0.6B-Q8_0",
        min_cosine=0.999,
        transport_primary=httpx.MockTransport(handler_a),
        transport_fallback=httpx.MockTransport(handler_b_same),
    )
    assert parity_ok["ok"] is True
    assert parity_ok["dim_match"] is True
    assert parity_ok["min_cosine"] >= 0.999

    parity_fail = verify_endpoint_parity(
        "http://win.local:8089/v1",
        "http://nas.local:8089/v1",
        "Qwen3-Embedding-0.6B-Q8_0",
        min_cosine=0.999,
        transport_primary=httpx.MockTransport(handler_a),
        transport_fallback=httpx.MockTransport(handler_b_divergent),
    )
    assert parity_fail["ok"] is False
    assert parity_fail["min_cosine"] < 0.999


def test_p01_vector_persistence_and_model_switch(tmp_path: Path):
    repo_dir = tmp_path / "repo"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    _init_temp_git_repo(repo_dir)

    (repo_dir / "wiki/decisions/audio-stack.md").write_text(
        "---\ntitle: Audio Stack\nstatus: validated\nscope: global\ntrust: user_verified\nvolatility: evolving\n---\n\n"
        "## Overview\nLocal TTS architecture.\n\n## Rejected Options\nDropped ElevenLabs due to API cost.\n",
        encoding="utf-8",
    )
    (repo_dir / "wiki/projects/nas-portal.md").write_text(
        "---\ntitle: NasPortal\nstatus: active\nscope: global\ntrust: user_verified\nvolatility: evolving\n---\n\n"
        "## Summary\nPrivate HTTPS gateway via Tailscale.\n",
        encoding="utf-8",
    )

    # Check float16 pack/unpack fidelity
    sample_vec = np.asarray(_deterministic_vec("fidelity check alpha beta", dim=64), dtype=np.float32)
    packed = _pack_f16_vec(sample_vec)
    unpacked = _unpack_f16_vec(packed, 64)
    assert unpacked is not None
    assert float(np.dot(sample_vec, unpacked)) > 0.999

    # First build computes and persists vectors to SQLite
    prov1 = CountingProvider(model_name="Qwen3-Embedding-0.6B-Q8_0", dim=32)
    idx1 = MemoryIndex(repo_dir, index_dir, models_dir, "Qwen3-Embedding-0.6B-Q8_0", embed_provider=prov1)
    assert idx1.last_embed_stats["recomputed"] == 2
    assert len(prov1.doc_calls) > 0

    with sqlite3.connect(index_dir / "memory.sqlite3") as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM chunk_embeddings WHERE tier='card' AND model_name=?",
            ("Qwen3-Embedding-0.6B-Q8_0",),
        ).fetchone()[0]
    assert cnt >= 4

    # Simulated container restart: brand-new MemoryIndex reuses 100% from SQLite with ZERO provider calls
    prov2 = CountingProvider(model_name="Qwen3-Embedding-0.6B-Q8_0", dim=32)
    idx2 = MemoryIndex(repo_dir, index_dir, models_dir, "Qwen3-Embedding-0.6B-Q8_0", embed_provider=prov2)
    assert len(prov2.doc_calls) == 0
    assert idx2.last_embed_stats["recomputed"] == 0
    assert idx2.last_embed_stats["reused"] == 2
    assert idx2.last_embed_stats["chunks_loaded_from_db"] >= 4

    # Model upgrade automatically invalidates old model partition and recomputes cleanly
    prov3 = CountingProvider(model_name="BAAI/bge-m3", dim=48)
    idx3 = MemoryIndex(repo_dir, index_dir, models_dir, "BAAI/bge-m3", embed_provider=prov3)
    assert idx3.last_embed_stats["recomputed"] == 2
    assert len(prov3.doc_calls) >= 4
    with sqlite3.connect(index_dir / "memory.sqlite3") as conn:
        models_in_db = {
            row[0] for row in conn.execute("SELECT DISTINCT model_name FROM chunk_embeddings WHERE tier='card'").fetchall()
        }
    assert models_in_db == {"BAAI/bge-m3"}


def test_p01_section_level_recall_and_antidrift_fusion(tmp_path: Path):
    repo_dir = tmp_path / "repo"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    _init_temp_git_repo(repo_dir)

    long_lead = " ".join(["General architecture overview padding sentence."] * 25)
    (repo_dir / "wiki/decisions/tts-choice.md").write_text(
        "---\ntitle: Voice Synthesis Architecture\nstatus: validated\nscope: global\ntrust: user_verified\nvolatility: evolving\n---\n\n"
        f"## Intro\n{long_lead}\n\n"
        "## Hardware Topology\nRuns over LAN lease manager.\n\n"
        "## Rejected Alternatives\nWe explicitly rejected ElevenLabs because of recurring cloud billing and switched to local IndexTTS 2.5 with 22050Hz fix.\n",
        encoding="utf-8",
    )
    (repo_dir / "wiki/concepts/unrelated-cooking.md").write_text(
        "---\ntitle: Pasta Recipe\nstatus: exploring\nscope: global\ntrust: self_conversation\nvolatility: timeless\n---\n\n"
        "## Ingredients\nBoil salted water and add basil.\n",
        encoding="utf-8",
    )

    # High-floor anisotropic E5 model: unrelated doc has raw cosine=0.70 (must calibrate to 0.0, NO false positive!)
    # Relevant deep section has raw cosine=0.90 (calibrates high -> must return Section 3 verbatim!)
    e5_prov = FixedMapProvider(
        model_name="intfloat/multilingual-e5-small",
        mapping={
            "Rejected Alternatives": [0.90, 0.4359, 0.0, 0.0],
            "why reject elevenlabs": [1.0, 0.0, 0.0, 0.0],
            "Pasta Recipe": [0.70, 0.7141, 0.0, 0.0],
        },
        default_vec=[0.68, 0.7332, 0.0, 0.0],
    )
    idx = MemoryIndex(repo_dir, index_dir, models_dir, "intfloat/multilingual-e5-small", embed_provider=e5_prov)

    res = idx.recall("why reject elevenlabs", top_k=5, min_score=0.45, force=True, include_raw="never")
    slugs = [it["slug"] for it in res["items"]]
    assert "tts-choice" in slugs
    assert "unrelated-cooking" not in slugs  # cosine 0.70 <= e5 floor 0.70 -> calibrated 0.0!

    hit = res["items"][0]
    assert hit["matched_heading"] == "Rejected Alternatives"
    assert "22050Hz fix" in hit["matched_section"]
    assert "22050Hz fix" in res["formatted_hint"]
    assert "[Rejected Alternatives]" in res["formatted_hint"]


# ---------------------------------------------------------------------------
# P02 Tests: L3 Cold-Tier, Sovereign Recall, Wikilink Guard, Pi Auth, Parity CLI
# ---------------------------------------------------------------------------


def test_p02_l3_ingest_and_archive(v40_env):
    client = v40_env["client"]
    server = v40_env["server"]
    repo_dir = v40_env["repo_dir"]
    inbox_dir = v40_env["inbox_dir"]

    prov = CountingProvider(model_name="Qwen3-Embedding-0.6B-Q8_0", dim=32)
    server.index.embedder = prov
    server.index.embed_provider = prov
    server.index.embed_status = "ready"

    # Long assistant output (>1600 chars) whose critical fact sits near the end (previously lost by [:280] truncation!)
    padding = "Routine diagnostic step verified network interface and port bindings. " * 22
    tail_fact = "Root cause was winnat port pool collision; fixed via netsh dynamicport start=49152 EXACT_FIX_TOKEN_K99."
    long_asst = f"{padding}\nFinal conclusion: {tail_fact}"
    assert len(long_asst) > 1500

    # Verify Turn-Pair contextual chunker preserves header on every sub-chunk without chopping tail
    chunks = chunk_raw_turn(
        {
            "received_at": "2026-12-12T15:30:00+08:00",
            "harness": "agy",
            "workspace": "D:\\projects\\DreamWiki",
            "session_id": "sess-daytime-1",
            "user_input": "Why did OpenPencil fail with EACCES on port 7600?",
            "assistant_output": long_asst,
        },
        source_tier="raw_pending",
    )
    assert len(chunks) >= 2
    assert all("[2026-12-12 | agy | DreamWiki]" in ch["content"] for ch in chunks)
    assert any("EXACT_FIX_TOKEN_K99" in ch["content"] for ch in chunks)

    # Real-time POST /ingest -> immediately recallable BEFORE Dream runs (zero daytime amnesia!)
    ing = client.post(
        "/ingest",
        json={
            "harness": "agy",
            "session_id": "sess-daytime-1",
            "workspace": "D:\\projects\\DreamWiki",
            "user_input": "Why did OpenPencil fail with EACCES on port 7600?",
            "assistant_output": long_asst,
        },
    )
    assert ing.status_code == 202
    ing_data = ing.json()
    assert ing_data["queued"] is True
    assert ing_data["l3"]["indexed"] >= 2
    assert ing_data["l3"]["embedded"] >= 2

    rec = client.post(
        "/recall",
        json={"query": "EXACT_FIX_TOKEN_K99 winnat port 7600", "top_k": 5, "min_score": 0.40, "force": True},
    )
    assert rec.status_code == 200
    rec_data = rec.json()
    assert rec_data["l3_fallback_used"] is True
    assert any("EXACT_FIX_TOKEN_K99" in r["content"] for r in rec_data["raw_items"])
    assert "[L3 · Recent Unconsolidated" in rec_data["formatted_hint"]

    # Simulate Dream archiving the SAME turn into BOTH raw/YYYY-MM/YYYY-MM-DD.jsonl AND inbox/archive/*.json
    pending_files = list((inbox_dir / "pending").glob("*.json"))
    assert len(pending_files) == 1
    archived_payload = json.loads(pending_files[0].read_text(encoding="utf-8"))
    raw_dir = repo_dir / "raw" / "2026-12"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "2026-12-12.jsonl").write_text(json.dumps(archived_payload, ensure_ascii=False) + "\n", encoding="utf-8")
    (inbox_dir / "archive" / pending_files[0].name).write_text(
        json.dumps(archived_payload, ensure_ascii=False), encoding="utf-8"
    )
    pending_files[0].unlink()

    before_doc_calls = len(prov.doc_calls)
    reidx = server.index.rebuild(with_embeddings=True)
    # Deduplicated: turn appears ONCE as raw_archive, and persisted vectors were REUSED with 0 extra embedding calls!
    assert reidx["raw_chunks_total"] == len(chunks)
    assert reidx["raw_chunks_recomputed"] == 0
    assert reidx["raw_chunks_reused"] == len(chunks)
    assert len(prov.doc_calls) == before_doc_calls


def test_p02_sovereign_recall_and_mcp(v40_env):
    client = v40_env["client"]
    server = v40_env["server"]
    repo_dir = v40_env["repo_dir"]

    # Seed an authoritative L1 card about TTS decision AND an old archived raw turn about a retired service
    (repo_dir / "wiki/decisions/tts-local.md").write_text(
        "---\ntitle: Local IndexTTS Decision\nstatus: validated\nscope: global\ntrust: user_verified\nvolatility: evolving\nverified_at: 2026-12-12\n---\n\n"
        "## Decision\nWe permanently switched to local IndexTTS 2.5 via Vesta GPU lease and retired cloud TTS.\n",
        encoding="utf-8",
    )
    raw_dir = repo_dir / "raw" / "2026-09"
    raw_dir.mkdir(parents=True, exist_ok=True)
    old_turns = [
        {
            "received_at": "2026-09-10T10:00:00",
            "harness": "pi",
            "workspace": "D:\\projects\\VoiceLab",
            "session_id": "old-tts",
            "user_input": "What TTS engine are we testing for Local IndexTTS Decision?",
            "assistant_output": "Back in September we tried legacy CloudSynth99 before moving to Local IndexTTS Decision.",
        },
        {
            "received_at": "2026-10-05T14:20:00",
            "harness": "codex",
            "workspace": "D:\\projects\\RouterLab",
            "session_id": "old-router",
            "user_input": "What was the exact VLAN trunk ID on the basement switch?",
            "assistant_output": "The basement MikroTik switch uses VLAN_TRUNK_4072 with MTU 9000.",
        },
    ]
    (raw_dir / "2026-09-10.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in old_turns) + "\n",
        encoding="utf-8",
    )

    prov = FixedMapProvider(
        model_name="Qwen3-Embedding-0.6B-Q8_0",
        mapping={
            "Local IndexTTS Decision": [1.0, 0.0, 0.0, 0.0],
            "VLAN_TRUNK_4072": [0.0, 1.0, 0.0, 0.0],
            "basement switch VLAN": [0.0, 1.0, 0.0, 0.0],
        },
        default_vec=[0.0, 0.0, 1.0, 0.0],
    )
    server.index.embedder = prov
    server.index.embed_provider = prov
    server.index.embed_status = "ready"
    server.index.rebuild(with_embeddings=True)

    # 1. Sovereign L1 Precedence: authoritative L1 card matches strongly -> historical raw_archive MUST NOT intrude in auto mode!
    rec_l1 = client.post(
        "/recall",
        json={"query": "Local IndexTTS Decision", "top_k": 5, "min_score": 0.45, "force": True, "include_raw": "auto"},
    )
    assert rec_l1.status_code == 200
    d_l1 = rec_l1.json()
    assert d_l1["items"][0]["slug"] == "tts-local"
    assert d_l1["raw_items"] == []
    assert d_l1["diagnostics"]["l3_trigger_reason"] == "suppressed_by_l1_sovereignty"
    assert "CloudSynth99" not in d_l1["formatted_hint"]

    # 2. Conditional Historical Fallback: query detail absent from L1 cards -> L3 raw_archive rescues it with boundary disclaimer!
    rec_fb = client.post(
        "/recall",
        json={"query": "basement switch VLAN_TRUNK_4072", "top_k": 5, "min_score": 0.45, "force": True, "include_raw": "auto"},
    )
    assert rec_fb.status_code == 200
    d_fb = rec_fb.json()
    assert d_fb["l3_fallback_used"] is True
    assert len(d_fb["raw_items"]) == 1
    assert "VLAN_TRUNK_4072" in d_fb["raw_items"][0]["content"]
    assert "若与上层正式卡片冲突，以上层卡片为准" in d_fb["formatted_hint"]

    # 3. include_raw="never" strictly blocks all L3 fallback
    rec_never = client.post(
        "/recall",
        json={"query": "basement switch VLAN_TRUNK_4072", "top_k": 5, "min_score": 0.45, "force": True, "include_raw": "never"},
    )
    assert rec_never.json()["raw_items"] == []

    # 4. Explicit POST /raw/search with workspace & date filter
    raw_http = client.post(
        "/raw/search",
        json={
            "query": "VLAN_TRUNK_4072",
            "workspace": "RouterLab",
            "date_from": "2026-10-01",
            "date_to": "2026-10-31",
            "tier": "raw_archive",
        },
    )
    assert raw_http.status_code == 200
    assert raw_http.json()["count"] == 1
    assert "VLAN_TRUNK_4072" in raw_http.json()["items"][0]["content"]

    # 5. MCP tools/list exposes >= 11 tools including memory_search_raw, and tools/call works
    mcp_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tool_names = [t["name"] for t in mcp_list.json()["result"]["tools"]]
    assert len(tool_names) >= 11
    assert "memory_search_raw" in tool_names

    mcp_call = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "memory_search_raw", "arguments": {"query": "CloudSynth99", "workspace": "VoiceLab"}},
        },
    )
    assert mcp_call.status_code == 200
    payload = json.loads(mcp_call.json()["result"]["content"][0]["text"])
    assert payload["count"] == 1
    assert "CloudSynth99" in payload["items"][0]["content"]

    # 6. GET /health reports current VERSION + embedding & L3 telemetry, and UI root renders major.minor
    health = client.get("/health").json()
    assert health["version"] == v40_env["server"].VERSION
    assert health["embed_provider"] == "fixed_map"
    assert health["l3_raw_enabled"] is True
    assert health["l3_raw_chunks"] >= 2
    major_minor = ".".join(v40_env["server"].VERSION.split(".")[:2])
    assert f"v{major_minor}" in client.get("/").text


def test_p02_wikilink_and_pi_auth(v40_env):
    server = v40_env["server"]
    repo_dir = v40_env["repo_dir"]
    inbox_dir = v40_env["inbox_dir"]

    # Seed one existing card
    (repo_dir / "wiki/concepts/existing-anchor.md").write_text(
        "---\ntitle: Existing Anchor\nstatus: active\nscope: global\ntrust: user_verified\nvolatility: timeless\n---\n\n"
        "## Core\nStable anchor card.\n",
        encoding="utf-8",
    )
    server.index.rebuild(with_embeddings=False)

    # Enqueue one pending turn for Dream
    (inbox_dir / "pending" / "001-turn.json").write_text(
        json.dumps(
            {
                "harness": "agy",
                "session_id": "s1",
                "workspace": "D:\\projects\\DreamWiki",
                "received_at": "2026-12-12T12:00:00",
                "user_input": "Let us link new architecture cards cleanly.",
                "assistant_output": "Creating two linked cards without phantom targets.",
            }
        ),
        encoding="utf-8",
    )

    def mock_llm_caller(stage, model, system_prompt, user_prompt, max_tokens, reasoning_effort):
        if stage == "triage":
            return {
                "parsed": {
                    "worth_recording": True,
                    "skip_reason": "",
                    "existing_cards_to_load": ["existing-anchor"],
                    "planned_topics": ["alpha-card", "beta-sibling"],
                },
                "raw_response": "{}",
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                "latency_ms": 1.0,
            }
        return {
            "parsed": {
                "summary": "Create alpha and beta with phantom link stress test",
                "card_operations": [
                    {
                        "action": "upsert",
                        "category": "concepts",
                        "slug": "alpha-card",
                        "title": "Alpha Card",
                        "status": "exploring",
                        "scope": "global",
                        "trust": "self_conversation",
                        "volatility": "evolving",
                        "tags": ["arch"],
                        "related": ["existing-anchor", "beta-sibling", "phantom-ghost"],
                        "relations": [
                            {"to": "existing-anchor", "type": "depends_on"},
                            {"to": "beta-sibling", "type": "inspires"},
                            {"to": "hallucinated-node", "type": "relates_to"},
                        ],
                        "content": (
                            "## Design\nBuilds on [[existing-anchor]] and pairs with [[beta-sibling]].\n"
                            "Avoids [[phantom-ghost]] and [[ghost-alias|Ghost Display]].\n"
                            "Inline code example stays intact: `[[example-syntax]]`.\n"
                            "```md\n[[fenced-code-example]]\n```"
                        ),
                    },
                    {
                        "action": "upsert",
                        "category": "concepts",
                        "slug": "beta-sibling",
                        "title": "Beta Sibling",
                        "status": "exploring",
                        "scope": "global",
                        "trust": "self_conversation",
                        "volatility": "evolving",
                        "tags": ["arch"],
                        "related": ["alpha-card"],
                        "relations": [{"to": "alpha-card", "type": "implements"}],
                        "content": "## Sibling\nValid sibling target created in the same Dream batch.\n",
                    },
                ],
                "episode": {"create": False},
                "updated_index_md": None,
            },
            "raw_response": "{}",
            "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40},
            "latency_ms": 2.0,
        }

    worker = v40_env["dream_worker"].DreamWorker(
        repo_dir=repo_dir,
        inbox_dir=inbox_dir,
        index_dir=v40_env["index_dir"],
        index=server.index,
        git_sync_fn=lambda msg: {"committed": False, "commit": "mock"},
        quarantine=server.quarantine,
        git_lock=server.GIT_LOCK,
        cfg_overrides={"llm_caller": mock_llm_caller, "archive_raw_to_git": True},
    )
    res = worker.run_dream(dry_run=False, as_of_date=datetime.date(2026, 12, 12))
    assert res["status"] == "ok"

    alpha = server.index.get_card("alpha-card")
    assert alpha is not None
    assert set(alpha["links"]) == {"existing-anchor", "beta-sibling"}
    rel_targets = {r["to"] for r in alpha["relations"]}
    assert rel_targets == {"existing-anchor", "beta-sibling"}
    assert "[[phantom-ghost]]" not in alpha["body"]
    assert "[[ghost-alias|Ghost Display]]" not in alpha["body"]
    assert "Ghost Display" in alpha["body"]
    assert "`[[example-syntax]]`" in alpha["body"]
    assert "[[fenced-code-example]]" in alpha["body"]

    pruned_warnings = [w for w in res["warnings"] if w.startswith("pruned_broken_wikilink:")]
    assert any("phantom-ghost" in w for w in pruned_warnings)
    assert any("hallucinated-node" in w for w in pruned_warnings)

    # Verify client/pi/memory-hub.ts Bearer Token parity contract
    pi_ts = (REPO_ROOT / "client" / "pi" / "memory-hub.ts").read_text(encoding="utf-8")
    assert "MEMORY_API_TOKEN" in pi_ts
    assert "parsed.token" in pi_ts
    assert "Authorization" in pi_ts
    assert "`Bearer ${CLIENT_CFG.token}`" in pi_ts


def test_p02_parity_script_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    script_dir = str(REPO_ROOT / "client" / "embed-win")
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import verify_embed_parity as cli_mod

    monkeypatch.setattr(
        cli_mod,
        "run_parity_check",
        lambda **kwargs: {
            "ok": True,
            "model": kwargs["model_name"],
            "primary_endpoint": kwargs["primary_url"],
            "fallback_endpoint": kwargs["fallback_url"],
            "dim_primary": 1024,
            "dim_fallback": 1024,
            "dim_match": True,
            "threshold": kwargs["min_cosine"],
            "min_cosine": 0.99985,
            "mean_cosine": 0.99992,
            "primary_batch_ms": 6.4,
            "fallback_batch_ms": 240.1,
            "results": [{"kind": "document", "index": 0, "cosine": 0.99985, "passed": True, "preview": "probe"}],
        },
    )
    rc_ok = cli_mod.main(
        ["--primary", "http://127.0.0.1:8790/v1", "--fallback", "http://192.168.1.100:8790/v1", "--json"]
    )
    assert rc_ok == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ok"] is True
    assert parsed["min_cosine"] >= 0.999

    monkeypatch.setattr(
        cli_mod,
        "run_parity_check",
        lambda **kwargs: {
            "ok": False,
            "model": kwargs["model_name"],
            "primary_endpoint": kwargs["primary_url"],
            "fallback_endpoint": kwargs["fallback_url"],
            "dim_primary": 1024,
            "dim_fallback": 384,
            "dim_match": False,
            "threshold": kwargs["min_cosine"],
            "min_cosine": 0.0,
            "mean_cosine": 0.0,
            "primary_batch_ms": 6.0,
            "fallback_batch_ms": 120.0,
            "results": [],
        },
    )
    rc_fail = cli_mod.main(
        ["--primary", "http://127.0.0.1:8790/v1", "--fallback", "http://192.168.1.100:8790/v1"]
    )
    assert rc_fail == 1
