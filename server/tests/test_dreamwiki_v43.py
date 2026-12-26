"""Offline regression suite for DreamWiki v4.3.0 (Iteration 007 — P01 & P02).

Covers:
- P01 (R1–R4):
  - Deterministic voice clause packing (>55 chars -> 2-4 clauses, <=55 skipped) & single batch embed_queries()
  - Query-side colloquial stopword filtering & tail-topic Clause-MaxSim recovery (step 276 pattern)
  - High ([MemPtr]) vs Weak ([MemPtr?]) tiered confidence gate, L1 slot protection, <=2 slots / <=320 chars
  - Idempotent SQLite migration of legacy v4.2 recall_events & tiered CTR telemetry + audit_brain_cycle.py
- P02 (R5–R8):
  - Zero-LLM heuristic session digest + strict subagent filtering
  - Per-session debounced SessionDigester merging bursts into 1 mock Helium Low call + fail-open fallback
  - L2.5 session_digests participating in /recall with same-session dedup against raw_pending & exclude_session_id
  - Upgraded 72h Pulse with recent_pulse_cursor & /pulse-delta + /recall(pulse_since)
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parents[1]
CLIENT_DIR = Path(__file__).resolve().parents[2] / "client"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from embeddings import (  # noqa: E402
    EmbeddingProvider,
    OpenAICompatFailoverProvider,
)


class CountingBilingualProvider(EmbeddingProvider):
    """Deterministic bilingual character-ngram + token provider that counts batch embed calls."""

    provider_kind = "counting_bilingual_v43"

    def __init__(self, model_name: str = "Qwen3-Embedding-0.6B-Q8_0", dim: int = 128) -> None:
        super().__init__(model_name=model_name)
        self.dim = dim
        self.embed_status = "ready"
        self.embed_error = ""
        self.embed_query_calls: List[str] = []
        self.embed_queries_batches: List[List[str]] = []

    def is_ready(self) -> bool:
        return True

    def _vec(self, text: str) -> np.ndarray:
        from indexer import tokenize_bilingual

        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize_bilingual(text or "").split()
        for tok in toks:
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:2], "little") % self.dim
            sign = 1.0 if (h[2] & 1) == 0 else -1.0
            weight = 2.0 if (tok.isascii() and len(tok) >= 2) else 1.0
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            vec[0] = 1.0
            norm = 1.0
        return vec / norm

    def embed_query(self, text: str) -> np.ndarray:
        self.embed_query_calls.append(text)
        return self._vec(text)

    def embed_queries(self, texts: Sequence[str]) -> List[np.ndarray]:
        batch = list(texts)
        self.embed_queries_batches.append(batch)
        return [self._vec(t) for t in batch]

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        return [self._vec(t) for t in texts]


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("wiki/profile", "wiki/ideas", "wiki/concepts", "wiki/projects", "wiki/decisions", "episodes", "raw"):
        (repo_dir / sub).mkdir(parents=True, exist_ok=True)
    (repo_dir / "index.md").write_text(
        "# Memory Index\n\n> 当前覆盖 2 张卡片。\n\n## Core\n\n"
        "- [[colab-gpu-cluster]] — Colab G4 算力节点配置\n"
        "- [[tailscale-ingress]] — Tailscale 私有网关\n",
        encoding="utf-8",
    )
    (repo_dir / "log.md").write_text("# Memory Log\n", encoding="utf-8")
    (repo_dir / "SCHEMA.md").write_text("# Schema\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.local"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)


def _write_card(
    repo_dir: Path,
    category: str,
    slug: str,
    title: str,
    body: str,
    *,
    tags: Optional[List[str]] = None,
    updated: str = "2026-12-20",
    verified_at: str = "2026-12-20",
) -> Path:
    from indexer import render_markdown_card

    meta: Dict[str, Any] = {
        "title": title,
        "status": "active",
        "scope": "global",
        "trust": "self_conversation",
        "volatility": "evolving",
        "verified_at": verified_at,
        "updated": updated,
        "valid_from": updated,
        "superseded_by": None,
        "tags": tags or [category],
        "related": [],
    }
    p = repo_dir / "wiki" / category / f"{slug}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown_card(meta, body), encoding="utf-8", newline="\n")
    return p


@pytest.fixture()
def v43_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo_dir = tmp_path / "repo"
    index_dir = tmp_path / "index"
    inbox_dir = tmp_path / "inbox"
    models_dir = tmp_path / "models"
    _init_temp_git_repo(repo_dir)

    monkeypatch.setenv("MEMORY_REPO_DIR", str(repo_dir))
    monkeypatch.setenv("MEMORY_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("MEMORY_INBOX_DIR", str(inbox_dir))
    monkeypatch.setenv("MEMORY_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MEMORY_API_TOKEN", "")
    monkeypatch.setenv("EMBED_ENDPOINTS", "")
    monkeypatch.setenv("EMBED_MODEL", "Qwen3-Embedding-0.6B-Q8_0")
    monkeypatch.setenv("MEMORY_RECALL_FORMAT", "pointer")
    monkeypatch.setenv("RECALL_WEAK_HINT_ENABLED", "true")
    monkeypatch.setenv("RECALL_CLAUSE_MAX_COUNT", "4")
    monkeypatch.setenv("RECALL_L1_MIN_CAL_VEC", "0.0")
    monkeypatch.setenv("RECALL_POINTER_INCLUDE_RAW", "auto")
    monkeypatch.setenv("DIGEST_MAX_CHARS", "45")
    monkeypatch.setenv("DIGEST_ENABLED", "true")
    monkeypatch.setenv("DREAM_API_KEY", "")

    import indexer as indexer_mod
    import server as server_mod

    importlib.reload(indexer_mod)
    importlib.reload(server_mod)

    provider = CountingBilingualProvider()
    server_mod.index.embed_provider = provider
    server_mod.index.embedder = provider
    server_mod.index.embed_status = "ready"
    server_mod.index.rebuild(with_embeddings=True, force_full_embeddings=True)

    return {
        "repo_dir": repo_dir,
        "index_dir": index_dir,
        "inbox_dir": inbox_dir,
        "indexer": indexer_mod,
        "server": server_mod,
        "provider": provider,
        "client": TestClient(server_mod.app),
    }


# ---------------- P01: V1 (R1) Voice Clause Packing & Single Batch Embed ----------------


def test_voice_clause_packing_and_single_batch_embed(v43_env: Dict[str, Any]) -> None:
    indexer = v43_env["indexer"]
    server = v43_env["server"]
    provider: CountingBilingualProvider = v43_env["provider"]
    repo_dir: Path = v43_env["repo_dir"]

    _write_card(
        repo_dir,
        "projects",
        "colab-gpu-cluster",
        "Colab G4 算力集群与 NAS 隧道方案",
        "# Colab G4\n\n使用 colab-operator CLI 在 NAS 上启动远程 Colab G4 GPU 会话并挂载权重目录。",
        tags=["colab", "g4", "nas", "gpu"],
    )
    server.index.rebuild(with_embeddings=True, force_full_embeddings=True)

    # 1. Short query (<= 55 chars) skips clause splitting completely
    short_q = "Colab G4 节点怎么在 NAS 上启动？"
    assert len(short_q) <= 55
    assert indexer.split_voice_clauses(short_q) == []

    provider.embed_queries_batches.clear()
    provider.embed_query_calls.clear()
    short_res = server.index.recall(short_q, top_k=3, min_score=0.45, force=True, recall_format="pointer")
    assert short_res["diagnostics"]["clauses_count"] == 0
    assert len(provider.embed_queries_batches) == 1
    assert len(provider.embed_queries_batches[0]) == 1
    assert provider.embed_query_calls == []

    # 2. Long spoken query (> 55 chars) splits into 2-4 clauses and sends ONE single batch embed call
    long_voice = (
        "我操！今天这破环境又抽风了，刚才折腾了半天这个那个就是不行，真的是气死人了！"
        "算了先不管它，昨天咱们测试视频合成的时候显存爆掉了，后来换了分段渲染。"
        "对了顺便帮我查一下那个 Colab G4 算力节点在 NAS 上怎么用 colab-operator 启动起来。"
    )
    clauses = indexer.split_voice_clauses(long_voice)
    assert 2 <= len(clauses) <= 4
    assert any("Colab G4" in c or "colab-operator" in c for c in clauses)
    assert all(c.strip() != "我操" for c in clauses)

    provider.embed_queries_batches.clear()
    provider.embed_query_calls.clear()
    long_res = server.index.recall(long_voice, top_k=3, min_score=0.45, force=True, recall_format="pointer")
    assert long_res["diagnostics"]["clauses_count"] == len(clauses)
    # Strictly ONE single batch embedding call for [full, *clauses], shared across L1/L2/L3
    assert len(provider.embed_queries_batches) == 1
    assert len(provider.embed_queries_batches[0]) == 1 + len(clauses)
    assert provider.embed_query_calls == []

    # 3. Verify OpenAICompatFailoverProvider.embed_queries executes ONE HTTP POST with all inputs
    http_calls: List[List[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        http_calls.append(inputs)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [1.0, float(idx + 1), 0.5, 0.25]}
                    for idx in range(len(inputs))
                ]
            },
        )

    failover = OpenAICompatFailoverProvider(
        endpoints=["http://127.0.0.1:8790/v1"],
        model_name="Qwen3-Embedding-0.6B-Q8_0",
        transport=httpx.MockTransport(handler),
    )
    vecs = failover.embed_queries([long_voice, *clauses])
    assert len(http_calls) == 1
    assert len(http_calls[0]) == 1 + len(clauses)
    assert len(vecs) == 1 + len(clauses)


# ---------------- P01: V2 (R2) Colloquial Stopwords & Tail-Topic Clause-MaxSim ----------------


def test_clause_maxsim_recovers_tail_topic_and_filters_stopwords(v43_env: Dict[str, Any]) -> None:
    indexer = v43_env["indexer"]
    server = v43_env["server"]
    repo_dir: Path = v43_env["repo_dir"]

    _write_card(
        repo_dir,
        "projects",
        "storyweave-subtitle-tracks",
        "StoryWeave 独立字幕轨与烧录方案",
        "# StoryWeave Subtitle Tracks\n\n采用独立字幕轨 SSOT 设计，支持 SRT 与 ASS 导入并在导出阶段烧录进视频。",
        tags=["storyweave", "subtitle", "srt", "ass"],
    )
    _write_card(
        repo_dir,
        "concepts",
        "unrelated-rant-trap",
        "日常情绪吐槽与闲聊记录",
        "# Rant\n\n今天这个那个然后就是怎么说呢折腾了半天烦死了其实反正搞不定。",
        tags=["rant"],
    )
    server.index.rebuild(with_embeddings=True, force_full_embeddings=True)

    # Query-side colloquial stopword filter drops spoken filler while preserving ASCII & real tokens
    noisy_front = (
        "我操他妈的这个那个然后就是怎么说呢今天刚才这里那里其实反正觉得好像应该可能"
        "折腾了半天烦死了气人搞不定东西事情问题地方时候大家咱们我们你们他们自己"
    )
    tail_topic = "对了顺便帮我查一下 StoryWeave 独立字幕轨 SSOT 支持 SRT 和 ASS 烧录的方案。"
    step276_like = f"{noisy_front}！{tail_topic}"

    filtered_toks = indexer._filter_fts_tokens(step276_like, max_tokens=40)
    assert "storyweave" in filtered_toks
    assert "srt" in filtered_toks
    assert "ass" in filtered_toks
    assert "他妈" not in filtered_toks
    assert "就是" not in filtered_toks

    # All-stopword fallback never returns empty list
    fallback_toks = indexer._filter_fts_tokens("这个那个然后就是", max_tokens=40)
    assert len(fallback_toks) >= 1

    # Recall via Clause-MaxSim must recover tail topic cleanly even when front half is long rant
    res = server.index.recall(
        step276_like,
        top_k=3,
        min_score=0.58,
        force=True,
        recall_format="pointer",
    )
    slugs = [it["slug"] for it in res["items"]]
    assert "storyweave-subtitle-tracks" in slugs
    hit = next(it for it in res["items"] if it["slug"] == "storyweave-subtitle-tracks")
    assert hit["match_source"] == "full" or hit["match_source"].startswith("clause:")
    assert hit["exact_ascii_hit"] is True


# ---------------- P01: V3 (R3) Tiered Confidence High vs Weak & Slot Budget ----------------


def test_tiered_confidence_high_vs_weak_slot_budget(
    v43_env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    server = v43_env["server"]
    idx = server.index

    # 1. Direct _classify_confidence_tier guardrail verification
    # Full >= min_score -> high
    assert (
        idx._classify_confidence_tier(
            score=0.64, min_score=0.62, match_source="full", cal_vec=0.40, has_vec=True
        )
        == "high"
    )
    # Clause >= 0.65 AND cal_vec >= 0.43 -> high
    assert (
        idx._classify_confidence_tier(
            score=0.67, min_score=0.62, match_source="clause:2", cal_vec=0.48, has_vec=True
        )
        == "high"
    )
    # Clause >= 0.65 with low cal_vec=0.22 (no exact ASCII hit) -> dropped (blocks pure FTS profanity noise!)
    assert (
        idx._classify_confidence_tier(
            score=0.66,
            min_score=0.62,
            match_source="clause:1",
            cal_vec=0.22,
            has_vec=True,
            exact_ascii_hit=False,
        )
        == "drop"
    )
    # Gray zone: score in [0.58, 0.65) with cal_vec >= 0.35 -> weak
    assert (
        idx._classify_confidence_tier(
            score=0.60, min_score=0.62, match_source="clause:2", cal_vec=0.40, has_vec=True
        )
        == "weak"
    )
    # Weak disabled via env -> drop
    monkeypatch.setenv("RECALL_WEAK_HINT_ENABLED", "false")
    assert (
        idx._classify_confidence_tier(
            score=0.60, min_score=0.62, match_source="clause:2", cal_vec=0.40, has_vec=True
        )
        == "drop"
    )
    monkeypatch.setenv("RECALL_WEAK_HINT_ENABLED", "true")

    # 2. _format_pointer_hint slot budget:
    # Case A: 2 High items fill both slots -> ZERO Weak hints injected
    high_cards = [
        {"slug": "card-a", "title": "Card A", "tier": "L1_card", "score": 0.82, "confidence_tier": "high", "verified_at": "2026-12-20"},
        {"slug": "card-b", "title": "Card B", "tier": "L1_card", "score": 0.76, "confidence_tier": "high", "verified_at": "2026-12-20"},
        {"slug": "card-weak", "title": "Card Weak", "tier": "L1_card", "score": 0.60, "confidence_tier": "weak", "verified_at": "2026-12-20"},
    ]
    hint_full, sc_full, _ = idx._format_pointer_hint(high_cards, [], max_items=2, max_chars=320)
    assert len(sc_full) == 2
    assert "[MemPtr?]" not in hint_full
    assert len(hint_full) <= 320

    # Case B: 0 High items + 2 Weak items -> at most ONE Weak [MemPtr?] hint injected
    only_weak = [
        {"slug": "weak-1", "title": "Weak One", "tier": "L1_card", "score": 0.61, "confidence_tier": "weak", "verified_at": "2026-12-20"},
        {"slug": "weak-2", "title": "Weak Two", "tier": "L1_card", "score": 0.59, "confidence_tier": "weak", "verified_at": "2026-12-20"},
    ]
    hint_weak, sc_weak, _ = idx._format_pointer_hint(only_weak, [], max_items=2, max_chars=320)
    assert len(sc_weak) == 1
    assert sc_weak[0]["slug"] == "weak-1"
    assert hint_weak.startswith("[MemPtr?]")
    assert "weak" in hint_weak
    assert len(hint_weak) <= 320

    # Case C: 1 High + 2 Weak -> 1 [MemPtr] + 1 [MemPtr?] (<= 2 lines, <= 320 chars)
    mixed = [
        {"slug": "high-1", "title": "High One", "tier": "L1_card", "score": 0.78, "confidence_tier": "high", "verified_at": "2026-12-20"},
        {"slug": "weak-1", "title": "Weak One", "tier": "L1_card", "score": 0.60, "confidence_tier": "weak", "verified_at": "2026-12-20"},
        {"slug": "weak-2", "title": "Weak Two", "tier": "L1_card", "score": 0.59, "confidence_tier": "weak", "verified_at": "2026-12-20"},
    ]
    hint_mix, sc_mix, _ = idx._format_pointer_hint(mixed, [], max_items=2, max_chars=320)
    lines = [ln for ln in hint_mix.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert len(sc_mix) == 2
    assert lines[0].startswith("[MemPtr] ")
    assert lines[1].startswith("[MemPtr?] ")
    assert len(hint_mix) <= 320


# ---------------- P01: V4 (R4) Legacy SQLite Migration & Tiered CTR Telemetry ----------------


def test_recall_events_migration_and_tiered_telemetry(tmp_path: Path) -> None:
    import indexer as indexer_mod

    repo_dir = tmp_path / "repo"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    _init_temp_git_repo(repo_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    # Pre-create a legacy v4.2 SQLite DB without v4.3 columns
    db_path = index_dir / "memory.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE recall_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                recall_format TEXT NOT NULL,
                l1_hits INTEGER NOT NULL DEFAULT 0,
                l2_hits INTEGER NOT NULL DEFAULT 0,
                l3_hits INTEGER NOT NULL DEFAULT 0,
                skipped INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                surfaced_slugs_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE card_usage_stats (
                slug TEXT PRIMARY KEY,
                recall_hits INTEGER NOT NULL DEFAULT 0,
                pointer_hits INTEGER NOT NULL DEFAULT 0,
                read_hits INTEGER NOT NULL DEFAULT 0,
                last_recalled_at TEXT,
                last_read_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO recall_events (ts, recall_format, l1_hits, l2_hits, l3_hits, skipped, latency_ms, surfaced_slugs_json) "
            "VALUES ('2026-12-19T12:00:00+00:00', 'pointer', 1, 0, 0, 0, 18.0, '[\"old-card\"]')"
        )
        conn.commit()

    # Instantiating MemoryIndex must idempotently migrate legacy schema without error
    idx = indexer_mod.MemoryIndex(repo_dir, index_dir, models_dir, "Qwen3-Embedding-0.6B-Q8_0")
    with sqlite3.connect(db_path) as conn:
        re_cols = {r[1] for r in conn.execute("PRAGMA table_info(recall_events)").fetchall()}
        assert {"high_hits", "weak_hits", "clause_hits", "tier_buckets_json"}.issubset(re_cols)

    # Record High(full) and Weak(clause) exposures, then simulate a read ONLY on the High card
    idx.record_recall_telemetry(
        recall_format="pointer",
        items=[
            {
                "slug": "colab-gpu-cluster",
                "tier": "L1_card",
                "confidence_tier": "high",
                "match_source": "full",
                "cal_vec": 0.62,
                "has_vec": True,
            },
            {
                "slug": "tailscale-ingress",
                "tier": "L1_card",
                "confidence_tier": "weak",
                "match_source": "clause:2",
                "cal_vec": 0.39,
                "has_vec": True,
            },
        ],
        raw_items=[],
        latency_ms=22.5,
        skipped=False,
    )
    idx.record_card_read("colab-gpu-cluster")

    summary = idx.get_telemetry_summary(days=7)
    assert summary["recalls"]["total_high_hits"] == 1
    assert summary["recalls"]["total_weak_hits"] == 1
    assert summary["recalls"]["total_clause_hits"] == 1
    tc = summary["tiered_ctr"]
    assert tc["by_confidence"]["high"] == {"exposures": 1, "reads": 1, "ctr": 1.0}
    assert tc["by_confidence"]["weak"] == {"exposures": 1, "reads": 0, "ctr": 0.0}
    assert tc["by_source"]["full"] == {"exposures": 1, "reads": 1, "ctr": 1.0}
    assert tc["by_source"]["clause"] == {"exposures": 1, "reads": 0, "ctr": 0.0}
    assert tc["by_cal_vec"][">=0.55"]["reads"] == 1
    assert tc["by_cal_vec"]["0.35-0.43"]["exposures"] == 1

    # Verify client/audit_brain_cycle.py handles old v4.2 baseline (no tiered_ctr) + v4.3 current telemetry
    spec = importlib.util.spec_from_file_location("audit_brain_cycle_v43", CLIENT_DIR / "audit_brain_cycle.py")
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit_mod)

    legacy_baseline = {
        "schema_version": "dreamwiki.brain_baseline.v1",
        "captured_at": "2026-12-20T00:00:00+00:00",
        "label": "v42-day0",
        "telemetry": {"recalls": {"active": 5}, "card_stats": {"overall_ctr": 0.2, "pointer_ctr": 0.2}},
        "corpus": {},
    }
    report = audit_mod.compare_brain_cycles(legacy_baseline, summary, min_samples=1)
    assert report["tiered_ctr_summary"]["high_after"]["ctr"] == 1.0
    assert report["tiered_ctr_summary"]["weak_after"]["exposures"] == 1
    assert "Tiered Confidence & Clause CTR (v4.3)" in report["markdown"]
    assert "Weak [MemPtr?]" in report["markdown"]


# ---------------- P02: V1 (R5) Heuristic Digest & Subagent Filtering ----------------


def test_heuristic_digest_filters_subagent_and_extracts_entities(v43_env: Dict[str, Any]) -> None:
    from session_digester import build_heuristic_digest, is_subagent_turn

    server = v43_env["server"]
    client: TestClient = v43_env["client"]

    # 1. Subagent / empty user turns are strictly filtered out
    assert is_subagent_turn("", "Assistant completed subagent scan.") is True
    assert is_subagent_turn("   <ADDITIONAL_METADATA>ts</ADDITIONAL_METADATA>  ", "Done.") is True
    assert is_subagent_turn("# Browser Session Checkpoint\nURL: https://example.com", "Clicked.") is True
    assert is_subagent_turn("Run check", "Ok", metadata={"is_subagent": True}) is True
    assert build_heuristic_digest("", "Subagent report without user input.") == ""

    # Subagent ingest does NOT pollute session_digests or 72h Pulse
    sub_resp = client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "subagent-sess-999",
            "workspace": "D:\\projects\\DreamWiki",
            "user_input": "",
            "assistant_output": "Subagent finished checking 24 files and returned structured JSON report.",
        },
    )
    assert sub_resp.status_code == 202
    assert sub_resp.json()["digest"]["accepted"] is False
    assert server.index.get_session_digest("subagent-sess-999") is None

    # 2. Real human voice turn with typos extracts clean entities & conclusion from Assistant reply
    real_resp = client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "human-sess-001",
            "workspace": "D:\\projects\\DreamWiki",
            "user_input": "我操刚才那个可拉不节点怎么连不上啊帮我看看",
            "assistant_output": (
                "好的，已定位并修复 Colab-G4 节点在 NAS 上的 SSH 隧道端口冲突，"
                "现已恢复 colab-operator 正常连接。"
            ),
        },
    )
    assert real_resp.status_code == 202
    d_info = real_resp.json()["digest"]
    assert d_info["accepted"] is True
    assert d_info["source"] == "heuristic"
    assert len(d_info["digest"]) <= 45
    assert "Colab-G4" in d_info["digest"] or "NAS" in d_info["digest"]
    assert "我操" not in d_info["digest"]

    # 72h Pulse contains human-sess-001 clean digest and ZERO subagent-sess-999 leakage
    pulse = server.index.get_recent_pulse()
    assert "subagent-sess-999" not in pulse["formatted"]
    assert "human-se" in pulse["formatted"]


# ---------------- P02: V2 (R6) Debounced SessionDigester & Fail-Open ----------------


def test_session_digester_debounce_merges_burst_and_calls_triage_once(
    v43_env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from session_digester import SessionDigester

    server = v43_env["server"]
    client: TestClient = v43_env["client"]

    llm_calls: List[Dict[str, Any]] = []

    def fake_triage_llm(sys_p: str, usr_p: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        llm_calls.append({"sys": sys_p, "usr": usr_p, "model": cfg["triage_model"]})
        return {"digest": "DreamWiki v4.3 完成语音切块与 L2.5 摘要联调，全量单测通过"}

    monkeypatch.setenv("DREAM_TRIAGE_MODEL", "gemini-4-helium")
    monkeypatch.setenv("DREAM_TRIAGE_REASONING_EFFORT", "low")

    digester = SessionDigester(
        server.index,
        debounce_seconds=0.12,
        max_chars=45,
        enabled=True,
        llm_caller=fake_triage_llm,
    )
    monkeypatch.setattr(server, "session_digester", digester)

    try:
        # Burst 3 turns within 30ms -> hot-path /ingest returns 202 immediately with heuristic placeholder
        for i in range(1, 4):
            t0 = time.perf_counter()
            r = client.post(
                "/ingest",
                json={
                    "harness": "antigravity",
                    "session_id": "burst-sess-42",
                    "workspace": "D:\\projects\\DreamWiki",
                    "turn_key": f"turn-{i}",
                    "user_input": f"第 {i} 轮讨论 DreamWiki v4.3 语音召回和 L2.5 摘要防抖",
                    "assistant_output": f"已完成第 {i} 轮 DreamWiki v4.3 联调并验证关键路径。",
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            assert r.status_code == 202
            assert elapsed_ms < 2000
            assert r.json()["digest"]["accepted"] is True
            assert r.json()["digest"]["scheduled_llm"] is True

        # Before debounce expires, zero LLM calls yet
        assert len(llm_calls) == 0

        # Wait for debounce timer to fire once
        deadline = time.time() + 2.0
        while len(llm_calls) == 0 and time.time() < deadline:
            time.sleep(0.03)

        assert len(llm_calls) == 1
        assert llm_calls[0]["model"] == "gemini-4-helium"
        assert "[Turn 1]" in llm_calls[0]["usr"] and "[Turn 3]" in llm_calls[0]["usr"]

        # Stored digest upgraded to source="llm" and <= 45 chars
        stored = server.index.get_session_digest("burst-sess-42")
        assert stored is not None
        assert stored["source"] == "llm"
        assert stored["turn_count"] == 3
        assert len(stored["digest"]) <= 45
        assert "DreamWiki v4.3" in stored["digest"]

        # Fail-open verification: LLM error preserves existing heuristic digest without raising
        def failing_llm(sys_p: str, usr_p: str, cfg: Dict[str, Any]) -> str:
            raise RuntimeError("simulated upstream 503")

        fail_digester = SessionDigester(
            server.index,
            debounce_seconds=0.05,
            max_chars=45,
            enabled=True,
            llm_caller=failing_llm,
        )
        try:
            fail_digester.submit_turn(
                {
                    "session_id": "failopen-sess-7",
                    "workspace": "D:\\projects\\StoryWeave",
                    "harness": "antigravity",
                    "user_input": "帮我检查 StoryWeave 导出字幕轨问题",
                    "assistant_output": "已修复 StoryWeave ASS 字幕轨导出编码问题。",
                }
            )
            time.sleep(0.15)
            kept = server.index.get_session_digest("failopen-sess-7")
            assert kept is not None
            assert kept["source"] == "heuristic"
            assert "StoryWeave" in kept["digest"]
            assert fail_digester.llm_error_count == 1
        finally:
            fail_digester.shutdown()
    finally:
        digester.shutdown()


# ---------------- P02: V3 (R7) L2.5 Recall Dedup with raw_pending & exclude_session_id ----------------


def test_l25_digest_recall_dedupes_raw_pending_same_session(v43_env: Dict[str, Any]) -> None:
    server = v43_env["server"]
    idx = server.index

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    # Ingest a noisy voice raw_pending turn AND a clean L2.5 digest for the SAME session_id
    noisy_turn = {
        "id": "turn-voice-1",
        "received_at": now_iso,
        "harness": "antigravity",
        "session_id": "sess-nebula-88",
        "workspace": "D:\\projects\\CineMotion",
        "user_input": "这个那个然后刚才折腾半天那个电影运镜预演和流式渲染怎么搞来着",
        "assistant_output": "已把 CineMotion Blender 运镜脚本接入 StoryWeave 时间轴并完成连续性剪辑验证。",
    }
    idx.index_raw_turn(noisy_turn, source_tier="raw_pending", source_ref="inbox/pending/t1.json", with_embeddings=True)
    idx.upsert_session_digest(
        session_id="sess-nebula-88",
        digest="CineMotion Blender 运镜脚本已接入 StoryWeave 时间轴并通过连续性剪辑验证",
        workspace="D:\\projects\\CineMotion",
        harness="antigravity",
        turn_count=4,
        source="llm",
        updated_at=now_iso,
        with_embeddings=True,
    )

    # 1. From ANOTHER session, /recall hits L2.5 digest and deduplicates same-session raw_pending
    res_other = idx.recall(
        "CineMotion Blender 运镜脚本接入 StoryWeave 时间轴连续性剪辑",
        top_k=3,
        min_score=0.45,
        force=True,
        include_raw="auto",
        exclude_session_id="sess-other-99",
        recall_format="pointer",
    )
    same_sid_hits = [r for r in res_other["raw_items"] if r.get("session_id") == "sess-nebula-88"]
    assert len(same_sid_hits) == 1
    assert same_sid_hits[0]["tier"] == "l25_digest"
    assert "[L2.5 " in res_other["formatted_hint"]

    # 2. From the SAME session, exclude_session_id blocks BOTH L2.5 digest and L3 raw_pending (zero self-echo)
    res_self = idx.recall(
        "CineMotion Blender 运镜脚本接入 StoryWeave 时间轴连续性剪辑",
        top_k=3,
        min_score=0.45,
        force=True,
        include_raw="auto",
        exclude_session_id="sess-nebula-88",
        recall_format="pointer",
    )
    assert all(r.get("session_id") != "sess-nebula-88" for r in res_self["raw_items"])


# ---------------- P02: V3/V4 (R7/R8) Upgraded 72h Pulse & /pulse-delta + /recall(pulse_since) ----------------


def test_recent_pulse_and_pulse_delta_endpoint(v43_env: Dict[str, Any]) -> None:
    server = v43_env["server"]
    client: TestClient = v43_env["client"]
    idx = server.index

    t1 = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=30)).isoformat(timespec="seconds")
    t2 = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=5)).isoformat(timespec="seconds")

    idx.upsert_session_digest(
        session_id="sess-room-a",
        digest="VoicePilot v1.0.0 封板并完成热键总线压测",
        workspace="D:\\projects\\VoicePilot",
        harness="antigravity",
        turn_count=3,
        source="llm",
        updated_at=t1,
        with_embeddings=True,
    )

    # /l0-index?include_recent=true returns clean digest line AND recent_pulse_cursor == t1
    l0 = client.get("/l0-index?include_recent=true")
    assert l0.status_code == 200
    l0_data = l0.json()
    assert l0_data["recent_pulse_cursor"] == t1
    assert "VoicePilot v1.0.0" in l0_data["recent_pulse"]

    # Now Room B produces a newer digest at t2
    idx.upsert_session_digest(
        session_id="sess-room-b",
        digest="StoryWeave V3 拍板 Route C 并在 OpenPencil 落地 Studio 基线",
        workspace="D:\\projects\\StoryWeave",
        harness="antigravity",
        turn_count=5,
        source="llm",
        updated_at=t2,
        with_embeddings=True,
    )

    # Standalone GET /pulse-delta returns Room B's 1-line delta for Room A
    delta_resp = client.get("/pulse-delta", params={"since": t1, "exclude_session_id": "sess-room-a"})
    assert delta_resp.status_code == 200
    d_body = delta_resp.json()
    assert d_body["has_delta"] is True
    assert d_body["pulse_delta"].startswith("[Pulse Delta] ")
    assert "\n" not in d_body["pulse_delta"]
    assert "StoryWeave V3" in d_body["pulse_delta"]
    assert d_body["pulse_cursor"] == t2

    # Room B itself sees NO self-delta
    self_delta = client.get("/pulse-delta", params={"since": t1, "exclude_session_id": "sess-room-b"}).json()
    assert self_delta["has_delta"] is False
    assert self_delta["pulse_delta"] == ""

    # Piggybacked POST /recall with pulse_since returns 1-line pulse_delta + updated pulse_cursor (zero extra RTT)
    rec = client.post(
        "/recall",
        json={
            "query": "好的",  # even on quiet-gated short turn, pulse_delta still piggybacks!
            "session_id": "sess-room-a",
            "exclude_session_id": "sess-room-a",
            "pulse_since": t1,
        },
    ).json()
    assert rec["pulse_delta"].startswith("[Pulse Delta] ")
    assert "StoryWeave V3" in rec["pulse_delta"]
    assert rec["pulse_cursor"] == t2


# ---------------- Iteration 008 (P01): Safe Bootstrap, /client/* Whitelist & Version Fields ----------------


def test_bootstrap_empty_repo_and_skip_nonempty(v43_env: Dict[str, Any], tmp_path: Path) -> None:
    """R2: Empty directory bootstraps from wiki-template/ + initial git commit; non-empty dirs are never overwritten."""
    server = v43_env["server"]

    # 1. Completely empty directory (even with ext4 lost+found) bootstraps cleanly
    empty_repo = tmp_path / "fresh_empty_repo"
    empty_repo.mkdir()
    (empty_repo / "lost+found").mkdir()
    res = server.ensure_bootstrap_repo(repo_dir=empty_repo, auto_bootstrap=True)
    assert res["bootstrapped"] is True
    assert (empty_repo / "index.md").is_file()
    assert (empty_repo / "SCHEMA.md").is_file()
    assert (empty_repo / ".git").is_dir()
    assert (empty_repo / "wiki" / "concepts" / "always-on-agents.md").is_file()
    assert res.get("commit")

    # 2. Second call on now-populated repo strictly skips
    res_again = server.ensure_bootstrap_repo(repo_dir=empty_repo, auto_bootstrap=True)
    assert res_again["bootstrapped"] is False
    assert res_again["reason"] == "existing_markers"

    # 3. Arbitrary non-empty directory without .git or index.md is strictly protected
    custom_dir = tmp_path / "existing_user_dir"
    custom_dir.mkdir()
    sentinel = custom_dir / "notes.md"
    sentinel.write_text("# My private notes\n", encoding="utf-8")
    res_nonempty = server.ensure_bootstrap_repo(repo_dir=custom_dir, auto_bootstrap=True)
    assert res_nonempty["bootstrapped"] is False
    assert res_nonempty["reason"] == "non_empty_directory"
    assert not (custom_dir / "index.md").exists()
    assert sentinel.read_text(encoding="utf-8") == "# My private notes\n"

    # 4. Existing repo with index.md is never overwritten
    existing_repo = tmp_path / "existing_wiki"
    existing_repo.mkdir()
    (existing_repo / "index.md").write_text("# Custom Personal Index\n", encoding="utf-8")
    res_existing = server.ensure_bootstrap_repo(repo_dir=existing_repo, auto_bootstrap=True)
    assert res_existing["bootstrapped"] is False
    assert (existing_repo / "index.md").read_text(encoding="utf-8") == "# Custom Personal Index\n"

    # 5. Disabled switch skips empty directory
    disabled_dir = tmp_path / "disabled_empty"
    disabled_dir.mkdir()
    res_disabled = server.ensure_bootstrap_repo(repo_dir=disabled_dir, auto_bootstrap=False)
    assert res_disabled["bootstrapped"] is False
    assert res_disabled["reason"] == "disabled"
    assert not (disabled_dir / "index.md").exists()


def test_client_asset_whitelist_and_traversal_block(
    v43_env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3: GET /client/* serves only the 4 whitelisted scripts (bypassing Bearer auth) and blocks traversal."""
    server = v43_env["server"]
    client: TestClient = v43_env["client"]

    # Enable Bearer auth to confirm read-only GET /client/* remains accessible while protected routes require auth
    monkeypatch.setenv("MEMORY_API_TOKEN", "secret-test-token")
    assert client.get("/l0-index").status_code == 401

    for asset, expected_marker in (
        ("mem_hook.py", "CLIENT_VERSION"),
        ("setup.py", "install_selected_harnesses"),
        ("install.sh", "MIN_SCORE=\"0.62\""),
        ("install.ps1", "$MinScore = 0.62"),
        ("pi/memory-hub.ts", "ExtensionAPI"),
    ):
        r = client.get(f"/client/{asset}")
        assert r.status_code == 200, f"Expected 200 for /client/{asset}, got {r.status_code}"
        assert expected_marker in r.text
        assert r.headers.get("X-DreamWiki-Client-Version") == server.VERSION

    # Non-whitelisted files and path traversal attempts must be rejected with 404
    for bad_path in (
        "/client/audit_brain_cycle.py",
        "/client/../server/server.py",
        "/client/%2e%2e/server/server.py",
        "/client/..%5cserver.py",
        "/client/nonexistent.sh",
    ):
        r = client.get(bad_path)
        assert r.status_code == 404, f"Expected 404 for {bad_path}, got {r.status_code}"


def test_health_and_l0_expose_client_version(v43_env: Dict[str, Any]) -> None:
    """R3: /health and /l0-index both expose client_version matching server VERSION."""
    server = v43_env["server"]
    client: TestClient = v43_env["client"]

    h = client.get("/health")
    assert h.status_code == 200
    h_data = h.json()
    assert h_data["version"] == server.VERSION
    assert h_data["client_version"] == server.VERSION
    assert isinstance(h_data["bootstrapped"], bool)

    l0 = client.get("/l0-index?include_recent=true")
    assert l0.status_code == 200
    l0_data = l0.json()
    assert l0_data["client_version"] == server.VERSION

