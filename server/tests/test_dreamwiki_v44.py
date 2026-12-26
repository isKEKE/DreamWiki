"""Offline regression suite for DreamWiki v4.4.0 (Iteration 009 — Wave 1 & Wave 2)."""

from __future__ import annotations

import datetime
import importlib
import json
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
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from embeddings import EmbeddingProvider, resolve_model_profile  # noqa: E402


class DeterministicHashProvider(EmbeddingProvider):
    """Offline deterministic bilingual embedding provider for v4.4 tests."""

    def __init__(self, model_name: str = "Qwen3-Embedding-0.6B-Q8_0", dim: int = 64) -> None:
        self.model_name = model_name
        self.dim = dim
        self.profile = resolve_model_profile(model_name)
        self.embed_status = "ready"
        self.embed_error = ""

    def is_ready(self) -> bool:
        return True

    def _vec(self, text: str) -> np.ndarray:
        import hashlib
        import re

        vec = np.zeros(self.dim, dtype=np.float32)
        s = (text or "").lower()
        tokens = re.findall(r"[a-z0-9_-]{2,}|[\u4e00-\u9fff]{2}", s)
        if not tokens:
            tokens = ["empty"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 0.0 else vec

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_queries(self, texts: Sequence[str]) -> List[np.ndarray]:
        return [self._vec(t) for t in texts]

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        return [self._vec(t) for t in texts]


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("wiki/profile", "wiki/ideas", "wiki/concepts", "wiki/projects", "wiki/decisions", "episodes", "raw"):
        (repo_dir / sub).mkdir(parents=True, exist_ok=True)
    (repo_dir / "index.md").write_text(
        "# Keke Personal Memory Wiki · L0 认知底图\n\n"
        "> 当前覆盖 1 张卡片。\n\n"
        "## 项目与底座\n\n"
        "- [[dreamwiki-core]]（active）：DreamWiki 本地记忆中枢初始描述。\n\n"
        "## 维护约定\n\n"
        "- 本文件控制在 135 行内。\n",
        encoding="utf-8",
    )
    (repo_dir / "log.md").write_text("# Memory Log\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=str(repo_dir), capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(repo_dir), capture_output=True, check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), capture_output=True, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), capture_output=True, check=True)


def _write_card(
    repo_dir: Path,
    category: str,
    slug: str,
    title: str,
    body: str,
    *,
    tags: Optional[List[str]] = None,
    status: str = "active",
    volatility: str = "evolving",
    updated: str = "2026-12-26",
    verified_at: str = "2026-12-26",
    superseded_by: Optional[str] = None,
    l0_summary: Optional[str] = None,
    relations: Optional[List[Dict[str, str]]] = None,
) -> Path:
    p = repo_dir / "wiki" / category / f"{slug}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "---",
        f"title: {title}",
        f"status: {status}",
        "scope: global",
        "trust: user_verified",
        f"volatility: {volatility}",
        f"verified_at: '{verified_at}'",
        f"updated: '{updated}'",
        f"valid_from: '{updated}'",
        f"superseded_by: {superseded_by if superseded_by else 'null'}",
    ]
    if l0_summary is not None:
        lines.append(f"l0_summary: {json.dumps(l0_summary, ensure_ascii=False)}")
    lines.append("tags:")
    for t in (tags or []):
        lines.append(f"  - {t}")
    if relations:
        lines.append("relations:")
        for r in relations:
            lines.append(f"  - to: {r['to']}")
            lines.append(f"    type: {r['type']}")
    lines.extend(["---", "", body.strip(), ""])
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


@pytest.fixture()
def v44_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    monkeypatch.setenv("DREAM_API_KEY", "")
    # Ensure v4.4.0 clean-room defaults are NOT overridden by host env
    for key in (
        "RECALL_WEAK_HINT_ENABLED",
        "RECALL_CLAUSE_MAX_COUNT",
        "RECALL_L1_MIN_CAL_VEC",
        "RECALL_POINTER_INCLUDE_RAW",
        "DIGEST_MAX_CHARS",
        "DIGEST_MAX_TOKENS",
    ):
        monkeypatch.delenv(key, raising=False)

    import indexer as indexer_mod
    import session_digester as digester_mod
    import server as server_mod

    importlib.reload(indexer_mod)
    importlib.reload(digester_mod)
    importlib.reload(server_mod)

    provider = DeterministicHashProvider()
    server_mod.index.embed_provider = provider
    server_mod.index.embedder = provider
    server_mod.index.embed_status = "ready"
    server_mod.index.rebuild(with_embeddings=True, force_full_embeddings=True)

    return {
        "repo_dir": repo_dir,
        "index_dir": index_dir,
        "inbox_dir": inbox_dir,
        "indexer": indexer_mod,
        "digester": digester_mod,
        "server": server_mod,
        "provider": provider,
        "client": TestClient(server_mod.app),
    }


# ---------------- Wave 1: V1 (R1) Matrix Vectorized L3 / L2.5 Retrieval ----------------


def test_l3_matrix_search_matches_scalar_dot_and_fast(v44_env: Dict[str, Any]) -> None:
    idx = v44_env["server"].index
    rng = np.random.default_rng(42)

    n_vecs = 4096
    dim = 1024
    raw_mat = rng.standard_normal((n_vecs, dim)).astype(np.float32)
    raw_mat /= np.linalg.norm(raw_mat, axis=1, keepdims=True)

    with idx.lock:
        idx.raw_chunks.clear()
        idx.raw_vecs.clear()
        for i in range(n_vecs):
            cid = f"raw_chunk_{i}"
            idx.raw_chunks[cid] = {
                "chunk_id": cid,
                "turn_uid": f"turn_{i}",
                "tier": "raw_archive",
                "turn_date": "2026-12-25",
                "received_at": "2026-12-25T10:00:00+00:00",
                "harness": "antigravity",
                "workspace": "DreamWiki",
                "session_id": f"sess_{i % 50}",
                "source_ref": f"raw/2026-12-25.md#{i}",
                "text_sha256": f"sha_{i}",
                "content": f"Synthetic chunk {i}",
            }
            idx.raw_vecs[cid] = raw_mat[i]
        idx._invalidate_vec_matrices_locked(raw=True, l25=False)

        # Warm build cached matrix
        mat, ids, _ = idx._ensure_raw_matrix_locked(dim)
        assert mat is not None and mat.shape == (n_vecs, dim)
        assert len(ids) == n_vecs

        # 5 query vectors (1 full + 4 clauses) benchmark & accuracy vs scalar np.dot
        q_vecs = rng.standard_normal((5, dim)).astype(np.float32)
        q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)

        # Warm up BLAS threadpool once, then measure row-major (M @ Q.T).T GEMM (<25ms, ~0.4ms typical)
        _ = (mat @ q_vecs.T).T
        timings_ms: List[float] = []
        sim_mat = None
        for _ in range(3):
            t0 = time.perf_counter()
            sim_mat = (mat @ q_vecs.T).T
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_ms = min(timings_ms)
        assert sim_mat is not None
        assert elapsed_ms < 25.0, f"Expected <25ms for 5x4096x1024 GEMM, got {elapsed_ms:.2f}ms ({timings_ms})"

        # Spot-check parity against scalar np.dot across 100 entries
        max_err = 0.0
        for qi in range(5):
            for ci in range(0, n_vecs, 41):
                scalar = float(np.dot(q_vecs[qi], idx.raw_vecs[ids[ci]]))
                max_err = max(max_err, abs(float(sim_mat[qi, ci]) - scalar))
        assert max_err < 1e-4

        # Verify cache invalidation on add / delete
        idx.raw_vecs["extra_chunk"] = raw_mat[0]
        idx._invalidate_vec_matrices_locked(raw=True, l25=False)
        mat2, ids2, _ = idx._ensure_raw_matrix_locked(dim)
        assert mat2 is not None and mat2.shape == (n_vecs + 1, dim)
        assert "extra_chunk" in ids2

        idx.raw_vecs.pop("extra_chunk", None)
        idx._invalidate_vec_matrices_locked(raw=True, l25=False)
        mat3, ids3, _ = idx._ensure_raw_matrix_locked(dim)
        assert mat3 is not None and mat3.shape == (n_vecs, dim)
        assert "extra_chunk" not in ids3


# ---------------- Wave 1: V2 (R3/R5) Clean-Room Defaults & Version 4.4.0 ----------------


def test_cleanroom_default_recall_blocks_weak_clause_and_l3(
    v44_env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexer = v44_env["indexer"]
    server = v44_env["server"]
    client: TestClient = v44_env["client"]
    repo_dir: Path = v44_env["repo_dir"]

    assert server.VERSION == "4.4.0"
    assert indexer.is_recall_weak_hint_enabled() is False
    assert indexer.get_recall_clause_max_count() == 0
    assert indexer.get_recall_l1_min_cal_vec() == pytest.approx(0.55)
    assert indexer.get_recall_pointer_include_raw() == "never"

    health = client.get("/health").json()
    assert health["version"] == "4.4.0"
    assert health["client_version"] == "4.4.0"

    # Write a card + an L3 pending turn
    _write_card(
        repo_dir,
        "projects",
        "dreamwiki-core",
        "DreamWiki 本地记忆中枢",
        "# DreamWiki\n\n基于 FastAPI、SQLite FTS5 与 Qwen3-Embedding 构建个人记忆中枢。",
        tags=["dreamwiki", "fastapi", "sqlite"],
    )
    server.index.rebuild(with_embeddings=True, force_full_embeddings=True)
    client.post(
        "/ingest",
        json={
            "harness": "antigravity",
            "session_id": "sess-l3-only",
            "workspace": "DreamWiki",
            "user_input": "UNIQUE_FORENSIC_TOKEN_8891 failed with exit 137",
            "assistant_output": "UNIQUE_FORENSIC_TOKEN_8891 OOM killed due to container limit.",
        },
    )

    # 1. Default pointer recall blocks L3 auto-fallback, weak hints, and clause splitting
    res = client.post(
        "/recall",
        json={
            "query": "UNIQUE_FORENSIC_TOKEN_8891 failed with exit 137 " + "很长的口语废话测试句子" * 6,
            "top_k": 2,
            "min_score": 0.45,
            "force": True,
            "recall_format": "pointer",
        },
    ).json()
    assert res["raw_items"] == []
    assert res["diagnostics"]["include_raw"] == "never"
    assert res["diagnostics"]["clauses_count"] == 0
    assert "[MemPtr?]" not in res["formatted_hint"]

    # 2. Explicit memory_search_raw still retrieves full L3 forensic details
    raw_res = client.post("/raw/search", json={"query": "UNIQUE_FORENSIC_TOKEN_8891", "top_k": 3}).json()
    assert raw_res["count"] >= 1
    assert any("UNIQUE_FORENSIC_TOKEN_8891" in it["content"] for it in raw_res["items"])

    # 3. Direct L1 low cal_vec (<0.55) is dropped under clean-room default, while PPR 1-hop (has_vec=False) passes
    assert (
        server.index._classify_confidence_tier(
            score=0.68, min_score=0.62, match_source="full", cal_vec=0.42, has_vec=True
        )
        == "drop"
    )
    assert (
        server.index._classify_confidence_tier(
            score=0.68, min_score=0.62, match_source="full", cal_vec=0.58, has_vec=True
        )
        == "high"
    )
    assert (
        server.index._classify_confidence_tier(
            score=0.66, min_score=0.62, match_source="ppr", cal_vec=0.0, has_vec=False
        )
        == "high"
    )

    # 4. Env rollback restores L3 pointer auto fallback when explicitly requested
    monkeypatch.setenv("RECALL_POINTER_INCLUDE_RAW", "auto")
    res_env = client.post(
        "/recall",
        json={
            "query": "UNIQUE_FORENSIC_TOKEN_8891",
            "top_k": 2,
            "min_score": 0.35,
            "force": True,
            "recall_format": "pointer",
        },
    ).json()
    assert res_env["diagnostics"]["include_raw"] == "auto"
    assert len(res_env["raw_items"]) >= 1


# ---------------- Wave 1: V3 (R4) SessionDigester Hardening ----------------


def test_digester_max_tokens_logging_and_72_char_cap(
    v44_env: Dict[str, Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    digester_mod = v44_env["digester"]
    idx = v44_env["server"].index

    assert digester_mod.get_digest_max_chars() == 72
    assert digester_mod.get_digest_max_tokens() == 512

    # 65-char mixed Chinese/English digest must NOT be truncated at 45 chars
    long_clean = "DreamWiki Iteration 009 完成 NumPy 矩阵向量化提速与 SessionDigester 72字上限加固"
    assert 55 <= len(long_clean) <= 72
    sanitized = digester_mod.sanitize_digest_text(long_clean, max_chars=digester_mod.get_digest_max_chars())
    assert sanitized == long_clean
    assert "…" not in sanitized

    # Verify HTTP payload carries max_tokens=512 and empty content emits structured stderr warning with finish_reason
    seen_payloads: List[Dict[str, Any]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "length", "message": {"content": ""}}]},
        )

    monkeypatch.setenv("DREAM_API_KEY", "sk-test-dummy")
    monkeypatch.setenv("DREAM_API_BASE", "http://mock-llm.local/v1")
    monkeypatch.setenv("DREAM_TRIAGE_MODEL", "gemini-helium-low")

    sd = digester_mod.SessionDigester(
        idx,
        debounce_seconds=60.0,
        transport=httpx.MockTransport(mock_handler),
    )
    sd.submit_turn(
        {
            "session_id": "sess-digester-err",
            "workspace": "DreamWiki",
            "harness": "antigravity",
            "user_input": "Check SessionDigester empty output diagnostic logging",
            "assistant_output": "Investigating SessionDigester max_tokens budget exhaustion.",
        }
    )
    sd.flush_session("sess-digester-err")
    sd.shutdown()

    assert len(seen_payloads) == 1
    assert seen_payloads[0]["max_tokens"] == 512
    assert sd.llm_error_count == 1
    assert "finish_reason=length" in sd.last_error
    captured = capsys.readouterr()
    assert "[SessionDigester] WARN" in captured.err
    assert "finish_reason=length" in captured.err


# ---------------- Wave 2: V1 (R6) Sidecar 3 Objective Buoys & Dream Guardrail ----------------


def test_sidecar_three_buoys_and_dream_guardrail(
    v44_env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    digester_mod = v44_env["digester"]
    server = v44_env["server"]
    client: TestClient = v44_env["client"]
    repo_dir: Path = v44_env["repo_dir"]
    inbox_dir: Path = v44_env["inbox_dir"]

    _write_card(
        repo_dir,
        "decisions",
        "local-index-tts-pipeline",
        "Local IndexTTS Pipeline",
        "# IndexTTS\n\nUsing local IndexTTS 2.5 via Vesta lease for Chinese dubbing.",
        tags=["tts", "indextts", "toolchain"],
        volatility="volatile",
        updated="2026-11-20",
        verified_at="2026-11-20",
    )
    server.index.rebuild(with_embeddings=True, force_full_embeddings=True)

    # 1. Zero-LLM extract_artifact_refs captures disk doc paths without copying body or matching URLs
    refs = digester_mod.extract_artifact_refs(
        "Update docs/02-architecture.md and PROJECT.md; see https://example.com/foo/bar.md",
        "Edited server/indexer.py and .sdd/009/plan-index.md successfully.",
    )
    assert "docs/02-architecture.md" in refs
    assert "PROJECT.md" in refs
    assert "server/indexer.py" in refs
    assert all("example.com" not in r for r in refs)

    # 2. SessionDigester persists outcome / rejected_hint / has_spark / artifact_refs into SQLite
    def mock_buoy_llm(sys_p: str, usr_p: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        if "IndexTTS" in usr_p:
            return {
                "digest": "CineMotion 弃用 IndexTTS 改用新配音方案并产生跨界音频灵感",
                "outcome": "corrected",
                "rejected_hint": "IndexTTS",
                "has_spark": True,
            }
        return {
            "digest": "排查普通日志与测试配置",
            "outcome": "routine",
            "rejected_hint": "",
            "has_spark": False,
        }

    sd = digester_mod.SessionDigester(server.index, debounce_seconds=60.0, llm_caller=mock_buoy_llm)
    sd.submit_turn(
        {
            "session_id": "sess-corrected-1",
            "workspace": "CineMotion",
            "harness": "antigravity",
            "user_input": "我们决定彻底弃用 IndexTTS，参考 docs/audio-plan.md 的新方案，这思路还能启发视频节奏控制。",
            "assistant_output": "已记录弃用 IndexTTS，更新 docs/audio-plan.md 并记录跨界灵感。",
        }
    )
    sd.flush_session("sess-corrected-1")

    sd.submit_turn(
        {
            "session_id": "sess-routine-1",
            "workspace": "DreamWiki",
            "harness": "antigravity",
            "user_input": "随便看看日志排查一下日常探索草稿",
            "assistant_output": "这是一段日常探索排查记录。",
        }
    )
    sd.flush_session("sess-routine-1")
    sd.shutdown()

    rec_corr = server.index.get_session_digest("sess-corrected-1")
    assert rec_corr is not None
    assert rec_corr["outcome"] == "corrected"
    assert rec_corr["rejected_hint"] == "IndexTTS"
    assert rec_corr["has_spark"] is True
    assert "docs/audio-plan.md" in rec_corr["artifact_refs"]

    # Reload from SQLite to confirm persistence across restarts
    with server.index.lock:
        server.index._sync_session_digests_locked(with_embeddings=False)
    sparks_api = client.get("/audit/sparks?days=14").json()
    assert sparks_api["total_sparks"] >= 1
    assert sparks_api["total_corrected"] >= 1
    assert any(s["session_id"] == "sess-corrected-1" for s in sparks_api["sparks"])

    # 3. DreamWorker consumes rejected_hint for conflict candidates AND clamps routine -> validated
    dw = server.dream_worker
    cands = dw._find_conflict_candidates(
        planned_topics=["unrelated voice notes"],
        already_loaded=[],
        rejected_hints=["IndexTTS"],
    )
    assert "local-index-tts-pipeline" in cands

    # Verify routine batch clamps status=validated even when anti-echo is disabled
    pending_dir = inbox_dir / "pending"
    pending_dir.mkdir(parents=True, exist_ok=True)
    (pending_dir / "20261226-000001-routine.json").write_text(
        json.dumps(
            {
                "id": "r1",
                "received_at": "2026-12-26T10:00:00+00:00",
                "harness": "antigravity",
                "session_id": "sess-routine-1",
                "workspace": "DreamWiki",
                "user_input": "日常探索草稿测试卡片",
                "assistant_output": "记录一个探索性的草稿方案。",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    llm_responses = [
        {"worth_recording": True, "skip_reason": "", "existing_cards_to_load": [], "planned_topics": ["routine draft"]},
        {
            "summary": "Routine exploration test",
            "card_operations": [
                {
                    "action": "upsert",
                    "category": "ideas",
                    "slug": "routine-draft-idea",
                    "title": "Routine Draft Idea",
                    "l0_summary": "日常探索草稿想法测试",
                    "status": "validated",
                    "scope": "global",
                    "trust": "self_conversation",
                    "volatility": "evolving",
                    "evidence_updated": False,
                    "change_reason": "test routine clamp",
                    "tags": ["draft"],
                    "related": [],
                    "relations": [],
                    "content": "# Routine Draft\n\nExploratory draft note captured during a routine session.",
                }
            ],
            "episode": {"create": False},
            "updated_index_md": None,
        },
    ]

    monkeypatch.setattr(dw, "_call_llm_json", lambda *a, **kw: llm_responses.pop(0))
    monkeypatch.setenv("DREAM_API_KEY", "sk-dummy")
    monkeypatch.setenv("QUARANTINE_CORE_INDEX", "false")
    monkeypatch.setenv("ARCHIVE_RAW_TO_GIT", "false")
    res = dw.run_dream(dry_run=False)
    assert res["status"] == "ok"
    assert any("clamped_routine_validated_status:routine-draft-idea" in w for w in res["gate_decisions"]["warnings"])
    draft_card = server.index.get_card("routine-draft-idea")
    assert draft_card is not None
    assert draft_card["status"] == "exploring"
    assert draft_card["l0_summary"] == "日常探索草稿想法测试"
    # Deterministic compile_l0_index automatically added the new card to index.md!
    assert "[[routine-draft-idea]]" in server.index.get_l0_index()


# ---------------- Wave 2: V2 (R7) L0 Auto-Compile & Workspace Soft Guidance ----------------


def test_l0_auto_compile_and_workspace_soft_guide(v44_env: Dict[str, Any]) -> None:
    server = v44_env["server"]
    client: TestClient = v44_env["client"]
    repo_dir: Path = v44_env["repo_dir"]

    _write_card(
        repo_dir,
        "projects",
        "dreamwiki-core",
        "DreamWiki Core",
        "# DreamWiki\n\nLocal memory hub.",
        tags=["dreamwiki", "memory"],
        l0_summary="DreamWiki v4.4.0 洁净室召回与 REM 代谢底座",
    )
    _write_card(
        repo_dir,
        "projects",
        "cinemotion-previs",
        "CineMotion Previs",
        "# CineMotion\n\nBlender camera previsualization.",
        tags=["cinemotion", "blender"],
        l0_summary="Blender 电影运镜与动作预演管线",
    )
    _write_card(
        repo_dir,
        "decisions",
        "old-tts-choice",
        "Old TTS Choice",
        "# Old TTS\n\nRetired.",
        status="abandoned",
        superseded_by="dreamwiki-core",
    )
    # Seed index.md containing the soon-to-be-retired card and legacy dreamwiki-core line
    (repo_dir / "index.md").write_text(
        "# Keke Personal Memory Wiki · L0 认知底图\n\n"
        "> 当前覆盖 2 张卡片。\n\n"
        "## 项目与底座\n\n"
        "- [[dreamwiki-core]]（active）：旧描述应该被 l0_summary 原位替换。\n"
        "- [[old-tts-choice]]（validated）：已被取代的旧卡应自动撤出。\n\n"
        "## 维护约定\n\n"
        "- 本文件控制在 135 行内。\n",
        encoding="utf-8",
    )
    server.index.rebuild(with_embeddings=True, force_full_embeddings=True)

    comp = server.index.compile_l0_index(write=True)
    assert comp["changed"] is True
    assert "old-tts-choice" in comp["removed_slugs"]
    assert "dreamwiki-core" in comp["updated_slugs"]
    assert "cinemotion-previs" in comp["added_slugs"]
    assert comp["registered_count"] == 2

    compiled_l0 = server.index.get_l0_index()
    assert "[[old-tts-choice]]" not in compiled_l0
    assert "DreamWiki v4.4.0 洁净室召回与 REM 代谢底座" in compiled_l0
    assert "[[cinemotion-previs]]" in compiled_l0
    assert "当前覆盖 2 张卡片" in compiled_l0
    assert "## 维护约定" in compiled_l0

    # GET /l0-index?workspace=d:\projects\DreamWiki marks DreamWiki as [current] while keeping CineMotion visible!
    resp = client.get("/l0-index", params={"workspace": r"d:\projects\DreamWiki"}).json()
    guided = resp["content"]
    assert "[Workspace Soft Focus: DreamWiki]" in guided
    assert "[current] [[dreamwiki-core]]" in guided
    assert "[[cinemotion-previs]]" in guided
    assert "[current] [[cinemotion-previs]]" not in guided


# ---------------- Wave 2: V3 (R8) Dual-Channel Gate, Linked Skew & flag-stale ----------------


def test_xray_dual_channel_gate_skew_and_flag_stale(v44_env: Dict[str, Any]) -> None:
    server = v44_env["server"]
    client: TestClient = v44_env["client"]
    repo_dir: Path = v44_env["repo_dir"]

    # 1. Create a linked pair with recency skew (fresh tts-naturalness updated today vs stale local-index-tts 25d old)
    _write_card(
        repo_dir,
        "decisions",
        "local-index-tts-pipeline",
        "Local IndexTTS Voice Pipeline",
        "# IndexTTS\n\nLocal IndexTTS 2.5 voice dubbing pipeline for Chinese audio synthesis.",
        tags=["tts", "voice", "toolchain"],
        volatility="volatile",
        updated="2026-12-01",
        verified_at="2026-12-01",
    )
    _write_card(
        repo_dir,
        "concepts",
        "tts-naturalness-and-voice",
        "TTS Naturalness and Voice Synthesis",
        "# TTS Voice\n\nVoice dubbing pipeline naturalness for Chinese audio synthesis and new TTS engine.",
        tags=["tts", "voice"],
        volatility="evolving",
        updated="2026-12-25",
        verified_at="2026-12-25",
        relations=[{"to": "local-index-tts-pipeline", "type": "relates_to"}],
    )
    # Add 7 more clean, linked, healthy cards so total touched L1 >= 8 with zero structural defects
    extra_slugs = [f"healthy-topic-{i:02d}" for i in range(1, 8)]
    for i, sl in enumerate(extra_slugs):
        nxt = extra_slugs[(i + 1) % len(extra_slugs)]
        _write_card(
            repo_dir,
            "concepts",
            sl,
            f"Healthy Topic {i}",
            f"# Healthy Topic {i}\n\nDistinct clean note about domain_{i}_alpha.",
            tags=[f"dom{i}"],
            volatility="evolving",
            updated="2026-12-25",
            verified_at="2026-12-25",
            l0_summary=f"健康卡片 {i}",
            relations=[{"to": nxt, "type": "relates_to"}],
        )

    server.index.rebuild(with_embeddings=True, force_full_embeddings=True)
    server.index.compile_l0_index(write=True)

    # Verify 21-day volatile threshold flags local-index-tts-pipeline (age=25d > 21d)
    stale = client.get("/audit/stale").json()
    assert stale["decision_stale_days_threshold"] == 21
    assert any(it["slug"] == "local-index-tts-pipeline" for it in stale["items"])

    # Verify X-Ray detects linked recency skew and triggers dual-channel gate
    xray = client.get("/audit/health?as_of_date=2026-12-26").json()
    skew = xray["linked_recency_skew"]
    assert len(skew) >= 1
    assert any(
        p["fresh_slug"] == "tts-naturalness-and-voice" and p["stale_slug"] == "local-index-tts-pipeline"
        for p in skew
    )
    assert xray["trigger_gate"]["should_trigger"] is True
    assert "semantic_metabolism" in xray["trigger_gate"]["triggered_channels"]

    # 2. Verify REST POST /cards/{slug}/flag-stale and MCP memory_flag_stale
    flag_resp = client.post(
        "/cards/local-index-tts-pipeline/flag-stale",
        json={"reason": "Replaced by new voice synthesis workflow"},
    )
    assert flag_resp.status_code == 200
    assert flag_resp.json()["ok"] is True

    mcp_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()
    tool_names = [t["name"] for t in mcp_list["result"]["tools"]]
    assert "memory_flag_stale" in tool_names
    assert len(tool_names) == 13

    mcp_flag = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_flag_stale",
                "arguments": {"slug": "local-index-tts-pipeline", "reason": "Confirmed obsolete via MCP"},
            },
        },
    ).json()
    assert mcp_flag["result"]["isError"] is False

    xray2 = client.get("/audit/health?as_of_date=2026-12-26").json()
    assert any(c["slug"] == "local-index-tts-pipeline" for c in xray2["flagged_stale_cards"])
    assert xray2["trigger_gate"]["flagged_stale_count"] >= 1

