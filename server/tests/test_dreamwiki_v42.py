"""Offline regression suite for DreamWiki v4.2.0 (Iteration 006 Wave 1 — P01).

Covers:
- R1 (V1): Daily Episode merge (`episodes/YYYY-MM-DD-daily.md`) across 3 same-day Dream batches
  plus deterministic anti-orphan L1 auto-linking (`out_degree >= 1`).
- R2 (V2): Per-card `change_reason` / `supersedes_reason` in multi-line Git commit body & `log.md`
  (preserving `dream: <summary>` subject and bidirectional `superseded_by` backfill).
- R3 (V3): Historical `raw_archive` smooth recency decay in automatic `/recall`, zero decay on
  `raw_pending` and explicit `memory_search_raw`, and L1 sovereign slot protection in `pointer` mode.
- R4 (V4): Zero-LLM quantile-adaptive brain X-Ray (`GET /audit/health` + MCP `memory_audit_health`),
  unlinked vs linked cosine duplicate detection, IQR bloated card detection, L0 drift, small-N
  fallback, and triple-AND trigger gate (cooldown / touched L1 / findings).
- R5 (V5): SQLite zero-privacy recall & CTR telemetry (`GET /audit/telemetry`) and immutable
  baseline snapshot export (`POST /audit/baseline`).
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest
from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from embeddings import EmbeddingProvider  # noqa: E402


class DeterministicTokenProvider(EmbeddingProvider):
    """Offline deterministic bag-of-tokens embedding provider for v4.2 tests."""

    provider_kind = "deterministic_v42"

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
        "# Memory Index\n\n> 当前覆盖 2 张卡片。\n\n## Core\n\n- [[alpha-core]] — Alpha Core\n- [[legacy-gateway]] — Legacy Gateway\n",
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
    updated: str = "2026-12-20",
    verified_at: str = "2026-12-20",
    related: List[str] | None = None,
    relations: List[Dict[str, str]] | None = None,
    volatility: str = "evolving",
) -> Path:
    from indexer import render_markdown_card

    meta: Dict[str, Any] = {
        "title": title,
        "status": "active",
        "scope": "global",
        "trust": "self_conversation",
        "volatility": volatility,
        "verified_at": verified_at,
        "updated": updated,
        "valid_from": updated,
        "superseded_by": None,
        "tags": [category],
        "related": [f"[[{r}]]" for r in (related or [])],
    }
    if relations:
        meta["relations"] = relations
    p = repo_dir / "wiki" / category / f"{slug}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown_card(meta, body), encoding="utf-8", newline="\n")
    return p


@pytest.fixture()
def v42_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo_dir = tmp_path / "repo"
    index_dir = tmp_path / "index"
    inbox_dir = tmp_path / "inbox"
    models_dir = tmp_path / "models"
    _init_temp_git_repo(repo_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    (inbox_dir / "pending").mkdir(parents=True, exist_ok=True)
    (inbox_dir / "archive").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    _write_card(
        repo_dir,
        "projects",
        "alpha-core",
        "Alpha Core Engine",
        "Alpha Core Engine governs local memory storage and deterministic recall.",
    )
    _write_card(
        repo_dir,
        "decisions",
        "legacy-gateway",
        "Legacy FRP Gateway",
        "Old FRP reverse proxy setup using port 7000 on legacy gateway.",
        volatility="volatile",
    )
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "seed cards"], cwd=str(repo_dir), check=True, capture_output=True)

    monkeypatch.setenv("MEMORY_REPO_DIR", str(repo_dir))
    monkeypatch.setenv("MEMORY_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("MEMORY_INBOX_DIR", str(inbox_dir))
    monkeypatch.setenv("MEMORY_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MEMORY_API_TOKEN", "")
    monkeypatch.setenv("GIT_REMOTE_URL", "")
    monkeypatch.setenv("DREAM_ENABLED", "false")
    monkeypatch.setenv("L3_RAW_ENABLED", "true")
    monkeypatch.setenv("DREAM_DAILY_EPISODE_MERGE", "true")
    monkeypatch.setenv("L3_ARCHIVE_HALF_LIFE_DAYS", "30")
    monkeypatch.setenv("L3_ARCHIVE_DECAY_FLOOR", "0.55")
    monkeypatch.delenv("MEMORY_RECALL_FORMAT", raising=False)
    monkeypatch.delenv("EMBED_ENDPOINTS", raising=False)

    import dream_worker
    import health_xray
    import indexer
    import server

    importlib.reload(indexer)
    importlib.reload(health_xray)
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
        "health_xray": health_xray,
        "dream_worker": dream_worker,
        "repo_dir": repo_dir,
        "inbox_dir": inbox_dir,
        "index_dir": index_dir,
    }


def _queue_pending_turn(inbox_dir: Path, idx: int, user_text: str) -> None:
    pf = inbox_dir / "pending" / f"20261220-10000{idx}-turn{idx}.json"
    payload = {
        "id": f"turn-{idx}",
        "received_at": "2026-12-20T10:00:00+08:00",
        "harness": "antigravity",
        "session_id": f"sess-{idx}",
        "workspace": "d:/projects/DreamWiki",
        "user_input": user_text,
        "assistant_output": f"Acknowledged batch {idx} engineering decision with concrete details.",
        "metadata": {},
    }
    pf.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


# ---------------- V1 (R1): Daily Episode Merge & Auto-Link ----------------


def test_daily_episode_merge_and_autolink(v42_env: Dict[str, Any]) -> None:
    server = v42_env["server"]
    repo_dir: Path = v42_env["repo_dir"]
    inbox_dir: Path = v42_env["inbox_dir"]
    DreamWorker = v42_env["dream_worker"].DreamWorker

    batch_idx = {"n": 0}

    def fake_llm(stage: str, model: str, sys_prompt: str, user_prompt: str, max_tokens: int, effort: str) -> Dict[str, Any]:
        if stage == "triage":
            return {
                "worth_recording": True,
                "skip_reason": "",
                "existing_cards_to_load": ["alpha-core"],
                "planned_topics": ["alpha-core"],
            }
        batch_idx["n"] += 1
        n = batch_idx["n"]
        return {
            "summary": f"Batch {n} progress on alpha-core",
            "card_operations": [
                {
                    "action": "upsert",
                    "category": "projects",
                    "slug": "alpha-core",
                    "title": "Alpha Core Engine",
                    "status": "active",
                    "scope": "global",
                    "trust": "self_conversation",
                    "volatility": "evolving",
                    "evidence_updated": True,
                    "change_reason": f"Recorded milestone {n} for Alpha Core Engine",
                    "tags": ["projects"],
                    "related": [],
                    "relations": [],
                    "content": f"Alpha Core Engine milestone {n}: deterministic daily episode merging verified.",
                }
            ],
            "episode": {
                "create": True,
                "slug": f"session-fragment-{n}",
                "title": f"Session Fragment {n}",
                # Intentionally omit [[wikilinks]] to test Stage 4 anti-orphan auto-linking
                "content": f"Completed engineering milestone {n} with measurable throughput gains.",
            },
            "updated_index_md": None,
        }

    dw = DreamWorker(
        repo_dir,
        inbox_dir,
        v42_env["index_dir"],
        server.index,
        server.git_sync_push,
        quarantine=server.quarantine,
        git_lock=server.GIT_LOCK,
        cfg_overrides={"llm_caller": fake_llm, "daily_episode_merge": True},
    )

    for i in (1, 2, 3):
        _queue_pending_turn(inbox_dir, i, f"Working on milestone {i} for alpha-core")
        res = dw.run_dream(dry_run=False, as_of_date=datetime.date(2026, 12, 20))
        assert res["status"] == "ok"

    ep_files = sorted((repo_dir / "episodes").glob("*.md"))
    assert len(ep_files) == 1
    assert ep_files[0].name == "2026-12-20-daily.md"

    ep_text = ep_files[0].read_text(encoding="utf-8")
    assert "Session Fragment 1" in ep_text
    assert "Session Fragment 2" in ep_text
    assert "Session Fragment 3" in ep_text
    assert "[[alpha-core]]" in ep_text

    # Graph degree check: daily episode must NOT be an orphan
    graph = server.index.get_graph("2026-12-20-daily")
    assert "error" not in graph
    assert len(graph["outbound"]) >= 1
    assert any(e["slug"] == "alpha-core" for e in graph["outbound"])


# ---------------- V2 (R2): Per-Card Change Reason in Git Commit Body ----------------


def test_per_card_change_reason_commit_body(v42_env: Dict[str, Any]) -> None:
    server = v42_env["server"]
    repo_dir: Path = v42_env["repo_dir"]
    inbox_dir: Path = v42_env["inbox_dir"]
    DreamWorker = v42_env["dream_worker"].DreamWorker

    def fake_llm(stage: str, model: str, sys_prompt: str, user_prompt: str, max_tokens: int, effort: str) -> Dict[str, Any]:
        if stage == "triage":
            return {
                "worth_recording": True,
                "skip_reason": "",
                "existing_cards_to_load": ["legacy-gateway"],
                "planned_topics": ["tailscale-ingress"],
            }
        return {
            "summary": "Adopt Tailscale private ingress replacing legacy FRP gateway",
            "card_operations": [
                {
                    "action": "upsert",
                    "category": "decisions",
                    "slug": "tailscale-ingress",
                    "title": "Tailscale Private Ingress",
                    "status": "active",
                    "scope": "global",
                    "trust": "self_conversation",
                    "volatility": "evolving",
                    "evidence_updated": True,
                    "change_reason": "Adopted Tailscale + Caddy private HTTPS for zero public port exposure",
                    "supersedes_reason": "Replaces legacy FRP port 7000 tunnel after DNS migration",
                    "tags": ["network"],
                    "related": ["legacy-gateway"],
                    "relations": [{"to": "legacy-gateway", "type": "supersedes"}],
                    "content": "All private services now route through Tailscale and Caddy instead of [[legacy-gateway]].",
                }
            ],
            "episode": {"create": False},
            "updated_index_md": None,
        }

    dw = DreamWorker(
        repo_dir,
        inbox_dir,
        v42_env["index_dir"],
        server.index,
        server.git_sync_push,
        quarantine=server.quarantine,
        git_lock=server.GIT_LOCK,
        cfg_overrides={"llm_caller": fake_llm},
    )

    _queue_pending_turn(inbox_dir, 9, "We replaced FRP with Tailscale ingress permanently.")
    res = dw.run_dream(dry_run=False, as_of_date=datetime.date(2026, 12, 20))
    assert res["status"] == "ok"
    assert res["git"]["committed"] is True

    # Verify multi-line Git commit message preserves subject + per-card rationale body
    log_msg = subprocess.run(
        ["git", "log", "-1", "--pretty=%B"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    lines = [ln for ln in log_msg.splitlines() if ln.strip()]
    assert lines[0].startswith("dream: Adopt Tailscale private ingress")
    assert "tailscale-ingress" in log_msg
    assert "Adopted Tailscale + Caddy private HTTPS" in log_msg
    assert "Replaces legacy FRP port 7000 tunnel" in log_msg

    # Verify log.md also captures rationale and reverse supersedes still backfills obsolete card
    log_md = (repo_dir / "log.md").read_text(encoding="utf-8")
    assert "Adopted Tailscale + Caddy private HTTPS" in log_md
    legacy = server.index.get_card("legacy-gateway")
    assert legacy is not None
    assert legacy["superseded_by"] == "tailscale-ingress"


# ---------------- V3 (R3): L3 Recency Decay & L1 Pointer Slot Protection ----------------


def test_l3_recency_decay_and_l1_pointer_slot(v42_env: Dict[str, Any]) -> None:
    server = v42_env["server"]
    indexer = v42_env["indexer"]
    repo_dir: Path = v42_env["repo_dir"]

    # Direct unit test of recency formula
    today = datetime.date(2026, 12, 20)
    assert indexer.compute_l3_recency_factor("raw_pending", "2026-06-01", today=today) == 1.0
    assert indexer.compute_l3_recency_factor("raw_archive", "2026-12-20", today=today) == 1.0
    f_30d = indexer.compute_l3_recency_factor("raw_archive", "2026-11-20", today=today, half_life_days=30, decay_floor=0.55)
    f_90d = indexer.compute_l3_recency_factor("raw_archive", "2026-09-21", today=today, half_life_days=30, decay_floor=0.55)
    assert 0.75 <= f_30d <= 0.80
    assert 0.58 <= f_90d <= 0.63
    assert f_90d < f_30d < 1.0

    # Seed one L1 card + two raw turns (1 stale 90d archive, 1 fresh pending)
    _write_card(
        repo_dir,
        "concepts",
        "quantum-cache-policy",
        "Quantum Cache Policy",
        "Quantum cache policy governs eviction latency and warm shard allocation.",
    )
    server.index.rebuild(with_embeddings=True)

    # Index 90-day-old raw_archive turn with strong exact tokens
    old_turn = {
        "id": "old-arch-1",
        "received_at": "2026-09-20T09:00:00Z",
        "harness": "antigravity",
        "session_id": "sess-old-arch",
        "workspace": "d:/projects/DreamWiki",
        "user_input": "quantum cache policy eviction shard latency debug note",
        "assistant_output": "Investigated quantum cache policy eviction shard latency 90 days ago.",
    }
    server.index.index_raw_turn(old_turn, source_tier="raw_archive", source_ref="raw/2026-09/2026-09-20.jsonl", with_embeddings=True)

    # Explicit search_raw MUST NOT decay the 90-day archive item
    explicit_res = server.index.search_raw("quantum cache policy eviction shard latency", top_k=5, min_score=0.20)
    assert explicit_res["count"] >= 1
    explicit_score = explicit_res["items"][0]["score"]
    assert explicit_res["items"][0]["recency_factor"] == 1.0

    # Automatic /recall with include_raw="always" MUST decay the 90-day raw_archive item
    auto_res = server.index.recall(
        "quantum cache policy eviction shard latency",
        top_k=5,
        min_score=0.20,
        force=True,
        include_raw="always",
        as_of_date=today,
        recall_format="excerpt",
    )
    arch_hits = [r for r in auto_res["raw_items"] if r["tier"] == "raw_archive"]
    assert arch_hits
    assert arch_hits[0]["recency_factor"] < 0.65
    assert arch_hits[0]["score"] < explicit_score

    # L1 sovereign slot protection in _format_pointer_hint:
    # Even if 2 raw L3 hits outscore an L1 card, L1 gets at least 1 of the 2 pointer slots!
    fake_l1 = [
        {
            "slug": "quantum-cache-policy",
            "title": "Quantum Cache Policy",
            "tier": "L1_card",
            "score": 0.72,
            "verified_at": "2026-12-20",
            "is_stale": False,
            "trust": "self_conversation",
            "matched_heading": "",
        }
    ]
    fake_raw = [
        {
            "turn_uid": "raw-1",
            "tier": "raw_pending",
            "turn_date": "2026-12-20",
            "workspace": "DreamWiki",
            "content": "USER: high score pending hit one",
            "score": 0.91,
        },
        {
            "turn_uid": "raw-2",
            "tier": "raw_pending",
            "turn_date": "2026-12-20",
            "workspace": "DreamWiki",
            "content": "USER: high score pending hit two",
            "score": 0.88,
        },
    ]
    hint, surfaced_cards, surfaced_raws = server.index._format_pointer_hint(fake_l1, fake_raw, max_items=2, max_chars=320)
    assert len(surfaced_cards) == 1
    assert len(surfaced_raws) == 1
    assert "[[quantum-cache-policy]]" in hint


# ---------------- V4 (R4): 0-LLM Quantile X-Ray & Triple-AND Gate ----------------


def test_health_xray_quantile_and_triple_gate(v42_env: Dict[str, Any]) -> None:
    client: TestClient = v42_env["client"]
    server = v42_env["server"]
    repo_dir: Path = v42_env["repo_dir"]
    index_dir: Path = v42_env["index_dir"]
    health_xray = v42_env["health_xray"]

    # 1. Small-N corpus (2 cards) must run cleanly without ZeroDivisionError
    r_small = client.get("/audit/health")
    assert r_small.status_code == 200
    small_data = r_small.json()
    assert small_data["zero_llm"] is True
    assert small_data["duplicate_candidates"]["quantile_mode"] == "small_n_fallback"
    assert small_data["length_outliers"]["quantile_mode"] == "small_n_fallback"

    # 2. Build a 10-card corpus with:
    #    - 1 unlinked near-duplicate pair (dup-one & dup-two)
    #    - 1 already-linked near-duplicate pair (linked-a & linked-b -> must be excluded from duplicate candidates!)
    #    - 1 bloated IQR outlier card (bloated-spec > 3200 chars)
    #    - 1 orphan card (lonely-orphan)
    #    - L0 drift (dangling [[ghost-card]], unregistered cards, wrong declared count)
    dup_text = "Unified distributed GPU lease scheduler v2 orchestrates container VRAM quotas and eviction priority."
    _write_card(repo_dir, "concepts", "dup-one", "GPU Lease One", dup_text)
    _write_card(repo_dir, "concepts", "dup-two", "GPU Lease Two", dup_text + " Extra note.")
    _write_card(
        repo_dir,
        "concepts",
        "linked-a",
        "Linked Twin A",
        "Audio synthesis pipeline index tts resampling stability check twenty two khz.",
        related=["linked-b"],
        relations=[{"to": "linked-b", "type": "relates_to"}],
    )
    _write_card(
        repo_dir,
        "concepts",
        "linked-b",
        "Linked Twin B",
        "Audio synthesis pipeline index tts resampling stability check twenty two khz detailed.",
        related=["linked-a"],
        relations=[{"to": "linked-a", "type": "relates_to"}],
    )
    _write_card(
        repo_dir,
        "projects",
        "bloated-spec",
        "Bloated Monolith Card",
        "## Part 1\n" + ("Detailed architecture prose about monolith subsystems. " * 70),
        related=["alpha-core"],
    )
    _write_card(repo_dir, "ideas", "lonely-orphan", "Lonely Orphan Idea", "Completely isolated niche thought about solar sails.")
    for k in range(1, 5):
        _write_card(
            repo_dir,
            "concepts",
            f"steady-card-{k}",
            f"Steady Topic {k}",
            f"Steady distinct topic number {k} with unique domain vocabulary token_{k}_xyz.",
            related=["alpha-core"],
        )

    (repo_dir / "index.md").write_text(
        "# Memory Index\n\n> 当前覆盖 99 张卡片。\n\n## Core\n\n"
        "- [[alpha-core]]\n- [[dup-one]]\n- [[dup-two]]\n- [[linked-a]]\n- [[linked-b]]\n"
        "- [[bloated-spec]]\n- [[ghost-card]]\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "expand corpus"], cwd=str(repo_dir), check=True, capture_output=True)
    head_before = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True, check=True).stdout.strip()
    server.index.rebuild(with_embeddings=True)

    # Check X-Ray findings
    r_big = client.get("/audit/health?as_of_date=2026-12-20")
    assert r_big.status_code == 200
    data = r_big.json()

    # Unlinked duplicate pair caught; linked pair excluded!
    cand_pairs = {(c["slug_a"], c["slug_b"]) for c in data["duplicate_candidates"]["candidates"]}
    assert ("dup-one", "dup-two") in cand_pairs
    assert ("linked-a", "linked-b") not in cand_pairs
    assert data["duplicate_candidates"]["excluded_linked_high_sim"] >= 1

    # Bloated card caught by IQR/P90
    bloated_slugs = [b["slug"] for b in data["length_outliers"]["bloated_cards"]]
    assert "bloated-spec" in bloated_slugs
    assert "steady-card-1" not in bloated_slugs

    # Orphan + L0 drift caught
    orphan_slugs = [o["slug"] for o in data["orphan_l1_cards"]]
    assert "lonely-orphan" in orphan_slugs
    assert "ghost-card" in data["l0_audit"]["dangling_l0_links"]
    assert "lonely-orphan" in data["l0_audit"]["unregistered_l1_cards"]
    assert data["l0_audit"]["declared_count_mismatch"] is True
    assert len(data["section_audit_groups"]) >= 1

    # 3. Triple-AND Trigger Gate scenarios:
    # (a) Vacation / idle window: watermark 10 days ago, only 2 cards touched since watermark (< 8) -> BLOCKED
    health_xray.record_surgeon_watermark(index_dir, commit_sha=head_before, as_of_date=datetime.date(2026, 12, 10))
    _write_card(repo_dir, "concepts", "steady-card-1", "Steady Topic 1", "Updated steady topic 1 during vacation.")
    _write_card(repo_dir, "concepts", "steady-card-2", "Steady Topic 2", "Updated steady topic 2 during vacation.")
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "vacation tiny edits"], cwd=str(repo_dir), check=True, capture_output=True)
    server.index.rebuild(with_embeddings=True)

    gate_vac = client.get("/audit/health?as_of_date=2026-12-20").json()["trigger_gate"]
    assert gate_vac["cooldown_ok"] is True
    assert gate_vac["touched_l1_count"] == 2
    assert gate_vac["touched_ok"] is False
    assert gate_vac["should_trigger"] is False

    # (b) Touch 6 more cards (total 8 touched since watermark) but set cooldown to 1 day ago (< 3) -> BLOCKED
    for idx_c in ("steady-card-3", "steady-card-4", "dup-one", "dup-two", "linked-a", "linked-b"):
        _write_card(repo_dir, "concepts", idx_c, f"Updated {idx_c}", f"Substantive content update for {idx_c}.")
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "active week edits"], cwd=str(repo_dir), check=True, capture_output=True)
    server.index.rebuild(with_embeddings=True)

    health_xray.record_surgeon_watermark(index_dir, commit_sha=head_before, as_of_date=datetime.date(2026, 12, 19))
    gate_cool = client.get("/audit/health?as_of_date=2026-12-20").json()["trigger_gate"]
    assert gate_cool["cooldown_ok"] is False
    assert gate_cool["touched_l1_count"] == 8
    assert gate_cool["touched_ok"] is True
    assert gate_cool["should_trigger"] is False

    # (c) Set watermark 4 days ago with 8 touched cards + findings >= 1 -> TRIGGER ALLOWED!
    health_xray.record_surgeon_watermark(index_dir, commit_sha=head_before, as_of_date=datetime.date(2026, 12, 16))
    gate_go = client.get("/audit/health?as_of_date=2026-12-20").json()["trigger_gate"]
    assert gate_go["cooldown_ok"] is True
    assert gate_go["touched_ok"] is True
    assert gate_go["findings_ok"] is True
    assert gate_go["should_trigger"] is True

    # 4. Verify MCP `memory_audit_health` tool exposure & execution
    mcp_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tool_names = [t["name"] for t in mcp_list.json()["result"]["tools"]]
    assert "memory_audit_health" in tool_names

    mcp_call = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "memory_audit_health", "arguments": {}}},
    )
    assert mcp_call.status_code == 200
    mcp_payload = json.loads(mcp_call.json()["result"]["content"][0]["text"])
    assert mcp_payload["zero_llm"] is True
    assert "trigger_gate" in mcp_payload


# ---------------- V5 (R5): SQLite Telemetry, CTR & Zero-Privacy Baseline ----------------


def test_sqlite_telemetry_ctr_and_baseline(v42_env: Dict[str, Any]) -> None:
    client: TestClient = v42_env["client"]
    secret_query = "Alpha Core Engine SECRET_PRIVATE_PROMPT_XYZ987 deterministic recall"

    # Trigger 2 pointer recalls + 1 card read via HTTP + 1 card read via MCP
    r1 = client.post("/recall", json={"query": secret_query, "min_score": 0.20, "force": True, "recall_format": "pointer"})
    assert r1.status_code == 200
    assert any(it["slug"] == "alpha-core" for it in r1.json()["items"])

    r2 = client.post("/recall", json={"query": secret_query, "min_score": 0.20, "force": True, "recall_format": "pointer"})
    assert r2.status_code == 200

    c_read = client.get("/cards/alpha-core")
    assert c_read.status_code == 200

    mcp_read = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_read", "arguments": {"slug": "alpha-core"}}},
    )
    assert mcp_read.status_code == 200

    # Check telemetry summary
    tel_res = client.get("/audit/telemetry?days=7")
    assert tel_res.status_code == 200
    tel = tel_res.json()
    assert tel["zero_privacy_prose"] is True
    assert tel["recalls"]["active"] >= 2
    assert tel["recalls"]["pointer"] >= 2
    assert tel["recalls"]["latency_p95_ms"] >= tel["recalls"]["latency_p50_ms"] >= 0.0
    assert tel["card_stats"]["total_recall_hits"] >= 2
    assert tel["card_stats"]["total_read_hits"] >= 2
    assert tel["card_stats"]["overall_ctr"] > 0.0
    assert "SECRET_PRIVATE_PROMPT_XYZ987" not in json.dumps(tel)

    # Export & persist immutable zero-privacy baseline snapshot
    base_res = client.post("/audit/baseline", json={"days": 7, "save": True, "label": "day0"})
    assert base_res.status_code == 200
    base = base_res.json()
    assert base["schema_version"] == "dreamwiki.brain_baseline.v1"
    assert base["zero_privacy_prose"] is True
    assert base["corpus"]["active_l1_count"] >= 2
    assert "xray_summary" in base
    assert Path(base["saved_path"]).is_file()
    raw_json = Path(base["saved_path"]).read_text(encoding="utf-8")
    assert "SECRET_PRIVATE_PROMPT_XYZ987" not in raw_json
    assert "Old FRP reverse proxy setup" not in raw_json


def test_ctr_bounds_pulse_topic_hygiene_and_cycle_sample_guard(v42_env: Dict[str, Any]) -> None:
    """Regression test for live v4.2 scan fixes: bounded CTR, clean 72h pulse topics, and Gate 3 sample guard."""
    client: TestClient = v42_env["client"]
    server = v42_env["server"]
    indexer = v42_env["indexer"]

    # 1. Direct reads on un-recalled cards must NOT inflate overall_ctr / pointer_ctr above 1.0
    # Trigger 1 pointer recall hitting alpha-core, then read legacy-gateway (never recalled) 4 times
    # and alpha-core 3 times.
    r_ptr = client.post(
        "/recall",
        json={"query": "Alpha Core Engine deterministic recall", "min_score": 0.20, "force": True, "recall_format": "pointer"},
    )
    assert r_ptr.status_code == 200
    for _ in range(4):
        assert client.get("/cards/legacy-gateway").status_code == 200
    for _ in range(3):
        assert client.get("/cards/alpha-core").status_code == 200

    tel = client.get("/audit/telemetry?days=7").json()
    cs = tel["card_stats"]
    assert 0.0 <= cs["overall_ctr"] <= 1.0
    assert 0.0 <= cs["pointer_ctr"] <= 1.0
    assert cs["surfaced_read_hits"] <= cs["total_recall_hits"]
    assert cs["direct_read_hits"] >= 4
    assert cs["surfaced_read_hits"] + cs["direct_read_hits"] == cs["total_read_hits"]
    for card in cs["top_cards"]:
        assert 0.0 <= card["ctr"] <= 1.0

    # 2. _extract_raw_topic strips <USER_REQUEST> / <ADDITIONAL_METADATA> tags & get_recent_pulse prefers primary :c0 over :c1 continuation
    wrapped = (
        "[2026-12-20 antigravity/DreamWiki]\n"
        "User: <USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nCurrent time: 2026-12-20\n</ADDITIONAL_METADATA>\n"
        "Verify live v4.2 metabolism health\n"
        "</USER_REQUEST>\nAssistant: Checking now."
    )
    assert indexer.MemoryIndex._extract_raw_topic(wrapped) == "Verify live v4.2 metabolism health"

    long_user = "<USER_REQUEST>\nPrimary topic sentence for long prompt. " + ("detail words " * 120) + "\n</USER_REQUEST>"
    server.index.index_raw_turn(
        {
            "id": "turn-wrapped-long",
            "received_at": "2026-12-20T15:00:00Z",
            "harness": "antigravity",
            "session_id": "sess-clean-pulse",
            "workspace": "d:/projects/DreamWiki",
            "user_input": long_user,
            "assistant_output": "Acknowledged long wrapped request.",
        },
        source_tier="raw_pending",
        with_embeddings=False,
    )
    pulse = server.index.get_recent_pulse(
        hours=72,
        as_of_dt=datetime.datetime(2026, 12, 20, 16, 0, tzinfo=datetime.timezone.utc),
    )
    assert "<USER_REQUEST>" not in pulse["formatted"]
    assert "User (cont.):" not in pulse["formatted"]
    assert "Primary topic sentence for long prompt." in pulse["formatted"]

    # 3. Gate 3 audit_brain_cycle guards against cold-start n=1 baseline false REGRESSED alarms
    client_dir = str(Path(__file__).resolve().parents[2] / "client")
    if client_dir not in sys.path:
        sys.path.insert(0, client_dir)
    import audit_brain_cycle  # noqa: E402

    cold_baseline = {
        "schema_version": "dreamwiki.brain_baseline.v1",
        "captured_at": "2026-12-20T14:29:24+00:00",
        "label": "v42-day0",
        "corpus": {"active_l1_count": 60, "episode_count": 88, "orphan_l1_count": 0, "supersedes_count": 0, "l0_line_count": 104},
        "telemetry": {
            "recalls": {"active": 1, "l1_share": 1.0, "l3_share": 0.0, "latency_p50_ms": 51.0, "latency_p95_ms": 51.0},
            "card_stats": {"overall_ctr": 0.0, "pointer_ctr": 0.0},
        },
    }
    early_tel = {
        "recalls": {"active": 15, "l1_share": 0.36, "l3_share": 0.55, "latency_p50_ms": 82.3, "latency_p95_ms": 145.8},
        "card_stats": {"overall_ctr": 0.0, "pointer_ctr": 0.0},
    }
    healthy_corpus = {
        "corpus": {"active_l1_cards": 60, "episodes": 88, "orphan_l1_count": 0, "orphan_episode_count": 33, "orphan_episode_ratio": 0.375, "supersedes_edge_count": 0},
        "l0_audit": {"line_count": 104},
        "actionable_findings_count": 0,
    }
    rep_low = audit_brain_cycle.compare_brain_cycles(cold_baseline, early_tel, current_health=healthy_corpus, min_samples=20)
    assert rep_low["verdict"] == "insufficient_data"
    assert rep_low["warnings"] == []
    assert rep_low["notes"]

    # Structural regression (orphan L1 spike) still triggers REGRESSED even during low recall traffic
    broken_corpus = {
        **healthy_corpus,
        "corpus": {**healthy_corpus["corpus"], "orphan_l1_count": 4},
    }
    rep_struct = audit_brain_cycle.compare_brain_cycles(cold_baseline, early_tel, current_health=broken_corpus, min_samples=20)
    assert rep_struct["verdict"] == "regressed"
    assert any("Orphan L1" in w for w in rep_struct["warnings"])

