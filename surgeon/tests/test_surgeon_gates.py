"""Offline regression suite for DreamWiki v4.2.0 Deep Dream Surgeon & 3-Gate Verification Harness (P02).

Covers:
- V1 (R6): Clean-Room mount guard blocks `.gemini`/Hook/personal-memory mounts; triple-AND trigger
  gate skips idle/vacation windows without launching surgeon; MockSurgeonDriver writes ONLY to
  isolated `deep-dream/YYYY-MM-DD` branch while leaving `main` completely untouched.
- V2 (R7): `surgeon/skills/deep-dream/SKILL.md` exists with required ReAct sequence, 3 anti-bloat
  operations, red-lines, and `dreamwiki.gc_manifest.v1` contract fields.
- V3 (R8): Gate 1 blocks dropped hard-fact anchors (commands/ports/paths/red-lines), blocks
  unauthorized `wiki/profile/*` edits, blocks >15% blast radius, and accepts explicitly justified
  `dropped_facts`; Gate 2 shadow dual-index A/B `/recall` catches recall regressions (dropped hit
  or score drop > 0.12) and passes clean merges with canonical redirect.
- V4 (R9): Gate 3 `client/audit_brain_cycle.py` computes accurate 7-day CTR / L1-L3 share /
  latency / corpus deltas with zero private prose exported.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = REPO_ROOT / "server"
SURGEON_DIR = REPO_ROOT / "surgeon"
CLIENT_DIR = REPO_ROOT / "client"
for p in (str(REPO_ROOT), str(SERVER_DIR), str(SURGEON_DIR), str(CLIENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import audit_brain_cycle  # noqa: E402
from embeddings import EmbeddingProvider  # noqa: E402
from indexer import render_markdown_card  # noqa: E402
from runner import (  # noqa: E402
    AgyClaudeDriver,
    CleanRoomViolationError,
    MockSurgeonDriver,
    PluggableCliDriver,
    run_deep_dream_cycle,
    validate_clean_room_mounts,
)
from verify_gates import (  # noqa: E402
    extract_golden_queries_from_transcripts,
    extract_hard_fact_anchors,
    run_all_gates,
    run_shadow_recall_diff,
    run_structure_and_fact_gate,
)


class DeterministicTokenProvider(EmbeddingProvider):
    provider_kind = "deterministic_surgeon_test"

    def __init__(self, dim: int = 32) -> None:
        super().__init__(model_name="Qwen3-Embedding-0.6B-Q8_0")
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


def _write_card(
    repo: Path,
    cat: str,
    slug: str,
    title: str,
    body: str,
    *,
    status: str = "active",
    superseded_by: str | None = None,
    relations: List[Dict[str, str]] | None = None,
) -> Path:
    meta: Dict[str, Any] = {
        "title": title,
        "status": status,
        "scope": "global",
        "trust": "self_conversation",
        "volatility": "evolving",
        "verified_at": "2026-12-20",
        "updated": "2026-12-20",
        "valid_from": "2026-12-20",
        "superseded_by": superseded_by,
        "tags": [cat],
        "related": [],
    }
    if relations:
        meta["relations"] = relations
    p = repo / "wiki" / cat / f"{slug}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown_card(meta, body), encoding="utf-8", newline="\n")
    return p


def _create_seed_repo(repo_dir: Path, extra_cards: int = 12) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("wiki/profile", "wiki/ideas", "wiki/concepts", "wiki/projects", "wiki/decisions", "episodes"):
        (repo_dir / sub).mkdir(parents=True, exist_ok=True)

    _write_card(
        repo_dir,
        "profile",
        "owner-rules",
        "Owner Core Rules",
        "NEVER expose private LAN memory hub without token.",
    )
    _write_card(
        repo_dir,
        "projects",
        "embed-gpu-node",
        "Windows GPU Embedding Node",
        (
            "Runs `llama-server --embeddings --pooling last` on `192.168.1.50:8790` with `v4.0.0`.\n"
            "Config lives at `client/embed-win/install_win_embed.ps1`.\n"
            "NEVER mix different GGUF pooling modes across failover nodes.\n"
            "Timeout budget is 300ms connect and 30s cooldown."
        ),
    )
    _write_card(
        repo_dir,
        "projects",
        "embed-gpu-node-dup",
        "Windows GPU Embed Duplicate",
        (
            "Duplicate note for Windows GPU Embedding Node running on `192.168.1.50:8790`.\n"
            "Verify parity via `client/embed-win/verify_embed_parity.py` with cosine > 0.999."
        ),
    )

    l0_lines = [
        "# Memory Index",
        "",
        "## Core",
        "- [[owner-rules]] — Owner Core Rules",
        "- [[embed-gpu-node]] — Windows GPU Embedding Node",
        "- [[embed-gpu-node-dup]] — Duplicate GPU Embed Note",
    ]
    for i in range(1, extra_cards + 1):
        slug = f"steady-domain-{i:02d}"
        _write_card(
            repo_dir,
            "concepts",
            slug,
            f"Steady Domain {i}",
            f"Distinct architecture domain {i} covering module_{i}_alpha and protocol_{i}_beta.",
        )
        l0_lines.append(f"- [[{slug}]] — Steady Domain {i}")

    (repo_dir / "index.md").write_text("\n".join(l0_lines) + "\n", encoding="utf-8")
    (repo_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    st = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo_dir), capture_output=True, text=True).stdout.strip()
    if st:
        subprocess.run(["git", "commit", "-m", "seed brain"], cwd=str(repo_dir), check=True, capture_output=True)


# ---------------- V1 (R6): Clean-Room Mount Guard & Triple-AND Gate ----------------


def test_clean_room_mount_guard_blocks_host_hooks(tmp_path: Path) -> None:
    safe_work = tmp_path / "surgeon_scratch"
    safe_work.mkdir()

    # Valid isolated mounts pass
    ok_mounts = validate_clean_room_mounts(
        [f"{safe_work}:/workspace", "surgeon_auth:/tmp/surgeon_home"],
        extra_env={"AGY_DISABLE_HOST_HOOKS": "1"},
    )
    assert len(ok_mounts) == 2

    # Forbidden host paths MUST raise CleanRoomViolationError
    forbidden_specs = [
        "C:/Users/keke/.gemini/config:/tmp/cfg",
        "/home/user/.gemini:/mnt/g",
        "/home/user/.pi:/mnt/pi",
        "/home/user/.codex:/mnt/codex",
        "/srv/personal-memory:/workspace",
        "/var/run/docker.sock:/var/run/docker.sock",
        "/home/user/.ssh:/mnt/ssh",
        "C:/Users:/mnt/users",
    ]
    for bad in forbidden_specs:
        with pytest.raises(CleanRoomViolationError):
            validate_clean_room_mounts([bad])

    # Disabling AGY_DISABLE_HOST_HOOKS must raise
    with pytest.raises(CleanRoomViolationError):
        validate_clean_room_mounts([f"{safe_work}:/workspace"], extra_env={"AGY_DISABLE_HOST_HOOKS": "0"})

    # AgyClaudeDriver and PluggableCliDriver build valid Clean-Room commands
    agy_drv = AgyClaudeDriver(model="claude-opus-5-5-high", hub_url="http://192.168.1.100:8788", docker_network="host")
    agy_cmd = agy_drv.build_docker_command(safe_work, "test prompt")
    assert "AGY_DISABLE_HOST_HOOKS=1" in agy_cmd
    assert "surgeon_auth:/tmp/surgeon_home" in agy_cmd
    assert "--network" in agy_cmd and "host" in agy_cmd
    assert "--dangerously-skip-permissions" in agy_cmd
    assert "--output-format" in agy_cmd and "json" in agy_cmd
    assert "claude-opus-5-5-high" in agy_cmd
    assert "--cap-drop=ALL" in agy_cmd

    pi_drv = PluggableCliDriver("pi", hub_url="http://192.168.1.100:8788")
    pi_cmd = pi_drv.build_docker_command(safe_work, "test prompt")
    assert "pi" in pi_cmd and "AGY_DISABLE_HOST_HOOKS=1" in pi_cmd
    assert "surgeon_auth:/tmp/surgeon_home" in pi_cmd


def test_triple_gate_skips_idle_vacation_window(tmp_path: Path) -> None:
    repo = tmp_path / "origin_brain"
    _create_seed_repo(repo, extra_cards=10)
    called = {"count": 0}

    def should_not_run(work_repo: Path, xray: Dict[str, Any], mpath: Path) -> Dict[str, Any]:
        called["count"] += 1
        return {}

    closed_xray = {
        "trigger_gate": {
            "should_trigger": False,
            "reasons": ["touched_l1_below_threshold(2<8)"],
            "cooldown_ok": True,
            "touched_ok": False,
            "findings_ok": True,
        }
    }
    res = run_deep_dream_cycle(
        source_repo=str(repo),
        driver=MockSurgeonDriver(apply_fn=should_not_run),
        xray_report=closed_xray,
        force=False,
        dry_run=True,
    )
    assert res["status"] == "skipped_by_gate"
    assert called["count"] == 0
    assert "touched_l1_below_threshold(2<8)" in res["reasons"]


# ---------------- V2 (R7): Skill File & Contract Verification ----------------


def test_deep_dream_skill_contract_present() -> None:
    skill_file = SURGEON_DIR / "skills" / "deep-dream" / "SKILL.md"
    assert skill_file.is_file()
    text = skill_file.read_text(encoding="utf-8")
    assert "name: deep-dream" in text
    assert "dreamwiki-ro" in text
    assert "wiki/profile/" in text
    assert "15%" in text
    assert "dreamwiki.gc_manifest.v1" in text
    assert "dropped_facts" in text
    assert "deferred_profile_proposals" in text


# ---------------- V3 (R8): Gate 1 Hard Facts & Blast Radius + Gate 2 Shadow Diff ----------------


def test_gate1_blocks_dropped_hard_facts_and_blast_limit(tmp_path: Path) -> None:
    before = tmp_path / "before"
    after = tmp_path / "after"
    _create_seed_repo(before, extra_cards=12)
    _create_seed_repo(after, extra_cards=12)

    # Verify anchor extractor captures command, port, path, metric, and redline
    sample = (before / "wiki/projects/embed-gpu-node.md").read_text(encoding="utf-8")
    anchors = extract_hard_fact_anchors(sample)
    assert any("llama-server" in c for c in anchors["commands"])
    assert any("192.168.1.50:8790" in u for u in anchors["urls_ports"])
    assert any("install_win_embed.ps1" in p for p in anchors["paths"])
    assert any("300ms" in m for m in anchors["metrics_versions"])
    assert len(anchors["redlines"]) >= 1

    # 1. Silently dropping hard facts (port, command, negative redline) MUST fail Gate 1
    _write_card(
        after,
        "projects",
        "embed-gpu-node",
        "Windows GPU Embedding Node",
        "We run a local embedding server on Windows for fast search.",
    )
    g1_fail = run_structure_and_fact_gate(before, after, max_blast_ratio=0.15)
    assert g1_fail["passed"] is False
    rules = {v["rule"] for v in g1_fail["violations"]}
    assert "dropped_hard_facts" in rules
    assert len(g1_fail["dropped_unaccounted_facts"]) >= 3

    # 2. Unauthorized edit under wiki/profile/* MUST fail Gate 1
    _create_seed_repo(after, extra_cards=12)
    _write_card(after, "profile", "owner-rules", "Owner Core Rules", "Modified profile without approval. NEVER expose private LAN memory hub without token.")
    g1_prof = run_structure_and_fact_gate(before, after, max_blast_ratio=0.15)
    assert g1_prof["passed"] is False
    assert any(v["rule"] == "profile_isolation" for v in g1_prof["violations"])

    # 3. Exceeding 15% blast radius (modifying 4 of 15 L1 cards = 26.7%) MUST fail Gate 1
    _create_seed_repo(after, extra_cards=12)
    for i in range(1, 5):
        slug = f"steady-domain-{i:02d}"
        _write_card(
            after,
            "concepts",
            slug,
            f"Steady Domain {i}",
            f"Distinct architecture domain {i} covering module_{i}_alpha and protocol_{i}_beta. Extra note.",
        )
    g1_blast = run_structure_and_fact_gate(before, after, max_blast_ratio=0.15)
    assert g1_blast["passed"] is False
    assert any(v["rule"] == "blast_radius_exceeded" for v in g1_blast["violations"])


def test_gate2_detects_shadow_recall_regression(tmp_path: Path) -> None:
    before = tmp_path / "before"
    after = tmp_path / "after"
    _create_seed_repo(before, extra_cards=12)
    _create_seed_repo(after, extra_cards=12)
    provider = DeterministicTokenProvider()

    golden = [
        {"id": "q01", "query": "Windows GPU Embedding Node llama-server 192.168.1.50:8790 pooling last"},
        {"id": "q02", "query": "Steady Domain 1 module_1_alpha protocol_1_beta"},
    ]

    # Case A: Bad surgery wipes key terms from embed-gpu-node -> Gate 2 MUST flag regression!
    _write_card(
        after,
        "projects",
        "embed-gpu-node",
        "Generic Hardware Note",
        "General personal computer thoughts about desk ergonomics and lighting.",
    )
    g2_bad = run_shadow_recall_diff(before, after, golden, embed_provider=provider, max_score_drop=0.12)
    assert g2_bad["passed"] is False
    assert g2_bad["regression_count"] >= 1
    assert g2_bad["regressions"][0]["id"] == "q01"

    # Case B: High-quality merge of embed-gpu-node-dup into embed-gpu-node -> Gate 1 + Gate 2 BOTH PASS!
    _create_seed_repo(after, extra_cards=12)
    _write_card(
        after,
        "projects",
        "embed-gpu-node",
        "Windows GPU Embedding Node",
        (
            "Runs `llama-server --embeddings --pooling last` on `192.168.1.50:8790` with `v4.0.0`.\n"
            "Config lives at `client/embed-win/install_win_embed.ps1`.\n"
            "Verify parity via `client/embed-win/verify_embed_parity.py` with cosine > 0.999.\n"
            "NEVER mix different GGUF pooling modes across failover nodes.\n"
            "Timeout budget is 300ms connect and 30s cooldown."
        ),
        relations=[{"to": "embed-gpu-node-dup", "type": "supersedes"}],
    )
    _write_card(
        after,
        "projects",
        "embed-gpu-node-dup",
        "Windows GPU Embed Duplicate",
        "Merged into [[embed-gpu-node]].",
        status="abandoned",
        superseded_by="embed-gpu-node",
    )
    manifest = {
        "schema_version": "dreamwiki.gc_manifest.v1",
        "operations": [
            {
                "op": "merge",
                "targets": ["embed-gpu-node", "embed-gpu-node-dup"],
                "canonical": "embed-gpu-node",
                "rationale": "Merged duplicate GPU embedding node notes while preserving all hard facts",
            }
        ],
        "dropped_facts": [],
    }
    both = run_all_gates(before, after, manifest=manifest, golden_queries=golden, embed_provider=provider, max_blast_ratio=0.15)
    assert both["gate1"]["passed"] is True
    assert both["gate2"]["passed"] is True
    assert both["passed"] is True


# ---------------- V1 + V3 + V4 (R6, R8, R9): End-to-End Mock Surgeon & Gate 3 Cycle Audit ----------------


def test_end_to_end_mock_surgeon_and_cycle_audit(tmp_path: Path) -> None:
    origin_repo = tmp_path / "origin_brain"
    _create_seed_repo(origin_repo, extra_cards=14)
    origin_head_before = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(origin_repo), capture_output=True, text=True, check=True
    ).stdout.strip()

    # Extract sanitized golden queries from synthetic AGY transcript
    brain_logs = tmp_path / "agy_brain" / "conv-001" / ".system_generated" / "logs"
    brain_logs.mkdir(parents=True)
    transcript = brain_logs / "transcript.jsonl"
    transcript.write_text(
        "\n".join(
            [
                json.dumps({"type": "USER_INPUT", "content": "Check Windows GPU Embedding Node llama-server 192.168.1.50:8790 pooling last"}),
                json.dumps({"type": "SYSTEM_MESSAGE", "content": "[MemPtr] [[embed-gpu-node]] Windows GPU Embedding Node (0.88 @2026-12-20) -> memory_read('embed-gpu-node')"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    gq = extract_golden_queries_from_transcripts(tmp_path / "agy_brain", days=7, output_path=tmp_path / "golden_queries.json")
    assert gq["count"] == 1
    assert gq["queries"][0]["expected_slugs"] == ["embed-gpu-node"]

    # End-to-end MockSurgeonDriver merge on isolated branch
    def mock_merge(work_repo: Path, xray: Dict[str, Any], manifest_out: Path) -> Dict[str, Any]:
        _write_card(
            work_repo,
            "projects",
            "embed-gpu-node",
            "Windows GPU Embedding Node",
            (
                "Runs `llama-server --embeddings --pooling last` on `192.168.1.50:8790` with `v4.0.0`.\n"
                "Config lives at `client/embed-win/install_win_embed.ps1`.\n"
                "Verify parity via `client/embed-win/verify_embed_parity.py` with cosine > 0.999.\n"
                "NEVER mix different GGUF pooling modes across failover nodes.\n"
                "Timeout budget is 300ms connect and 30s cooldown."
            ),
            relations=[{"to": "embed-gpu-node-dup", "type": "supersedes"}],
        )
        _write_card(
            work_repo,
            "projects",
            "embed-gpu-node-dup",
            "Windows GPU Embed Duplicate",
            "Merged into [[embed-gpu-node]].",
            status="abandoned",
            superseded_by="embed-gpu-node",
        )
        return {
            "schema_version": "dreamwiki.gc_manifest.v1",
            "operations": [
                {
                    "op": "merge",
                    "targets": ["embed-gpu-node", "embed-gpu-node-dup"],
                    "canonical": "embed-gpu-node",
                    "rationale": "Consolidated duplicate GPU embed cards",
                }
            ],
            "dropped_facts": [],
            "deferred_profile_proposals": [],
            "summary": "Merged embed-gpu-node-dup into embed-gpu-node",
        }

    open_xray = {"trigger_gate": {"should_trigger": True, "reasons": ["all_gates_satisfied"]}}
    run_res = run_deep_dream_cycle(
        source_repo=str(origin_repo),
        driver=MockSurgeonDriver(apply_fn=mock_merge),
        xray_report=open_xray,
        golden_queries=gq["queries"],
        embed_provider=DeterministicTokenProvider(),
        output_dir=tmp_path / "surgeon_out",
        run_date="2026-12-20",
        dry_run=True,
    )
    assert run_res["status"] == "passed_ready_for_review"
    assert run_res["branch"] == "deep-dream/2026-12-20"
    assert run_res["committed"] is True
    assert run_res["gates_passed"] is True
    assert Path(run_res["artifacts"]["manifest_path"]).is_file()
    assert Path(run_res["artifacts"]["review_report_path"]).is_file()

    # Origin `main` MUST remain 100% untouched!
    origin_head_after = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(origin_repo), capture_output=True, text=True, check=True
    ).stdout.strip()
    assert origin_head_after == origin_head_before

    # Gate 3: 7-day cycle comparator (`client/audit_brain_cycle.py`)
    baseline_snap = {
        "schema_version": "dreamwiki.brain_baseline.v1",
        "captured_at": "2026-12-20T00:00:00+00:00",
        "label": "day0",
        "zero_privacy_prose": True,
        "corpus": {
            "active_l1_count": 60,
            "episode_count": 40,
            "orphan_l1_count": 5,
            "supersedes_count": 0,
            "l0_line_count": 134,
        },
        "telemetry": {
            "recalls": {
                "active": 100,
                "l1_share": 0.30,
                "l3_share": 0.70,
                "latency_p50_ms": 14.0,
                "latency_p95_ms": 38.0,
            },
            "card_stats": {"overall_ctr": 0.12, "pointer_ctr": 0.15},
        },
    }
    b_path = tmp_path / "day0_baseline.json"
    b_path.write_text(json.dumps(baseline_snap), encoding="utf-8")
    loaded = audit_brain_cycle.load_baseline_snapshot(b_path)

    cur_tel = {
        "recalls": {
            "active": 120,
            "l1_share": 0.68,
            "l3_share": 0.32,
            "latency_p50_ms": 12.5,
            "latency_p95_ms": 31.0,
        },
        "card_stats": {"overall_ctr": 0.28, "pointer_ctr": 0.31},
    }
    cur_health = {
        "corpus": {
            "active_l1_cards": 57,
            "episodes": 47,
            "orphan_l1_count": 1,
            "orphan_episode_count": 0,
            "orphan_episode_ratio": 0.0,
            "supersedes_edge_count": 4,
        },
        "l0_audit": {"line_count": 128},
        "actionable_findings_count": 1,
    }
    cycle_rep = audit_brain_cycle.compare_brain_cycles(loaded, cur_tel, current_health=cur_health)
    assert cycle_rep["zero_privacy_prose"] is True
    assert cycle_rep["verdict"] == "improved"
    assert cycle_rep["recall_deltas"]["l3_share_delta"] == pytest.approx(-0.38, abs=0.001)
    assert cycle_rep["recall_deltas"]["overall_ctr_delta"] == pytest.approx(0.16, abs=0.001)
    assert cycle_rep["corpus_deltas"]["supersedes_delta"] == 4
    assert cycle_rep["corpus_deltas"]["orphan_l1_delta"] == -4


def test_rem_sparks_manifest_and_inspire_cap(tmp_path: Path) -> None:
    """R9 (v4.4): Gate 1 enforces <=3 new inspires edges per cycle and validates cross_pollination_sparks manifest entries."""
    skill_text = (SURGEON_DIR / "skills" / "deep-dream" / "SKILL.md").read_text(encoding="utf-8")
    assert "cross_pollination_sparks" in skill_text
    assert "dreamwiki-ro sparks" in skill_text
    assert "l0_summary" in skill_text

    before = tmp_path / "before_rem"
    after = tmp_path / "after_rem"
    _create_seed_repo(before, extra_cards=18)
    _create_seed_repo(after, extra_cards=18)

    # 1. Adding 2 controlled inspires edges with valid cross_pollination_sparks PASSES Gate 1
    _write_card(
        after,
        "concepts",
        "steady-domain-01",
        "Steady Domain 1",
        "Distinct architecture domain 1 covering module_1_alpha and protocol_1_beta.",
        relations=[
            {"to": "steady-domain-02", "type": "inspires"},
            {"to": "steady-domain-03", "type": "inspires"},
        ],
    )
    valid_manifest = {
        "schema_version": "dreamwiki.gc_manifest.v1",
        "operations": [],
        "dropped_facts": [],
        "cross_pollination_sparks": [
            {
                "source_slug": "steady-domain-01",
                "target_slug": "steady-domain-02",
                "spark_digest": "Cross-domain analogy from spark buoy",
                "insight": "Protocol 1 retry curve maps directly to domain 2 scheduling.",
                "action_taken": "added_inspires_edge",
            }
        ],
    }
    g1_ok = run_structure_and_fact_gate(before, after, manifest=valid_manifest, max_blast_ratio=0.15)
    assert g1_ok["passed"] is True
    assert len(g1_ok["new_inspire_edges"]) == 2
    assert g1_ok["cross_pollination_sparks_count"] == 1

    # 2. Adding 4 new inspires edges exceeds the <=3 cap and FAILS Gate 1
    _write_card(
        after,
        "concepts",
        "steady-domain-01",
        "Steady Domain 1",
        "Distinct architecture domain 1 covering module_1_alpha and protocol_1_beta.",
        relations=[
            {"to": "steady-domain-02", "type": "inspires"},
            {"to": "steady-domain-03", "type": "inspires"},
            {"to": "steady-domain-04", "type": "inspires"},
            {"to": "steady-domain-05", "type": "inspires"},
        ],
    )
    g1_cap = run_structure_and_fact_gate(before, after, manifest=valid_manifest, max_blast_ratio=0.15)
    assert g1_cap["passed"] is False
    assert any(v["rule"] == "rem_inspire_edge_cap_exceeded" for v in g1_cap["violations"])

    # 3. Unknown slug inside cross_pollination_sparks FAILS Gate 1
    bad_manifest = {
        "schema_version": "dreamwiki.gc_manifest.v1",
        "cross_pollination_sparks": [
            {"source_slug": "steady-domain-01", "target_slug": "nonexistent-slug", "insight": "Hallucinated link"}
        ],
    }
    _create_seed_repo(after, extra_cards=18)
    g1_bad_sp = run_structure_and_fact_gate(before, after, manifest=bad_manifest, max_blast_ratio=0.15)
    assert g1_bad_sp["passed"] is False
    assert any(v["rule"] == "invalid_cross_pollination_sparks" for v in g1_bad_sp["violations"])


def test_gate2_allows_retired_card_weak_noise_drop(tmp_path: Path) -> None:
    """Gate 2 does not block when an intentionally superseded card stops matching an unrelated weak (<0.62) query."""
    before = tmp_path / "before_ret"
    after = tmp_path / "after_ret"
    _create_seed_repo(before, extra_cards=12)
    _create_seed_repo(after, extra_cards=12)
    provider = DeterministicTokenProvider()

    _write_card(
        after,
        "projects",
        "embed-gpu-node-dup",
        "Windows GPU Embed Duplicate",
        "Superseded by [[embed-gpu-node]].",
        status="abandoned",
        superseded_by="embed-gpu-node",
    )
    # Weak marginal query hitting only the retired card (<0.62) with a different expected_slug
    golden = [
        {"id": "q_weak", "query": "verify_embed_parity duplicate miscellaneous audio reel", "expected_slugs": ["steady-domain-01"]}
    ]
    g2 = run_shadow_recall_diff(
        before,
        after,
        golden,
        embed_provider=provider,
        hit_threshold=0.25,
        retired_strong_threshold=0.95,
    )
    assert g2["passed"] is True


