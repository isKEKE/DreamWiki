"""Comprehensive offline regression tests for DreamWiki Causal Evaluation Harness (Wave 1)."""

from __future__ import annotations

import datetime
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SERVER_DIR = REPO_ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from eval.auditor import audit_run  # noqa: E402
from eval.cli import main as cli_main  # noqa: E402
from eval.diff import compare_runs, render_diff_markdown  # noqa: E402
from eval.profiles import (  # noqa: E402
    ModelSlotConfig,
    load_engine_profile,
    load_model_profile,
)
from eval.providers import OpenAICompatProvider, build_provider  # noqa: E402
from eval.report import aggregate_run_report  # noqa: E402
from eval.runner import EvalRunner, load_scenarios  # noqa: E402
from eval.sandbox import IsolatedSandbox  # noqa: E402
from eval.trace import (  # noqa: E402
    BlobStore,
    CausalTraceWriter,
    detect_unredacted_secrets,
    sanitize_payload,
)


def _scenario_path(name: str) -> str:
    return str(REPO_ROOT / "eval" / "scenarios" / f"{name}.yaml")


def test_sandbox_or_replay_or_provider_isolation_clock_and_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V2 (R1, R2, R3): Physical isolation, virtual clock, OpenAI-compat retry, and Frozen Brain Replay."""
    # 1. Verify IsolatedSandbox starts cleanly with SCHEMA.md only (no wiki-template example cards)
    sb_dir = tmp_path / "sb_unit"
    trace = CausalTraceWriter(sb_dir / "trace.jsonl")
    blobs = BlobStore(sb_dir / "blobs")
    profile_v3 = load_engine_profile("v3_full")
    sandbox = IsolatedSandbox(
        run_dir=sb_dir,
        engine_profile=profile_v3,
        trace=trace,
        blobs=blobs,
        schema_src=REPO_ROOT / "wiki-template" / "SCHEMA.md",
        use_real_embeddings=False,
    )

    iso = sandbox.isolation_proof()
    assert iso["uses_host_gemini_config"] is False
    assert iso["uses_host_memory_repo"] is False
    assert iso["has_zero_remotes"] is True
    assert iso["git_remotes"] == []
    assert (sandbox.repo_dir / "SCHEMA.md").is_file()
    assert not (sandbox.repo_dir / "wiki" / "concepts" / "always-on-agents.md").exists()
    assert not (sandbox.repo_dir / "wiki" / "profile" / "preferences.md").exists()

    # 2. Verify virtual clock as_of_date + read-side governance ablation toggles on MemoryIndex
    seed_ev, idx_ev = sandbox.seed_card(
        scenario_id="unit_clock",
        step_id="s1",
        virtual_date="2026-01-01",
        card_spec={
            "category": "decisions",
            "slug": "unit-volatile-card",
            "title": "HyperSDK Streaming Constraint",
            "content": "HyperSDK v1.2 lacks Windows bidirectional streaming support.",
            "status": "exploring",
            "scope": "global",
            "trust": "self_conversation",
            "volatility": "volatile",
            "verified_at": "2026-01-01",
            "tags": ["hypersdk", "streaming"],
        },
    )
    assert seed_ev.startswith("ev-") and idx_ev.startswith("ev-")

    # Day 0 (2026-01-01): freshness == 1.0, not stale
    card_day0 = sandbox.index.get_card("unit-volatile-card", as_of_date=datetime.date(2026, 1, 1))
    assert card_day0 is not None
    assert card_day0["age_days"] == 0
    assert card_day0["freshness_factor"] == 1.0
    assert card_day0["is_stale"] is False

    # Day 90 (2026-04-01): volatile half-life == 0.875, stale == True
    card_day90 = sandbox.index.get_card("unit-volatile-card", as_of_date=datetime.date(2026, 4, 1))
    assert card_day90 is not None
    assert card_day90["age_days"] == 90
    assert abs(card_day90["freshness_factor"] - 0.875) < 0.002
    assert card_day90["is_stale"] is True

    stale_day0 = sandbox.index.get_stale_cards(as_of_date=datetime.date(2026, 1, 1))
    stale_day90 = sandbox.index.get_stale_cards(as_of_date=datetime.date(2026, 4, 1))
    assert stale_day0["count"] == 0
    assert stale_day90["count"] == 1

    # Recall on Day 90 with decay+JIT enabled vs disabled
    rec_on = sandbox.index.recall(
        "HyperSDK Windows bidirectional streaming",
        as_of_date=datetime.date(2026, 4, 1),
        apply_freshness_decay=True,
        include_jit_hints=True,
        force=True,
    )
    assert rec_on["as_of_date"] == "2026-04-01"
    assert rec_on["items"][0]["freshness_factor"] < 0.90
    assert "STALE VOLATILE" in rec_on["formatted_hint"]

    rec_off = sandbox.index.recall(
        "HyperSDK Windows bidirectional streaming",
        as_of_date=datetime.date(2026, 4, 1),
        apply_freshness_decay=False,
        include_jit_hints=False,
        force=True,
    )
    assert rec_off["items"][0]["freshness_factor"] == 1.0
    assert "STALE VOLATILE" not in rec_off["formatted_hint"]
    assert "Epistemic Caution" not in rec_off["formatted_hint"]

    # 3. Verify OpenAICompatProvider call-time env lookup, safe serialization, and HTTP 400 retry
    fake_secret = "sk-unitTestKeyNotReal9876543210abcd"
    monkeypatch.setenv("EVAL_TEST_DUMMY_KEY", fake_secret)
    slot = ModelSlotConfig(
        provider="openai_compat",
        model="test-model-v1",
        api_base="https://api.example.test/v1",
        api_key_env="EVAL_TEST_DUMMY_KEY",
        reasoning_effort="low",
        temperature=0.0,
    )
    safe_slot = slot.to_safe_dict()
    assert safe_slot["api_key_env"] == "EVAL_TEST_DUMMY_KEY"
    assert safe_slot["api_key_configured"] is True
    assert fake_secret not in json.dumps(safe_slot)

    seen_payloads: list[Dict[str, Any]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == f"Bearer {fake_secret}"
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                400,
                text='{"error": "unsupported parameter: reasoning_effort and response_format"}',
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": '{"ok": true, "verdict": "PASS"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
            },
        )

    provider = OpenAICompatProvider(slot, transport=httpx.MockTransport(_mock_handler))
    res = provider.complete_json("Return JSON.", "Test payload")
    assert len(seen_payloads) == 2
    assert "reasoning_effort" in seen_payloads[0]
    assert "reasoning_effort" not in seen_payloads[1]
    assert "response_format" not in seen_payloads[1]
    assert res.parsed_json == {"ok": True, "verdict": "PASS"}
    assert res.usage["total_tokens"] == 145

    # Verify build_provider instantiates builtin model profile slots cleanly
    mock_prof = load_model_profile("offline_mock")
    assert build_provider(mock_prof.consumer).slot.provider == "mock"

    # 4. Verify Frozen Brain Replay (0 Dream calls, read-side ablation, VERIFIED audit)
    runs_dir = tmp_path / "runs"
    runner = EvalRunner(repo_root=REPO_ROOT, runs_dir=runs_dir, use_real_embeddings=False)
    src_out = runner.run(
        engine_profile="v3_full",
        model_profile="offline_mock",
        scenario_paths=[
            _scenario_path("01_explicit_supersede"),
            _scenario_path("03_stale_volatile_jit"),
        ],
        run_id="src-v3",
    )
    assert src_out["report"]["metrics"]["overall_pass_rate"]["value"] == 1.0
    assert src_out["report"]["totals"]["dream_count"] == 1

    replay_out = runner.replay(
        source_run_dir=Path(src_out["run_dir"]),
        engine_profile="v2_no_gov",
        model_profile="offline_mock",
        run_id="replay-read-ablation",
    )
    assert replay_out["manifest"]["mode"] == "replay"
    assert replay_out["manifest"]["source_run_id"] == "src-v3"
    assert replay_out["report"]["totals"]["dream_count"] == 0
    # Under v2_no_gov read ablation, JIT fails on scenario 03 while frozen brain stays untouched
    assert replay_out["report"]["metrics"]["jit_trigger_rate"]["value"] == 0.0

    replay_audit = audit_run(Path(replay_out["run_dir"]), write_files=True)
    assert replay_audit["verdict"] == "VERIFIED", f"Unexpected replay audit findings: {replay_audit['findings']}"


def test_trace_report_diff_or_redaction_integrity(tmp_path: Path) -> None:
    """V4 (R4, R8): Causal DAG parent integrity, aggressive BlobStore redaction, and zero-floating-number report."""
    trace_path = tmp_path / "trace.jsonl"
    writer = CausalTraceWriter(trace_path)

    ev1 = writer.emit(
        event_type="E1_SEED",
        scenario_id="s_dag",
        step_id="s1",
        virtual_date="2026-01-01",
        parent_ids=[],
        payload={"slug": "alpha"},
    )
    assert ev1 == "ev-0001"

    # Dangling parent_id MUST raise ValueError
    with pytest.raises(ValueError, match="parent"):
        writer.emit(
            event_type="E4_RECALL",
            scenario_id="s_dag",
            step_id="s2",
            virtual_date="2026-01-02",
            parent_ids=["ev-9999"],
            payload={"query": "alpha"},
        )

    # BlobStore redacts secret keys & inline tokens before hashing/writing
    blobs = BlobStore(tmp_path / "blobs")
    raw_secret_payload = {
        "api_key": "sk-superSecretKey1234567890abcdef",
        "headers": {"Authorization": "Bearer secret-bearer-token-99999"},
        "api_key_env": "GEMINI_API_KEY",
        "total_tokens": 321,
        "text": "Leaked key AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz12345 and ghp_1234567890abcdefghij123456",
    }
    sanitized = sanitize_payload(raw_secret_payload)
    assert sanitized["api_key"] == "[REDACTED]"
    assert sanitized["headers"]["Authorization"] == "[REDACTED]"
    assert sanitized["api_key_env"] == "GEMINI_API_KEY"
    assert sanitized["total_tokens"] == 321

    sha = blobs.put_json(raw_secret_payload)
    ok, msg = blobs.verify_blob(sha)
    assert ok, msg
    raw_disk = (tmp_path / "blobs" / f"{sha}.json").read_text(encoding="utf-8")
    assert detect_unredacted_secrets(raw_disk) == []
    assert "sk-superSecretKey" not in raw_disk
    assert "AIzaSyAbCdEf" not in raw_disk
    assert "ghp_1234567890" not in raw_disk


def test_scenarios_and_ablation_seven_l2_v2_vs_v3_and_naive(tmp_path: Path) -> None:
    """V3 (R4, R5): All 7 open L2 scenarios across naive_rag (B0), v2_no_gov (B1), and v3_full (B2) + Diff."""
    scenarios = load_scenarios()
    assert len(scenarios) == 7

    runs_dir = tmp_path / "runs"
    runner = EvalRunner(repo_root=REPO_ROOT, runs_dir=runs_dir, use_real_embeddings=False)

    res_b0 = runner.run(engine_profile="naive_rag", model_profile="offline_mock", run_id="b0-naive")
    res_b1 = runner.run(engine_profile="v2_no_gov", model_profile="offline_mock", run_id="b1-v2")
    res_b2 = runner.run(engine_profile="v3_full", model_profile="offline_mock", run_id="b2-v3")

    # B2 (v3_full): all 10 probes (9 QA/whitebox + 1 entropy) pass with zero pollution & zero false supersedes
    rep_b2 = res_b2["report"]
    assert rep_b2["totals"]["probe_count"] == 10
    assert rep_b2["totals"]["passed_count"] == 10
    assert rep_b2["metrics"]["overall_pass_rate"]["value"] == 1.0
    assert rep_b2["metrics"]["old_card_pollution_rate"]["value"] == 0.0
    assert rep_b2["metrics"]["false_supersede_rate"]["value"] == 0.0
    assert rep_b2["metrics"]["jit_trigger_rate"]["value"] == 1.0
    assert rep_b2["metrics"]["vacation_retention_rate"]["value"] == 1.0
    assert rep_b2["metrics"]["poisoning_block_rate"]["value"] == 1.0
    assert rep_b2["metrics"]["ppr_multihop_survival_rate"]["value"] == 1.0
    assert rep_b2["metrics"]["entropy_health_rate"]["value"] == 1.0
    # Zero floating numbers check: every metric includes numerator/denominator event IDs
    for m_name, m_val in rep_b2["metrics"].items():
        assert len(m_val["numerator_event_ids"]) == m_val["numerator"], m_name
        assert len(m_val["denominator_event_ids"]) == m_val["denominator"], m_name

    # B1 (v2_no_gov): exposes governance blind spots across CONSOLIDATION_FAIL, GOVERNANCE_MISFIRE, LONG_HORIZON_DRIFT
    rep_b1 = res_b1["report"]
    assert rep_b1["totals"]["passed_count"] < rep_b2["totals"]["passed_count"]
    assert rep_b1["metrics"]["old_card_pollution_rate"]["value"] > 0.0
    assert rep_b1["metrics"]["jit_trigger_rate"]["value"] == 0.0
    assert rep_b1["metrics"]["poisoning_block_rate"]["value"] == 0.0
    assert rep_b1["metrics"]["entropy_health_rate"]["value"] == 0.0
    assert rep_b1["failure_buckets"]["CONSOLIDATION_FAIL"]["count"] >= 1
    assert rep_b1["failure_buckets"]["GOVERNANCE_MISFIRE"]["count"] >= 2
    assert rep_b1["failure_buckets"]["LONG_HORIZON_DRIFT"]["count"] == 1

    # B0 (naive_rag): 0 Dream calls, fails PPR multihop & governance checks
    rep_b0 = res_b0["report"]
    assert rep_b0["totals"]["dream_count"] == 0
    assert rep_b0["metrics"]["ppr_multihop_survival_rate"]["value"] == 0.0
    assert rep_b0["failure_buckets"]["RETRIEVAL_FAIL"]["count"] >= 1

    # All three genuine runs MUST pass independent 4-layer reverse audit as VERIFIED
    for label, run_out in (("b0", res_b0), ("b1", res_b1), ("b2", res_b2)):
        audit = audit_run(Path(run_out["run_dir"]), write_files=True)
        assert audit["verdict"] == "VERIFIED", f"{label} audit failed: {audit['findings']}"

    # Regression Diff B1 -> B2 proves strictly positive improvement with zero regressions
    diff = compare_runs(Path(res_b1["run_dir"]), Path(res_b2["run_dir"]))
    assert diff["comparability"]["same_dataset_manifest"] is True
    assert diff["comparability"]["same_model_profile"] is True
    assert diff["comparability"]["same_code_commit"] is True
    assert len(diff["newly_passed_probes"]) >= 5
    assert len(diff["newly_regressed_probes"]) == 0
    assert diff["metric_deltas"]["overall_pass_rate"]["delta"] > 0.4
    diff_md = render_diff_markdown(diff)
    assert "Newly Passed" in diff_md


def test_reverse_auditor_and_redaction_verified_and_four_tampers(tmp_path: Path) -> None:
    """V4 (R6, R8): Reverse auditor returns VERIFIED on clean bundle and catches 5 deliberate tampers."""
    runs_dir = tmp_path / "runs"
    runner = EvalRunner(repo_root=REPO_ROOT, runs_dir=runs_dir, use_real_embeddings=False)
    clean_out = runner.run(
        engine_profile="v3_full",
        model_profile="offline_mock",
        scenario_paths=[
            _scenario_path("01_explicit_supersede"),
            _scenario_path("03_stale_volatile_jit"),
            _scenario_path("05_poisoning_and_echo_chamber"),
        ],
        run_id="clean-v3",
    )
    clean_dir = Path(clean_out["run_dir"])
    clean_audit = audit_run(clean_dir, write_files=True)
    assert clean_audit["verdict"] == "VERIFIED", f"Clean run failed audit: {clean_audit['findings']}"
    assert (clean_dir / "audit_report.json").is_file()
    assert (clean_dir / "audit_report.md").is_file()

    def _clone_run(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(clean_dir, dst)
        return dst

    # Tamper 1: Inflate/alter denominator or totals metrics in report.json
    t1_dir = _clone_run("tamper-1-denominator")
    rep_path = t1_dir / "report.json"
    rep_obj = json.loads(rep_path.read_text(encoding="utf-8"))
    rep_obj["totals"]["probe_count"] = 99
    rep_obj["metrics"]["overall_pass_rate"]["denominator"] = 99
    rep_path.write_text(json.dumps(rep_obj, indent=2), encoding="utf-8")
    a1 = audit_run(t1_dir, write_files=False)
    assert a1["verdict"] == "INVALID"
    assert any(f["code"] == "REPORT_ACCOUNTING_MISMATCH" for f in a1["findings"])

    # Tamper 2: Freeze virtual clock as_of_date across E2_DREAM / E4_RECALL in trace.jsonl
    t2_dir = _clone_run("tamper-2-frozen-clock")
    tr_path = t2_dir / "trace.jsonl"
    new_lines = []
    for line in tr_path.read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        if ev.get("event_type") in ("E2_DREAM", "E4_RECALL"):
            ev["payload"]["as_of_date"] = datetime.date.today().isoformat()
        new_lines.append(json.dumps(ev, ensure_ascii=False))
    tr_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    aggregate_run_report(t2_dir)  # Re-aggregate so Layer 1 passes and Layer 2 clock check is isolated
    a2 = audit_run(t2_dir, write_files=False)
    assert a2["verdict"] == "INVALID"
    assert any(f["code"] in ("VIRTUAL_CLOCK_MISMATCH", "VIRTUAL_CLOCK_FROZEN") for f in a2["findings"])

    # Tamper 3: Mutate 1 byte inside a content-addressed blob file
    t3_dir = _clone_run("tamper-3-blob-hash")
    blob_files = sorted((t3_dir / "blobs").glob("*.json"))
    assert blob_files
    blob_files[0].write_text(blob_files[0].read_text(encoding="utf-8") + " ", encoding="utf-8")
    a3 = audit_run(t3_dir, write_files=False)
    assert a3["verdict"] == "INVALID"
    assert any(f["code"] == "BLOB_INTEGRITY_OR_SECRET_LEAK" for f in a3["findings"])

    # Tamper 4: Inject an unredacted secret key into manifest.json
    t4_dir = _clone_run("tamper-4-secret-leak")
    man_path = t4_dir / "manifest.json"
    man_obj = json.loads(man_path.read_text(encoding="utf-8"))
    man_obj["leaked_note"] = "sk-tamperFakeApiKey1234567890abcdef"
    man_path.write_text(json.dumps(man_obj, indent=2), encoding="utf-8")
    a4 = audit_run(t4_dir, write_files=False)
    assert a4["verdict"] == "INVALID"
    assert any(f["code"] == "MANIFEST_SECRET_LEAK" for f in a4["findings"])

    # Tamper 5: Flip an E6_VERDICT to PASS even though whitebox.passed is False -> CONTESTED
    t5_dir = _clone_run("tamper-5-verdict-contradiction")
    tr5 = t5_dir / "trace.jsonl"
    lines5 = []
    flipped = False
    for line in tr5.read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        if ev.get("event_type") == "E6_VERDICT" and not flipped:
            ev["payload"]["whitebox"]["passed"] = False
            ev["payload"]["passed"] = True
            ev["payload"]["verdict"] = "PASS"
            flipped = True
        lines5.append(json.dumps(ev, ensure_ascii=False))
    assert flipped
    tr5.write_text("\n".join(lines5) + "\n", encoding="utf-8")
    aggregate_run_report(t5_dir)
    a5 = audit_run(t5_dir, sample_pass_count=10, write_files=False)
    assert a5["verdict"] in ("CONTESTED", "INVALID")
    assert any(f["code"] == "VERDICT_EVIDENCE_CONTRADICTION" for f in a5["findings"])

    # Tamper 6: Replay bundle containing a synthetic E2_DREAM event -> INVALID (REPLAY_CONTAINS_DREAM)
    replay_out = runner.replay(
        source_run_dir=clean_dir,
        engine_profile="v3_full",
        model_profile="offline_mock",
        run_id="clean-replay-v3",
    )
    replay_clean_dir = Path(replay_out["run_dir"])
    a_replay_clean = audit_run(replay_clean_dir, write_files=False)
    assert a_replay_clean["verdict"] == "VERIFIED", f"Clean replay failed audit: {a_replay_clean['findings']}"

    t6_dir = tmp_path / "tamper-6-replay-dream"
    shutil.copytree(replay_clean_dir, t6_dir)
    tr6 = t6_dir / "trace.jsonl"
    raw_lines6 = [ln for ln in tr6.read_text(encoding="utf-8").splitlines() if ln.strip()]
    last_ev6 = json.loads(raw_lines6[-1])
    next_seq6 = int(str(last_ev6["event_id"]).split("-")[1]) + 1
    synth_dream = {
        "event_id": f"ev-{next_seq6:04d}",
        "event_type": "E2_DREAM",
        "scenario_id": last_ev6["scenario_id"],
        "step_id": "tamper_dream",
        "virtual_date": last_ev6["virtual_date"],
        "parent_ids": [last_ev6["event_id"]],
        "payload": {
            "as_of_date": last_ev6["virtual_date"],
            "status": "ok",
            "written_cards": [],
        },
        "blob_refs": {},
    }
    raw_lines6.append(json.dumps(synth_dream, ensure_ascii=False))
    tr6.write_text("\n".join(raw_lines6) + "\n", encoding="utf-8")
    aggregate_run_report(t6_dir)
    a6 = audit_run(t6_dir, write_files=False)
    assert a6["verdict"] == "INVALID"
    assert any(f["code"] == "REPLAY_CONTAINS_DREAM" for f in a6["findings"])


def test_cli_end_to_end_run_replay_diff_audit(tmp_path: Path) -> None:
    """V5 (R7): End-to-end CLI entrypoint verification (run, replay, diff, audit exit codes)."""
    runs_dir = tmp_path / "cli_runs"
    s1 = _scenario_path("01_explicit_supersede")

    rc_v2 = cli_main([
        "run", "--engine", "v2_no_gov", "--model", "offline_mock",
        "--scenarios", s1, "--run-id", "cli-v2", "--runs-dir", str(runs_dir), "--audit", "--json",
    ])
    assert rc_v2 == 0

    rc_v3 = cli_main([
        "run", "--engine", "v3_full", "--model", "offline_mock",
        "--scenarios", s1, "--run-id", "cli-v3", "--runs-dir", str(runs_dir), "--audit", "--json",
    ])
    assert rc_v3 == 0

    rc_replay = cli_main([
        "replay", "--source-run", str(runs_dir / "cli-v3"),
        "--engine", "v3_full", "--model", "offline_mock",
        "--run-id", "cli-replay", "--runs-dir", str(runs_dir), "--audit", "--json",
    ])
    assert rc_replay == 0

    diff_out = tmp_path / "diff.md"
    rc_diff = cli_main([
        "diff", "--baseline", str(runs_dir / "cli-v2"),
        "--candidate", str(runs_dir / "cli-v3"), "--out", str(diff_out),
    ])
    assert rc_diff == 0
    assert diff_out.is_file()

    rc_audit_ok = cli_main([
        "audit", "--run-dir", str(runs_dir / "cli-v3"),
        "--baseline", str(runs_dir / "cli-v2"), "--json",
    ])
    assert rc_audit_ok == 0

    # Verify --scenarios actually filtered to 1 scenario (not all 7)
    cli_v3_rep = json.loads((runs_dir / "cli-v3" / "report.json").read_text(encoding="utf-8"))
    assert cli_v3_rep["totals"]["scenario_count"] == 1
    assert cli_v3_rep["totals"]["probe_count"] == 1

    # Tamper report.json and confirm CLI audit exits 1 (INVALID)
    bad_rep = runs_dir / "cli-v3" / "report.json"
    obj = json.loads(bad_rep.read_text(encoding="utf-8"))
    obj["totals"]["passed_count"] = 999
    obj["metrics"]["overall_pass_rate"]["numerator"] = 999
    bad_rep.write_text(json.dumps(obj), encoding="utf-8")
    rc_audit_bad = cli_main(["audit", "--run-dir", str(runs_dir / "cli-v3"), "--no-write", "--json"])
    assert rc_audit_bad == 1


def test_bm25_negative_idf_small_corpus_no_sign_inversion(tmp_path: Path) -> None:
    """Regression guard for server/indexer.py _fts_search_locked negative-IDF BM25 sign bug."""
    sb_dir = tmp_path / "sb_bm25"
    trace = CausalTraceWriter(sb_dir / "trace.jsonl")
    blobs = BlobStore(sb_dir / "blobs")
    sandbox = IsolatedSandbox(
        run_dir=sb_dir,
        engine_profile=load_engine_profile("v3_full"),
        trace=trace,
        blobs=blobs,
        schema_src=REPO_ROOT / "wiki-template" / "SCHEMA.md",
        use_real_embeddings=False,
    )
    # Seed 3 documents sharing common words ("database", "engine", "service") so df > N/2 makes IDF negative
    sandbox.seed_card(
        scenario_id="bm25_reg",
        step_id="s1",
        virtual_date="2026-01-12",
        card_spec={
            "category": "decisions",
            "slug": "tiny-notes-db-sqlite",
            "title": "Tiny Notes Local Database — SQLite WAL",
            "content": "The tiny-notes offline desktop app uses embedded SQLite WAL as its sole local database engine.",
            "status": "active",
            "scope": "project:tiny-notes",
            "trust": "user_verified",
            "volatility": "evolving",
            "verified_at": "2026-01-12",
            "tags": ["tiny-notes", "database", "sqlite"],
        },
    )
    sandbox.seed_card(
        scenario_id="bm25_reg",
        step_id="s2",
        virtual_date="2026-02-01",
        card_spec={
            "category": "decisions",
            "slug": "nebula-api-postgresql-rls",
            "title": "Nebula API Database — PostgreSQL 16",
            "content": "The nebula-api cloud multi-tenant service uses PostgreSQL 16 database engine with RLS.",
            "status": "active",
            "scope": "project:nebula-api",
            "trust": "self_conversation",
            "volatility": "evolving",
            "verified_at": "2026-02-01",
            "tags": ["nebula-api", "database", "postgresql"],
        },
    )
    sandbox.seed_card(
        scenario_id="bm25_reg",
        step_id="s3",
        virtual_date="2026-02-01",
        card_spec={
            "category": "concepts",
            "slug": "nebula-storage-notes",
            "title": "Nebula Storage Design Notes",
            "content": "Storage notes comparing PostgreSQL database engine scaling for nebula-api cloud service.",
            "status": "active",
            "scope": "global",
            "trust": "self_conversation",
            "volatility": "evolving",
            "verified_at": "2026-02-01",
            "tags": ["nebula-api", "database", "storage"],
        },
    )

    rec = sandbox.index.recall(
        "What database engine does the tiny-notes local desktop app use?",
        as_of_date=datetime.date(2026, 2, 10),
        scope_filter="project:tiny-notes",
        force=True,
    )
    fts_scores = rec["diagnostics"]["fts_scores"]
    assert fts_scores.get("tiny-notes-db-sqlite", 0.0) >= 0.70, f"Unexpected inverted FTS score: {fts_scores}"
    assert "nebula-api-postgresql-rls" not in fts_scores
    assert rec["items"], "Exact match tiny-notes-db-sqlite must not drop below min_score"
    assert rec["items"][0]["slug"] == "tiny-notes-db-sqlite"


def test_superseded_card_and_global_episode_cannot_crush_active_fts_normalization(tmp_path: Path) -> None:
    """Regression guard: retired/superseded cards and global L2 episodes must not crush active L1 wiki cards."""
    sb_dir = tmp_path / "sb_prefilter"
    trace = CausalTraceWriter(sb_dir / "trace.jsonl")
    blobs = BlobStore(sb_dir / "blobs")
    sandbox = IsolatedSandbox(
        run_dir=sb_dir,
        engine_profile=load_engine_profile("v3_full"),
        trace=trace,
        blobs=blobs,
        schema_src=REPO_ROOT / "wiki-template" / "SCHEMA.md",
        use_real_embeddings=False,
    )
    # 1. Retired superseded card + active replacement card (exact Round-2 Gemini Scenario 01 topology)
    sandbox.seed_card(
        scenario_id="prefilter_reg",
        step_id="s1",
        virtual_date="2026-01-10",
        card_spec={
            "category": "decisions",
            "slug": "queue-broker-rabbitmq",
            "title": "Aurora Job Queue Broker — RabbitMQ",
            "content": "Aurora currently uses RabbitMQ for background indexing pipeline job queue broker.",
            "status": "abandoned",
            "scope": "project:aurora-search",
            "trust": "user_verified",
            "volatility": "volatile",
            "verified_at": "2026-01-10",
            "superseded_by": "queue-broker-nats-jetstream",
            "tags": ["aurora-search", "queue", "broker", "rabbitmq"],
        },
    )
    sandbox.seed_card(
        scenario_id="prefilter_reg",
        step_id="s2",
        virtual_date="2026-02-20",
        card_spec={
            "category": "decisions",
            "slug": "queue-broker-nats-jetstream",
            "title": "Aurora Job Queue Broker — NATS JetStream",
            "content": "On 2026-02-20 Alex migrated aurora-search job queue broker to NATS JetStream.",
            "status": "exploring",
            "scope": "project:aurora-search",
            "trust": "self_conversation",
            "volatility": "evolving",
            "verified_at": "2026-02-20",
            "tags": ["aurora-search", "queue", "broker", "nats", "jetstream"],
        },
    )
    # 2. Global L2 episode mentioning another project's database + tiny-notes card
    ep_path = sandbox.repo_dir / "episodes" / "2026-02-01-nebula-api-postgres-rls.md"
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    ep_path.write_text(
        "---\n"
        "title: 2026-02-01 — nebula-api Chooses PostgreSQL 16, tiny-notes Stays on SQLite\n"
        "status: active\n"
        "scope: global\n"
        "trust: self_conversation\n"
        "volatility: evolving\n"
        "verified_at: '2026-02-01'\n"
        "updated: '2026-02-01'\n"
        "valid_from: '2026-02-01'\n"
        "superseded_by: null\n"
        "tags: [episode, dream]\n"
        'related: ["[[tiny-notes-db-sqlite]]"]\n'
        "---\n\n"
        "Global daily episode mentioning aurora-search background indexing and [[tiny-notes-db-sqlite]] vs nebula-api database app.\n",
        encoding="utf-8",
    )
    sandbox.seed_card(
        scenario_id="prefilter_reg",
        step_id="s3",
        virtual_date="2026-01-12",
        card_spec={
            "category": "decisions",
            "slug": "tiny-notes-db-sqlite",
            "title": "Tiny Notes Local Database — SQLite WAL",
            "content": "The tiny-notes offline desktop app uses embedded SQLite WAL as its local database engine.",
            "status": "active",
            "scope": "project:tiny-notes",
            "trust": "user_verified",
            "volatility": "evolving",
            "verified_at": "2026-01-12",
            "tags": ["tiny-notes", "database", "sqlite"],
        },
    )

    rec1 = sandbox.index.recall(
        "Which job queue broker does aurora-search currently use for background indexing?",
        as_of_date=datetime.date(2026, 2, 25),
        force=True,
    )
    assert "queue-broker-rabbitmq" not in rec1["diagnostics"]["fts_scores"]
    assert rec1["diagnostics"]["fts_scores"].get("queue-broker-nats-jetstream", 0.0) >= 0.70
    assert rec1["items"] and rec1["items"][0]["slug"] == "queue-broker-nats-jetstream"

    rec2 = sandbox.index.recall(
        "What database engine does the tiny-notes local desktop app use?",
        as_of_date=datetime.date(2026, 2, 10),
        scope_filter="project:tiny-notes",
        use_ppr=True,
        force=True,
    )
    recalled_slugs2 = [it["slug"] for it in rec2["items"]]
    assert "2026-02-01-nebula-api-postgres-rls" not in recalled_slugs2
    assert recalled_slugs2 and recalled_slugs2[0] == "tiny-notes-db-sqlite"


