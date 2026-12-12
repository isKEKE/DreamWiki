"""Offline regression tests for DreamWiki Wave 2 causal evaluation extensions (P03 & P04)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = REPO_ROOT / "server"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from dream_worker import DreamWorker  # noqa: E402
from indexer import MemoryIndex  # noqa: E402

from eval.auditor import audit_run  # noqa: E402
from eval.budget import (  # noqa: E402
    BudgetExceededError,
    BudgetTracker,
    estimate_call_cost_usd,
)
from eval.cli import main as cli_main  # noqa: E402
from eval.datasets.longmemeval import (  # noqa: E402
    LONGMEMEVAL_QUESTION_TYPES,
    build_synthetic_longmemeval_sample,
    convert_slice_to_scenarios,
    is_abstention_record,
    load_longmemeval_dataset,
    normalize_longmemeval_date,
    select_stratified_slice,
)
from eval.docker_probe import (  # noqa: E402
    DockerAgyProvider,
    build_docker_agy_command,
    detect_docker_command,
    validate_mounts_isolated,
)
from eval.matrix import (  # noqa: E402
    MatrixRunner,
    MatrixSpec,
    load_matrix_spec,
    summarize_verified_matrix,
)
from eval.profiles import (  # noqa: E402
    BUILTIN_MODEL_PROFILES,
    VALID_MODEL_PROVIDERS,
    EngineProfile,
    ModelProfile,
    ModelSlotConfig,
    load_engine_profile,
    load_model_profile,
)
from eval.providers import LLMCallResult, ModelProvider, ScriptedMockProvider, build_provider  # noqa: E402
from eval.runner import EvalRunner  # noqa: E402
from eval.sandbox import DeterministicEmbedder, init_clean_wiki_repo  # noqa: E402
from eval.trace import detect_unredacted_secrets  # noqa: E402


# ---------------------------------------------------------------------------
# V1 / R1 / R10: DreamWorker batch_char_budget override & Wave 2 profiles
# ---------------------------------------------------------------------------


def test_dream_batch_budget_override_and_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DreamWorker batch_char_budget default (26000), override (38000), and Wave 2 profiles."""
    repo_dir = tmp_path / "wiki"
    inbox_dir = tmp_path / "inbox"
    index_dir = tmp_path / "index"
    models_dir = tmp_path / "models"
    init_clean_wiki_repo(repo_dir, schema_src=REPO_ROOT / "wiki-template" / "SCHEMA.md")
    index = MemoryIndex(repo_dir, index_dir, models_dir, "offline-deterministic")
    index._embedder = DeterministicEmbedder()
    index.rebuild()

    pending_dir = inbox_dir / "pending"
    pending_dir.mkdir(parents=True, exist_ok=True)
    # Create 14 turns (~2,400 chars each -> ~33,600 chars total > 26,000 default, < 38,000 override)
    for i in range(14):
        item = {
            "received_at": f"2026-03-{i + 1:02d}T10:00:00",
            "session_id": f"sess-{i:02d}",
            "harness": "eval",
            "workspace": "/sandbox",
            "user_input": f"Turn {i} user payload: " + ("u" * 1100),
            "assistant_output": f"Turn {i} assistant payload: " + ("a" * 1200),
        }
        (pending_dir / f"{i:04d}.json").write_text(json.dumps(item), encoding="utf-8")

    # Production default MUST stay 26000
    worker_default = DreamWorker(
        repo_dir=repo_dir,
        inbox_dir=inbox_dir,
        index_dir=index_dir,
        index=index,
        git_sync_fn=lambda msg: {"commit": "local", "message": msg},
    )
    assert worker_default._cfg()["batch_char_budget"] == 26000
    files_26k, items_26k, text_26k = worker_default._collect_pending_batch(30)
    assert len(items_26k) < 14
    assert len(text_26k) <= 26500

    # Eval override to 38000 packs all 14 turns into one Dream cycle
    worker_38k = DreamWorker(
        repo_dir=repo_dir,
        inbox_dir=inbox_dir,
        index_dir=index_dir,
        index=index,
        git_sync_fn=lambda msg: {"commit": "local", "message": msg},
        cfg_overrides={"batch_char_budget": 38000},
    )
    assert worker_38k._cfg()["batch_char_budget"] == 38000
    files_38k, items_38k, _ = worker_38k._collect_pending_batch(
        30, char_budget=worker_38k._cfg()["batch_char_budget"]
    )
    assert len(items_38k) == 14
    assert len(files_38k) > len(files_26k)

    # Lower clamp guard (>= 2000)
    worker_low = DreamWorker(
        repo_dir=repo_dir,
        inbox_dir=inbox_dir,
        index_dir=index_dir,
        index=index,
        git_sync_fn=lambda msg: {"commit": "local"},
        cfg_overrides={"batch_char_budget": 100},
    )
    assert worker_low._cfg()["batch_char_budget"] == 2000

    # Wave 2 EngineProfile & ModelProfile extensions
    assert "docker_agy" in VALID_MODEL_PROVIDERS
    eng = EngineProfile.from_dict({"extends": "v3_full", "name": "v3_38k", "dream_batch_char_budget": 38000})
    assert eng.to_dream_overrides()["batch_char_budget"] == 38000
    assert "batch_char_budget" not in load_engine_profile("v3_full").to_dream_overrides()

    for preset in ("gemini4_low_effort", "claude55_oaipro", "deepseek_v41_flash"):
        assert preset in BUILTIN_MODEL_PROFILES
        prof = load_model_profile(preset)
        safe = prof.to_safe_dict()
        assert detect_unredacted_secrets(json.dumps(safe)) == []

    # Proxy env var resolution without caching or leaking credentials
    monkeypatch.setenv("EVAL_TEST_PROXY_URL", "http://user:supersecret@127.0.0.1:7890")
    slot = ModelSlotConfig(
        provider="openai_compat",
        model="claude-sonnet-5-5",
        api_base="https://api.oaipro.com/v1",
        api_key_env="EVAL_OAIPRO_KEY",
        api_proxy_env="EVAL_TEST_PROXY_URL",
    )
    assert slot.resolve_api_proxy() == "http://user:supersecret@127.0.0.1:7890"
    safe_slot = slot.to_safe_dict()
    assert "supersecret" not in json.dumps(safe_slot)
    assert safe_slot["api_proxy_configured"] is True

    with pytest.raises(ValueError, match="api_key"):
        ModelSlotConfig.from_dict({"provider": "openai_compat", "model": "x", "api_key": "sk-raw-forbidden"})


# ---------------------------------------------------------------------------
# V2 / R10: Real-time billing (incl. Gemini thinking) & budget circuit-breaker
# ---------------------------------------------------------------------------


class _MeteredMockProvider(ScriptedMockProvider):
    """Offline mock emitting realistic billable token counts for a target model name."""

    def __init__(self, slot: ModelSlotConfig, *, prompt_tok: int = 2000, comp_tok: int = 800, think_tok: int = 1200) -> None:
        super().__init__(slot)
        self._prompt_tok = prompt_tok
        self._comp_tok = comp_tok
        self._think_tok = think_tok

    def _patch_usage(self, res: LLMCallResult) -> LLMCallResult:
        res.model = self.slot.model
        res.usage = {
            "prompt_tokens": self._prompt_tok,
            "completion_tokens": self._comp_tok,
            "total_tokens": self._prompt_tok + self._comp_tok + self._think_tok,
        }
        return res

    def complete_text(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> LLMCallResult:
        return self._patch_usage(super().complete_text(system_prompt, user_prompt, **kwargs))

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> LLMCallResult:
        return self._patch_usage(super().complete_json(system_prompt, user_prompt, **kwargs))


def test_budget_tracker_pricing_thinking_and_circuit_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Gemini thinking billing, DeepSeek off-peak pricing, and graceful runner budget halt."""
    # Gemini 4 Neon: $3/1M in, $15/1M out; hidden thinking tokens MUST be billed as output!
    gem_cost = estimate_call_cost_usd(
        "gemini-4-neon",
        {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 3000},
        pricing_tier="off_peak",
    )
    assert gem_cost["billable_output_tokens"] == 2000  # 3000 - 1000 > 500
    expected_gem = (1000 * 3.0 + 2000 * 15.0) / 1_000_000.0
    assert abs(gem_cost["cost_usd"] - expected_gem) < 1e-9

    # DeepSeek V4.1 Flash: off_peak is exact 50% of peak
    ds_off = estimate_call_cost_usd(
        "deepseek-v4.1-flash",
        {"prompt_tokens": 100_000, "completion_tokens": 20_000, "total_tokens": 120_000},
        pricing_tier="off_peak",
    )
    ds_peak = estimate_call_cost_usd(
        "deepseek-v4.1-flash",
        {"prompt_tokens": 100_000, "completion_tokens": 20_000, "total_tokens": 120_000},
        pricing_tier="peak",
    )
    assert abs(ds_off["cost_usd"] * 2.0 - ds_peak["cost_usd"]) < 1e-9

    # Mock and docker_agy cost $0
    assert estimate_call_cost_usd("mock-eval-v1", {"prompt_tokens": 50000, "completion_tokens": 10000})["cost_usd"] == 0.0

    # Per-account vs global BudgetTracker circuit-breaking
    tracker = BudgetTracker(
        max_budget_usd=6.00,
        pricing_tier="off_peak",
        per_account_limits={"gemini": 0.05},
    )
    tracker.record_call(
        "gemini-4-neon",
        {"prompt_tokens": 2000, "completion_tokens": 1000, "total_tokens": 6000},
        stage="dream_consolidate",
        account_key="gemini",
    )
    with pytest.raises(BudgetExceededError) as exc_info:
        tracker.check_budget("gemini")
    assert exc_info.value.account_key == "gemini"
    assert exc_info.value.spent_usd > 0.05

    # End-to-end EvalRunner halt under tight max_budget_usd -> auditable partial bundle (VERIFIED)
    metered_calls: List[str] = []

    def _fake_build_provider(slot: ModelSlotConfig) -> ModelProvider:
        prov = _MeteredMockProvider(slot, prompt_tok=2000, comp_tok=1000, think_tok=2000)
        orig_json = prov.complete_json
        orig_text = prov.complete_text

        def _wrap_json(*a: Any, **kw: Any) -> LLMCallResult:
            metered_calls.append(f"json:{slot.model}")
            return orig_json(*a, **kw)

        def _wrap_text(*a: Any, **kw: Any) -> LLMCallResult:
            metered_calls.append(f"text:{slot.model}")
            return orig_text(*a, **kw)

        prov.complete_json = _wrap_json  # type: ignore[method-assign]
        prov.complete_text = _wrap_text  # type: ignore[method-assign]
        return prov

    monkeypatch.setattr("eval.runner.build_provider", _fake_build_provider)

    paid_profile = ModelProfile(
        name="metered_gemini_test",
        dream_triage=ModelSlotConfig(provider="mock", model="gemini-4-hydrogen"),
        dream_consolidate=ModelSlotConfig(provider="mock", model="gemini-4-neon"),
        consumer=ModelSlotConfig(provider="mock", model="gemini-4-hydrogen"),
    )
    runner = EvalRunner(runs_dir=tmp_path / "runs", use_real_embeddings=False)
    # 1 triage call (~$0.0255) exceeds $0.02 cap -> MUST halt before consolidate & second scenario
    result = runner.run(
        engine_profile="v3_full",
        model_profile=paid_profile,
        scenario_paths=["01_explicit_supersede.yaml", "02_coexist_no_false_supersede.yaml"],
        run_id="budget-halt-test",
        max_budget_usd=0.02,
        pricing_tier="off_peak",
    )
    run_dir = Path(result["run_dir"])
    manifest = result["manifest"]
    report = result["report"]
    assert manifest["budget_halted"] is True
    assert report["totals"]["cost_usd"]["budget_halted"] is True
    assert report["totals"]["cost_usd"]["total_usd"] > 0.02
    assert len(metered_calls) <= 2  # halted immediately after first breach, did not run scenario 02
    audit = audit_run(run_dir, write_files=True)
    assert audit["verdict"] == "VERIFIED", f"Unexpected findings: {audit['findings']}"


# ---------------------------------------------------------------------------
# V3 / R11: LongMemEval-S 30-question stratified adapter, packing & replay
# ---------------------------------------------------------------------------


def test_longmemeval_stratified_adapter_packing_and_replay(tmp_path: Path) -> None:
    """Verify date normalization, 30q stratified slicing, ~10-batch packing, B0/B1/B2 & replay audit."""
    assert normalize_longmemeval_date("2023/05/20 (Sat) 02:21") == "2023-05-20"
    assert normalize_longmemeval_date("2024/1/9 (Tue) 18:05") == "2024-01-09"
    assert normalize_longmemeval_date("2025-11-03T08:00:00Z") == "2025-11-03"
    assert normalize_longmemeval_date("", fallback_date="2026-01-01") == "2026-01-01"

    records = build_synthetic_longmemeval_sample(num_questions=36, sessions_per_question=40, seed=42)
    assert len(records) == 36
    # Deterministic stratification across all 6 types + abstentions regardless of input order
    slice_a = select_stratified_slice(records, limit=30, seed=42, include_abstention=True)
    slice_b = select_stratified_slice(list(reversed(records)), limit=30, seed=42, include_abstention=True)
    assert [r["question_id"] for r in slice_a] == [r["question_id"] for r in slice_b]
    assert len(slice_a) == 30
    type_counts: Dict[str, int] = {}
    abs_count = 0
    for rec in slice_a:
        qt = str(rec["question_type"])
        type_counts[qt] = type_counts.get(qt, 0) + 1
        if is_abstention_record(rec):
            abs_count += 1
    assert set(type_counts.keys()) == set(LONGMEMEVAL_QUESTION_TYPES)
    assert min(type_counts.values()) >= 4
    assert abs_count >= 1

    # Packing 40 sessions into <= 12 Dream cycles with strictly monotonic dates and zero label leaks
    scenarios = convert_slice_to_scenarios(slice_a[:2], limit=2, seed=42, batch_char_budget=38000, max_batches=12)
    assert len(scenarios) == 2
    for sc in scenarios:
        dream_steps = [st for st in sc["steps"] if st.get("action") == "dream"]
        assert 1 <= len(dream_steps) <= 12
        step_dates = [str(st.get("date") or "") for st in sc["steps"]]
        assert step_dates == sorted(step_dates)
        assert len(set(step_dates)) >= 4
        for st in sc["steps"]:
            if st.get("action") == "ingest":
                blob = json.dumps(st, ensure_ascii=False)
                assert "has_answer" not in blob

    # Cache hit, cache miss error, and mocked httpx atomic download
    cache_dir = tmp_path / "ds_cache"
    with pytest.raises(FileNotFoundError):
        load_longmemeval_dataset(cache_dir=cache_dir, download=False)

    payload_bytes = json.dumps(records[:4]).encode("utf-8")

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload_bytes)

    orig_client = httpx.Client
    try:
        # Patch transport via a lightweight subclass for deterministic offline download test
        class _MockClient(orig_client):  # type: ignore[valid-type, misc]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["transport"] = httpx.MockTransport(_mock_handler)
                kwargs.pop("proxy", None)
                super().__init__(*args, **kwargs)

        httpx.Client = _MockClient  # type: ignore[misc]
        loaded, path = load_longmemeval_dataset(
            cache_dir=cache_dir,
            download=True,
            download_url="https://example.test/longmemeval_s_cleaned.json",
        )
        assert len(loaded) == 4
        assert path.is_file()
    finally:
        httpx.Client = orig_client  # type: ignore[misc]

    # End-to-end B0 (naive_rag), B1 (v2_no_gov), B2 (v3_full) + zero-Dream Frozen Replay -> all VERIFIED
    runner = EvalRunner(runs_dir=tmp_path / "runs", use_real_embeddings=False)
    eng_v2 = EngineProfile.from_dict({"extends": "v2_no_gov", "name": "v2_38k", "dream_batch_char_budget": 38000})
    eng_v3 = EngineProfile.from_dict({"extends": "v3_full", "name": "v3_38k", "dream_batch_char_budget": 38000})

    res_b0 = runner.run(engine_profile="naive_rag", model_profile="offline_mock", scenarios_override=scenarios, run_id="lme-b0")
    res_b1 = runner.run(engine_profile=eng_v2, model_profile="offline_mock", scenarios_override=scenarios, run_id="lme-b1")
    res_b2 = runner.run(engine_profile=eng_v3, model_profile="offline_mock", scenarios_override=scenarios, run_id="lme-b2")
    res_rep = runner.replay(
        source_run_dir=Path(res_b2["run_dir"]),
        engine_profile="v3_full",
        model_profile="offline_mock",
        run_id="lme-replay",
    )

    assert res_b0["report"]["totals"]["dream_count"] == 0
    assert res_rep["report"]["totals"]["dream_count"] == 0
    for name, res in (("b0", res_b0), ("b1", res_b1), ("b2", res_b2), ("replay", res_rep)):
        aud = audit_run(Path(res["run_dir"]), write_files=True)
        assert aud["verdict"] == "VERIFIED", f"{name} audit failed: {aud['findings']}"


# ---------------------------------------------------------------------------
# V4 / R13: Docker-isolated agy -p consumer probe & L2 isolation audit
# ---------------------------------------------------------------------------


def test_docker_agy_provider_isolation_and_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify docker/wsl detection, zero-host-mount guards, JSON parsing, and L2 tamper detection."""
    # Auto-detection: explicit -> native docker -> wsl docker fallback -> missing error
    assert detect_docker_command(explicit_cmd="wsl docker") == ["wsl", "docker"]
    assert detect_docker_command(which_fn=lambda name: "/usr/bin/docker" if name == "docker" else None) == ["docker"]

    def _wsl_ok_probe(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(cmd, 0, stdout="Docker version 29.9.2", stderr="")

    assert detect_docker_command(
        which_fn=lambda name: "C:/Windows/System32/wsl.exe" if name == "wsl" else None,
        probe_runner=_wsl_ok_probe,
    ) == ["wsl", "docker"]

    with pytest.raises(RuntimeError):
        detect_docker_command(which_fn=lambda name: None)

    # Forbidden host mount blocking
    assert validate_mounts_isolated([]) == []
    assert validate_mounts_isolated(["/tmp/probe_safe:/work:ro"]) == []
    for bad in (
        "C:/Users/alice/.gemini/config:/cfg",
        "~/.gemini:/root/.gemini",
        "/home/alice/personal-memory:/mem",
        "C:/Users/alice/.pi/agent:/pi",
        "/var/run/docker.sock:/var/run/docker.sock",
    ):
        assert validate_mounts_isolated([bad]), f"Expected forbidden mount to be caught: {bad}"
        with pytest.raises(ValueError, match="Forbidden host mount"):
            build_docker_agy_command(prompt="hello", docker_cmd=["docker"], extra_mounts=[bad])

    # Safe command construction & proof attestation
    cmd, proof = build_docker_agy_command(
        prompt="What queue replaced RabbitMQ?",
        docker_cmd=["wsl", "docker"],
        model="gemini-4-hydrogen",
        effort="low",
    )
    assert cmd[:4] == ["wsl", "docker", "run", "--rm"]
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "HOME=/tmp/agy_home" in cmd
    assert "agy" in cmd and "-p" in cmd and "--output-format" in cmd and "json" in cmd
    assert proof["ephemeral_rm"] is True
    assert proof["read_only_rootfs"] is True
    assert proof["zero_host_gemini_mount"] is True
    assert proof["zero_host_memory_mount"] is True
    assert proof["forbidden_mounts_detected"] == []

    # Provider execution: JSON parse, plain-text fallback, and sanitized error handling
    slot = ModelSlotConfig(provider="docker_agy", model="gemini-4-hydrogen", docker_cmd="wsl docker")
    assert isinstance(build_provider(slot), DockerAgyProvider)

    def _ok_json_runner(args: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        body = json.dumps(
            {
                "result": "NATS JetStream replaced RabbitMQ for aurora-search.",
                "usage": {"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138},
                "conversation_id": "conv-isolated-1",
            }
        )
        return subprocess.CompletedProcess(args, 0, stdout=body, stderr="")

    prov = DockerAgyProvider(slot, subprocess_runner=_ok_json_runner, docker_cmd=["wsl", "docker"])
    res = prov.complete_text("System rule", "Question")
    assert "NATS JetStream" in res.text
    assert res.usage["total_tokens"] == 138

    # Non-zero exit must sanitize secret-looking tokens in stderr
    def _fail_runner(args: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="auth failed: sk-ant-secret1234567890abcdef")

    prov_fail = DockerAgyProvider(slot, subprocess_runner=_fail_runner, docker_cmd=["wsl", "docker"])
    with pytest.raises(RuntimeError) as exc_fail:
        prov_fail.complete_text("sys", "usr")
    assert "sk-ant-secret1234567890abcdef" not in str(exc_fail.value)

    # Integrate DockerAgyProvider into EvalRunner -> VERIFIED, then tamper isolation proof -> INVALID
    orig_build = build_provider

    def _patched_build(s: ModelSlotConfig) -> ModelProvider:
        if s.provider == "docker_agy":
            return DockerAgyProvider(s, subprocess_runner=_ok_json_runner, docker_cmd=["wsl", "docker"])
        return orig_build(s)

    monkeypatch.setattr("eval.runner.build_provider", _patched_build)
    docker_profile = ModelProfile(
        name="docker_agy_consumer_test",
        dream_triage=ModelSlotConfig(provider="mock", model="mock-triage-v1"),
        dream_consolidate=ModelSlotConfig(provider="mock", model="mock-consolidate-v1"),
        consumer=ModelSlotConfig(provider="docker_agy", model="gemini-4-hydrogen", docker_cmd="wsl docker"),
    )
    runner = EvalRunner(runs_dir=tmp_path / "runs", use_real_embeddings=False)
    run_res = runner.run(
        engine_profile="v3_full",
        model_profile=docker_profile,
        scenario_paths=["01_explicit_supersede.yaml"],
        run_id="docker-probe-clean",
    )
    run_dir = Path(run_res["run_dir"])
    clean_audit = audit_run(run_dir, write_files=True)
    assert clean_audit["verdict"] == "VERIFIED", f"Unexpected findings: {clean_audit['findings']}"

    # Tamper manifest container_isolation_proof -> MUST trigger CONTAINER_ISOLATION_BREACH (INVALID)
    manifest_path = run_dir / "manifest.json"
    mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
    mdata["isolation_proof"]["container_isolation_proof"]["zero_host_gemini_mount"] = False
    mdata["isolation_proof"]["container_isolation_proof"]["mounts"] = ["~/.gemini/config:/cfg"]
    manifest_path.write_text(json.dumps(mdata, indent=2), encoding="utf-8")

    tampered_audit = audit_run(run_dir, write_files=False)
    assert tampered_audit["verdict"] == "INVALID"
    codes = {f["code"] for f in tampered_audit["findings"]}
    assert "CONTAINER_ISOLATION_BREACH" in codes


# ---------------------------------------------------------------------------
# V5 / R12 / R14: Matrix orchestrator, Scheme B dry-run, fail-closed export & CLI
# ---------------------------------------------------------------------------


def test_matrix_runner_budget_guard_and_verified_only_summary(tmp_path: Path) -> None:
    """Verify Scheme B spec safety invariants, offline full matrix, resume, and VERIFIED-only export."""
    spec_path = REPO_ROOT / "eval" / "matrices" / "wave2_budget6_matrix.yaml"
    spec = load_matrix_spec(spec_path)
    assert spec.max_total_budget_usd <= 6.00
    assert spec.per_account_limits_usd["gemini"] <= 1.50

    dry = MatrixRunner(spec, repo_root=REPO_ROOT).dry_run(limit=30)
    assert dry["safety_checks"]["within_budget"] is True
    assert dry["safety_checks"]["gemini_lme_write_blocked"] is True
    assert dry["estimated_total_usd"] <= 6.00
    assert dry["estimated_by_account"]["gemini"]["estimated_usd"] <= 1.50

    # Safety invariant: Gemini write-side LongMemEval-S MUST be rejected
    bad_raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    for job in bad_raw["jobs"]:
        if job["id"] == "lme_b2_deepseek_v3":
            job["account_key"] = "gemini"
            job["family"] = "gemini"
            job["model"] = "gemini4_low_effort"
            break
    with pytest.raises(ValueError, match="(?i)gemini"):
        MatrixSpec.from_dict(bad_raw)

    # Offline-mock execution covering L2 + LME B0/B1/B2 + multi-family Replays + baseline export + resume
    runs_dir = tmp_path / "matrix_runs"
    baseline_prefix = tmp_path / "baselines" / "v3.1-wave2-summary"
    sample_jobs = [
        "l2_gemini4_v3",
        "lme_b0_naive_rag",
        "lme_b1_deepseek_v2",
        "lme_b2_deepseek_v3",
        "lme_replay_gemini4",
        "lme_replay_claude55",
    ]
    mrunner = MatrixRunner(spec, repo_root=REPO_ROOT)
    mat_res = mrunner.run(
        runs_dir=runs_dir,
        matrix_id="wave2-offline-test",
        limit=2,
        offline_mock=True,
        only_jobs=sample_jobs,
        export_baseline=baseline_prefix,
        strict_verified=True,
    )
    assert mat_res["all_jobs_verified"] is True
    assert len(mat_res["jobs"]) == len(sample_jobs)
    md_path = Path(f"{baseline_prefix}.md")
    json_path = Path(f"{baseline_prefix}.json")
    assert md_path.is_file() and json_path.is_file()
    assert detect_unredacted_secrets(md_path.read_text(encoding="utf-8")) == []
    assert detect_unredacted_secrets(json_path.read_text(encoding="utf-8")) == []

    # Resume MUST skip all already-VERIFIED jobs
    resumed = mrunner.run(
        runs_dir=runs_dir,
        matrix_id="wave2-offline-test",
        limit=2,
        offline_mock=True,
        only_jobs=sample_jobs,
        resume=True,
    )
    assert all(j.get("status") == "resumed" or j.get("resumed") is True for j in resumed["jobs"])

    # Fail-closed baseline export: tampering one bundle's audit_report.json to INVALID excludes it
    first_job_dir = Path(mat_res["jobs"][0]["run_dir"])
    aud_path = first_job_dir / "audit_report.json"
    aud_data = json.loads(aud_path.read_text(encoding="utf-8"))
    aud_data["verdict"] = "INVALID"
    aud_path.write_text(json.dumps(aud_data, indent=2), encoding="utf-8")

    partial_sum = summarize_verified_matrix(Path(mat_res["matrix_run_dir"]), strict_all_verified=False)
    assert len(partial_sum["excluded_unverified_jobs"]) == 1
    assert partial_sum["excluded_unverified_jobs"][0]["job_id"] == mat_res["jobs"][0]["job_id"]
    with pytest.raises(ValueError, match="(?i)unverified|verified"):
        summarize_verified_matrix(Path(mat_res["matrix_run_dir"]), strict_all_verified=True)


def test_wave2_cli_longmemeval_and_matrix_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI matrix --dry-run, longmemeval --synthetic --audit, and Gemini write-side CLI guard."""
    rc_dry = cli_main(
        [
            "matrix",
            "--spec",
            str(REPO_ROOT / "eval" / "matrices" / "wave2_budget6_matrix.yaml"),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["safety_checks"]["within_budget"] is True
    assert dry_out["estimated_total_usd"] <= 6.00

    rc_lme = cli_main(
        [
            "longmemeval",
            "--synthetic",
            "--limit",
            "2",
            "--engine",
            "v3_full",
            "--model",
            "offline_mock",
            "--max-budget-usd",
            "1.0",
            "--pricing-tier",
            "off_peak",
            "--runs-dir",
            str(tmp_path / "cli_runs"),
            "--run-id",
            "cli-lme-smoke",
            "--audit",
            "--json",
        ]
    )
    assert rc_lme == 0
    lme_out = json.loads(capsys.readouterr().out)
    assert lme_out["audit"]["verdict"] == "VERIFIED"

    # CLI guard: refusing Gemini write-side LongMemEval-S consolidation (clean non-zero exit + message)
    rc_blocked = cli_main(
        [
            "longmemeval",
            "--synthetic",
            "--limit",
            "1",
            "--engine",
            "v3_full",
            "--model",
            "gemini4_low_effort",
            "--runs-dir",
            str(tmp_path / "cli_runs"),
        ]
    )
    assert rc_blocked != 0
    err_text = capsys.readouterr().err
    assert "gemini" in err_text.lower()


def test_anthropic_messages_fallback_and_authoritative_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guards for oaipro Claude /v1/messages + deprecated-temperature fallback and authoritative judge."""
    from eval.assertions import evaluate_consumer_answer
    from eval.providers import OpenAICompatProvider

    monkeypatch.setenv("EVAL_TEST_OAIPRO_KEY", "test-oaipro-key-0000")
    requests_seen: List[Dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append({"path": request.url.path, "has_temp": "temperature" in body})
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                403,
                json={"error": {"message": "模型 claude-sonnet-5-5 不支持 /v1/chat/completions 接口"}},
            )
        if request.url.path.endswith("/messages") and "temperature" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "`temperature` is deprecated for this model."}},
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_test_01",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": '{"ok": true}'}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 42, "output_tokens": 11},
            },
        )

    slot = ModelSlotConfig(
        provider="openai_compat",
        model="claude-sonnet-5-5",
        api_base="https://api.oaipro.com/v1",
        api_key_env="EVAL_TEST_OAIPRO_KEY",
    )
    prov = OpenAICompatProvider(slot, transport=httpx.MockTransport(_handler))
    res = prov.complete_json("Return JSON.", "Ping")
    assert res.parsed_json == {"ok": True}
    assert res.usage == {"prompt_tokens": 42, "completion_tokens": 11, "total_tokens": 53}
    assert [r["path"] for r in requests_seen] == ["/v1/chat/completions", "/v1/messages", "/v1/messages"]
    assert requests_seen[1]["has_temp"] is True and requests_seen[2]["has_temp"] is False

    # Authoritative judge overrides brittle substring mismatch while still enforcing must_not_contain
    class _PassJudge(ModelProvider):
        def complete_text(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> LLMCallResult:
            raise NotImplementedError

        def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> LLMCallResult:
            payload = json.loads(user_prompt)
            assert payload["reference_answer"] == "No record exists"
            return LLMCallResult(
                text='{"passed": true, "verdict": "PASS", "score": 1.0, "reason": "Semantic abstention matches"}',
                parsed_json={"passed": True, "verdict": "PASS", "score": 1.0, "reason": "Semantic abstention matches"},
                raw_response="{}",
                model="gpt-4.1-mini",
                provider="mock",
                usage={"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            )

    judge = _PassJudge(ModelSlotConfig(provider="mock", model="gpt-4.1-mini"))
    ev = evaluate_consumer_answer(
        "Your recalled memory does not include any information about that party.",
        {
            "reference_answer": "No record exists",
            "judge_authoritative": True,
            "must_contain_any": ["unanswerable"],
            "must_not_contain": ["chocolate cake"],
        },
        judge_provider=judge,
        query="What did I bake?",
    )
    assert ev["passed"] is True
    assert ev["failures"] == []
