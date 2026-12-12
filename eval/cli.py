"""Unified command-line interface for DreamWiki causal evaluation and reverse auditing."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 where supported to avoid Windows console encoding errors."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _default_runs_dir() -> Path:
    return Path(__file__).resolve().parent / "runs"


def _audit_exit_code(verdict: str) -> int:
    norm = str(verdict or "").strip().upper()
    if norm == "VERIFIED":
        return 0
    if norm == "CONTESTED":
        return 2
    return 1


_CANONICAL_KWARGS = frozenset(
    {
        "source_run_dir",
        "engine_profile",
        "model_profile",
        "scenarios",
        "scenarios_override",
        "dataset_manifest_override",
        "run_id",
        "runs_dir",
        "models_dir",
        "use_real_embeddings",
        "use_judge",
        "max_budget_usd",
        "pricing_tier",
        "budget_tracker",
        "budget_account_key",
        "repo_root",
    }
)


def _filter_kwargs(func: Callable[..., Any], candidates: Dict[str, Any]) -> Dict[str, Any]:
    """Filter candidate keyword arguments against a callable's signature without alias leaks."""
    sig = inspect.signature(func)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    accepted: Dict[str, Any] = {}
    for name in params:
        if name == "self":
            continue
        if name in candidates:
            accepted[name] = candidates[name]

    if accepts_varkw:
        for key in _CANONICAL_KWARGS:
            if key in candidates and key not in accepted and candidates[key] is not None:
                accepted[key] = candidates[key]
    return accepted


def _maybe_load_scenario_dicts(
    method: Callable[..., Any],
    raw_scenarios: Optional[List[str]],
    load_scenarios_fn: Optional[Callable[..., Any]],
) -> Any:
    """Resolve scenario arguments as dicts only if the runner explicitly annotates dict list input."""
    cleaned = [s for s in (raw_scenarios or []) if str(s).strip()] or None
    if load_scenarios_fn is None:
        return cleaned
    sig = inspect.signature(method)
    param = sig.parameters.get("scenarios")
    if param is None:
        return cleaned
    ann = str(param.annotation or "")
    if "Dict" in ann and "str" not in ann and "Path" not in ann:
        return load_scenarios_fn(cleaned)
    return cleaned


def _extract_run_dir_and_report(
    result: Any,
    runs_dir: Path,
) -> tuple[Optional[Path], Optional[Dict[str, Any]]]:
    run_dir: Optional[Path] = None
    report: Optional[Dict[str, Any]] = None

    if isinstance(result, (Path, str)):
        run_dir = Path(result).resolve()
    elif isinstance(result, dict):
        if result.get("run_dir"):
            run_dir = Path(str(result["run_dir"])).resolve()
        elif isinstance(result.get("manifest"), dict) and result["manifest"].get("run_dir"):
            run_dir = Path(str(result["manifest"]["run_dir"])).resolve()
        elif result.get("run_id"):
            candidate = (runs_dir / str(result["run_id"])).resolve()
            if candidate.is_dir():
                run_dir = candidate

        if isinstance(result.get("report"), dict):
            report = result["report"]
        elif "metrics" in result and "run_id" in result:
            report = result

    if report is None and run_dir is not None and (run_dir / "report.json").is_file():
        try:
            loaded = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                report = loaded
        except Exception:
            report = None

    return run_dir, report


def _emit_run_output(
    run_dir: Optional[Path],
    report: Optional[Dict[str, Any]],
    raw_result: Any,
    *,
    do_audit: bool,
    as_json: bool,
) -> int:
    audit_result: Optional[Dict[str, Any]] = None
    if do_audit:
        if run_dir is None or not run_dir.is_dir():
            print("Error: cannot run --audit because run_dir was not produced.", file=sys.stderr)
            return 1
        from .auditor import audit_run, render_audit_markdown

        audit_result = audit_run(run_dir, write_files=True)
    else:
        render_audit_markdown = None  # type: ignore[assignment]

    if as_json:
        payload: Dict[str, Any] = {
            "run_id": (report or {}).get("run_id") or (run_dir.name if run_dir else None),
            "run_dir": str(run_dir) if run_dir else None,
            "report": report if report is not None else (raw_result if isinstance(raw_result, dict) else None),
        }
        if audit_result is not None:
            payload["audit"] = audit_result
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        printed_report = False
        if run_dir is not None and (run_dir / "report.md").is_file():
            print((run_dir / "report.md").read_text(encoding="utf-8").rstrip())
            printed_report = True
        elif report is not None:
            from .report import render_report_markdown

            print(render_report_markdown(report).rstrip())
            printed_report = True
        elif run_dir is not None:
            print(f"Run completed: {run_dir}")
            printed_report = True

        if audit_result is not None and render_audit_markdown is not None:
            if printed_report:
                print("\n---\n")
            print(render_audit_markdown(audit_result).rstrip())

    if audit_result is not None:
        return _audit_exit_code(str(audit_result.get("verdict") or "INVALID"))
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    from .profiles import load_engine_profile, load_model_profile
    from .runner import EvalRunner

    load_scenarios_fn = getattr(sys.modules["eval.runner"], "load_scenarios", None)

    engine_profile = load_engine_profile(args.engine)
    model_profile = load_model_profile(args.model)
    runs_dir = Path(args.runs_dir).resolve() if args.runs_dir else _default_runs_dir()
    models_dir = Path(args.models_dir).resolve() if args.models_dir else None

    init_candidates: Dict[str, Any] = {
        "engine_profile": engine_profile,
        "model_profile": model_profile,
        "runs_dir": runs_dir,
        "models_dir": models_dir,
        "use_real_embeddings": bool(args.real_embeddings),
        "real_embeddings": bool(args.real_embeddings),
        "use_judge": bool(args.use_judge),
        "repo_root": Path(__file__).resolve().parents[1],
    }
    runner = EvalRunner(**_filter_kwargs(EvalRunner.__init__, init_candidates))

    scenarios_arg = _maybe_load_scenario_dicts(runner.run, args.scenarios, load_scenarios_fn)
    run_candidates: Dict[str, Any] = {
        "engine_profile": engine_profile,
        "model_profile": model_profile,
        "scenarios": scenarios_arg,
        "scenario_paths": args.scenarios or None,
        "scenario_names": args.scenarios or None,
        "scenario_ids": args.scenarios or None,
        "scenario_filters": args.scenarios or None,
        "run_id": args.run_id,
        "runs_dir": runs_dir,
        "models_dir": models_dir,
        "use_real_embeddings": bool(args.real_embeddings),
        "real_embeddings": bool(args.real_embeddings),
        "use_judge": bool(args.use_judge),
        "max_budget_usd": args.max_budget_usd,
        "pricing_tier": args.pricing_tier,
    }
    result = runner.run(**_filter_kwargs(runner.run, run_candidates))
    run_dir, report = _extract_run_dir_and_report(result, runs_dir)
    return _emit_run_output(
        run_dir,
        report,
        result,
        do_audit=bool(args.audit),
        as_json=bool(args.json),
    )


def _handle_replay(args: argparse.Namespace) -> int:
    from .profiles import EngineProfile, ModelProfile, load_engine_profile, load_model_profile
    from .runner import EvalRunner
    from .trace import RunManifest

    load_scenarios_fn = getattr(sys.modules["eval.runner"], "load_scenarios", None)

    source_run_dir = Path(args.source_run).resolve()
    if not source_run_dir.is_dir():
        print(f"Error: source run directory not found: {source_run_dir}", file=sys.stderr)
        return 1

    source_manifest: Dict[str, Any] = {}
    source_manifest_path = source_run_dir / "manifest.json"
    if source_manifest_path.is_file():
        source_manifest = RunManifest.load(source_manifest_path)

    if args.engine:
        engine_profile = load_engine_profile(args.engine)
    elif isinstance(source_manifest.get("engine_profile"), dict):
        engine_profile = EngineProfile.from_dict(source_manifest["engine_profile"])
    else:
        engine_profile = load_engine_profile("v3_full")

    if args.model:
        model_profile = load_model_profile(args.model)
    elif isinstance(source_manifest.get("model_profile"), dict):
        model_profile = ModelProfile.from_dict(source_manifest["model_profile"])
    else:
        model_profile = load_model_profile("offline_mock")

    runs_dir = Path(args.runs_dir).resolve() if args.runs_dir else _default_runs_dir()
    models_dir = Path(args.models_dir).resolve() if args.models_dir else None

    init_candidates: Dict[str, Any] = {
        "engine_profile": engine_profile,
        "model_profile": model_profile,
        "runs_dir": runs_dir,
        "models_dir": models_dir,
        "use_real_embeddings": bool(args.real_embeddings),
        "real_embeddings": bool(args.real_embeddings),
        "use_judge": bool(args.use_judge),
        "repo_root": Path(__file__).resolve().parents[1],
    }
    runner = EvalRunner(**_filter_kwargs(EvalRunner.__init__, init_candidates))

    scenarios_arg = _maybe_load_scenario_dicts(runner.replay, args.scenarios, load_scenarios_fn)
    replay_candidates: Dict[str, Any] = {
        "source_run_dir": source_run_dir,
        "source_run": source_run_dir,
        "source_dir": source_run_dir,
        "engine_profile": engine_profile,
        "model_profile": model_profile,
        "scenarios": scenarios_arg,
        "scenario_names": args.scenarios or None,
        "scenario_ids": args.scenarios or None,
        "scenario_filters": args.scenarios or None,
        "run_id": args.run_id,
        "runs_dir": runs_dir,
        "models_dir": models_dir,
        "use_real_embeddings": bool(args.real_embeddings),
        "real_embeddings": bool(args.real_embeddings),
        "use_judge": bool(args.use_judge),
        "max_budget_usd": args.max_budget_usd,
        "pricing_tier": args.pricing_tier,
    }
    result = runner.replay(**_filter_kwargs(runner.replay, replay_candidates))
    run_dir, report = _extract_run_dir_and_report(result, runs_dir)
    return _emit_run_output(
        run_dir,
        report,
        result,
        do_audit=bool(args.audit),
        as_json=bool(args.json),
    )


def _handle_diff(args: argparse.Namespace) -> int:
    from .diff import compare_runs, render_diff_markdown

    diff_data = compare_runs(Path(args.baseline), Path(args.candidate))
    if args.json:
        output_text = json.dumps(diff_data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    else:
        output_text = render_diff_markdown(diff_data)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8", newline="\n")

    print(output_text.rstrip())
    return 0


def _handle_audit(args: argparse.Namespace) -> int:
    from .auditor import audit_run, render_audit_markdown

    audit_data = audit_run(
        Path(args.run_dir),
        sample_pass_count=int(args.sample_pass),
        sample_seed=int(args.seed),
        baseline_dir=Path(args.baseline) if args.baseline else None,
        write_files=not bool(args.no_write),
    )
    if args.json:
        print(json.dumps(audit_data, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(render_audit_markdown(audit_data).rstrip())
    return _audit_exit_code(str(audit_data.get("verdict") or "INVALID"))


def _handle_longmemeval(args: argparse.Namespace) -> int:
    from .budget import infer_account_key
    from .datasets.longmemeval import (
        build_synthetic_longmemeval_sample,
        convert_slice_to_scenarios,
        load_longmemeval_dataset,
    )
    from .matrix import _build_lme_dataset_manifest
    from .profiles import load_engine_profile, load_model_profile
    from .runner import EvalRunner

    engine_profile = load_engine_profile(args.engine)
    model_profile = load_model_profile(args.model)

    # Enforce Gemini $40 monthly credit protection on LongMemEval-S write-side runs
    if engine_profile.mode != "naive_rag":
        gemini_hit = any(
            infer_account_key(slot.model) == "gemini"
            for slot in (
                model_profile.dream_triage,
                model_profile.dream_consolidate,
                model_profile.consumer,
            )
        ) or ("gemini" in model_profile.name.lower())
        if gemini_hit:
            print(
                "Error: Gemini $40 monthly credit protection forbids running LongMemEval-S write-side "
                "consolidation on Gemini models. Use DeepSeek/Qwen for write-side runs and "
                "'python -m eval.cli replay' for Gemini evaluation.",
                file=sys.stderr,
            )
            return 1

    batch_char_budget = max(2000, int(args.batch_char_budget))
    max_batches = max(1, int(args.max_batches))
    limit = max(1, int(args.limit))
    seed = int(args.seed)

    if engine_profile.mode == "dreamwiki" and engine_profile.dream_batch_char_budget is None:
        engine_profile.dream_batch_char_budget = batch_char_budget

    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = Path(args.runs_dir).resolve() if args.runs_dir else _default_runs_dir()
    models_dir = Path(args.models_dir).resolve() if args.models_dir else None

    if args.synthetic:
        records = build_synthetic_longmemeval_sample(
            num_questions=max(limit, 30),
            sessions_per_question=40,
            seed=seed,
        )
        source_path: Optional[Path] = None
    else:
        records, source_path = load_longmemeval_dataset(
            cache_dir=args.cache_dir,
            download=bool(args.download),
            proxy=args.proxy,
        )

    scenarios = convert_slice_to_scenarios(
        records,
        limit=limit,
        seed=seed,
        batch_char_budget=batch_char_budget,
        max_batches=max_batches,
        source_path=source_path,
    )
    dataset_manifest_override = _build_lme_dataset_manifest(
        scenarios,
        source_path=source_path,
        repo_root=repo_root,
        limit=limit,
        seed=seed,
        batch_char_budget=batch_char_budget,
        max_batches=max_batches,
    )

    runner = EvalRunner(
        repo_root=repo_root,
        runs_dir=runs_dir,
        use_real_embeddings=bool(args.real_embeddings),
        models_dir=models_dir,
    )
    result = runner.run(
        engine_profile=engine_profile,
        model_profile=model_profile,
        run_id=args.run_id,
        use_judge=bool(args.use_judge),
        scenarios_override=scenarios,
        max_budget_usd=args.max_budget_usd,
        pricing_tier=args.pricing_tier,
        dataset_manifest_override=dataset_manifest_override,
    )
    run_dir, report = _extract_run_dir_and_report(result, runs_dir)
    return _emit_run_output(
        run_dir,
        report,
        result,
        do_audit=bool(args.audit),
        as_json=bool(args.json),
    )


def _handle_matrix(args: argparse.Namespace) -> int:
    from .matrix import MatrixRunner, MatrixSpec

    repo_root = Path(__file__).resolve().parents[1]
    spec = MatrixSpec.load(args.spec)
    runner = MatrixRunner(spec, repo_root=repo_root)

    only_jobs: Optional[List[str]] = None
    if args.only:
        parsed_only: List[str] = []
        for item in args.only:
            for part in str(item or "").split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in parsed_only:
                    parsed_only.append(cleaned)
        if parsed_only:
            only_jobs = parsed_only

    if args.dry_run:
        plan = runner.dry_run(
            limit=args.limit,
            max_total_budget_usd=args.max_total_budget_usd,
            pricing_tier=args.pricing_tier,
            only_jobs=only_jobs,
            offline_mock=bool(args.offline_mock),
        )
        if args.json:
            json_out = {k: v for k, v in plan.items() if k != "markdown"}
            print(json.dumps(json_out, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(str(plan.get("markdown") or "").rstrip())
        return 0 if bool((plan.get("safety_checks") or {}).get("within_budget")) else 1

    runs_dir = Path(args.runs_dir).resolve() if args.runs_dir else _default_runs_dir()
    models_dir = Path(args.models_dir).resolve() if args.models_dir else None

    result = runner.run(
        runs_dir=runs_dir,
        matrix_id=args.matrix_id,
        limit=args.limit,
        seed=args.seed,
        max_total_budget_usd=args.max_total_budget_usd,
        pricing_tier=args.pricing_tier,
        offline_mock=bool(args.offline_mock),
        use_real_embeddings=bool(args.real_embeddings),
        only_jobs=only_jobs,
        resume=bool(args.resume),
        download_dataset=bool(args.download),
        proxy=args.proxy,
        export_baseline=args.export_baseline,
        strict_verified=bool(args.strict_verified),
        models_dir=models_dir,
    )

    if args.json:
        json_out = {k: v for k, v in result.items() if k not in ("markdown", "verified_summary")}
        if isinstance(result.get("verified_summary"), dict):
            json_out["verified_summary"] = {
                k: v for k, v in result["verified_summary"].items() if k != "markdown"
            }
        print(json.dumps(json_out, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(str(result.get("markdown") or "").rstrip())

    if bool(result.get("all_jobs_verified")):
        return 0
    verdicts = [str(j.get("audit_verdict") or "").upper() for j in (result.get("jobs") or [])]
    if verdicts and all(v in ("VERIFIED", "CONTESTED") for v in verdicts) and not result.get("budget_halted"):
        return 2
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser with run, replay, diff, audit, longmemeval, and matrix subcommands."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.cli",
        description="DreamWiki Causal Evaluation Harness & Four-Layer Reverse Auditor.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: run
    p_run = subparsers.add_parser(
        "run",
        help="Execute L2 timeline scenarios inside physically isolated sandboxes.",
    )
    p_run.add_argument(
        "--engine",
        default="v3_full",
        help="Built-in EngineProfile name or YAML/JSON path (default: v3_full).",
    )
    p_run.add_argument(
        "--model",
        default="offline_mock",
        help="Built-in ModelProfile name or YAML/JSON path (default: offline_mock).",
    )
    p_run.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional scenario names, IDs, or YAML paths (defaults to all built-in scenarios).",
    )
    p_run.add_argument("--run-id", default=None, help="Explicit immutable run_id.")
    p_run.add_argument("--runs-dir", default=None, help="Root directory for run bundles (default: eval/runs).")
    p_run.add_argument("--use-judge", action="store_true", help="Enable optional LLM judge evaluation.")
    p_run.add_argument(
        "--real-embeddings",
        action="store_true",
        help="Use fastembed ONNX embeddings instead of deterministic offline embeddings.",
    )
    p_run.add_argument("--models-dir", default=None, help="Optional fastembed ONNX model cache directory.")
    p_run.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Optional hard USD budget cap for this run; halts gracefully on breach.",
    )
    p_run.add_argument(
        "--pricing-tier",
        choices=["off_peak", "peak"],
        default="off_peak",
        help="LLM pricing tier used for cost accounting and budget guard (default: off_peak).",
    )
    p_run.add_argument(
        "--audit",
        action="store_true",
        help="Run the four-layer reverse auditor immediately after execution.",
    )
    p_run.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")
    p_run.set_defaults(handler=_handle_run)

    # Subcommand: replay
    p_replay = subparsers.add_parser(
        "replay",
        help="Run Frozen Brain Replay (E4-E6) against a previously recorded sandbox run.",
    )
    p_replay.add_argument(
        "--source-run",
        required=True,
        help="Path to the frozen source run directory containing sandbox Git commits.",
    )
    p_replay.add_argument(
        "--engine",
        default=None,
        help="Optional EngineProfile override (defaults to source run manifest profile).",
    )
    p_replay.add_argument(
        "--model",
        default=None,
        help="Optional ModelProfile override (defaults to source run manifest profile).",
    )
    p_replay.add_argument("--run-id", default=None, help="Explicit immutable run_id for the replay run.")
    p_replay.add_argument("--runs-dir", default=None, help="Root directory for replay run bundles.")
    p_replay.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional subset of scenario IDs or YAML paths to replay.",
    )
    p_replay.add_argument("--use-judge", action="store_true", help="Enable optional LLM judge evaluation.")
    p_replay.add_argument(
        "--real-embeddings",
        action="store_true",
        help="Use fastembed ONNX embeddings instead of deterministic offline embeddings.",
    )
    p_replay.add_argument("--models-dir", default=None, help="Optional fastembed ONNX model cache directory.")
    p_replay.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Optional hard USD budget cap for this replay run; halts gracefully on breach.",
    )
    p_replay.add_argument(
        "--pricing-tier",
        choices=["off_peak", "peak"],
        default="off_peak",
        help="LLM pricing tier used for cost accounting and budget guard (default: off_peak).",
    )
    p_replay.add_argument(
        "--audit",
        action="store_true",
        help="Run the four-layer reverse auditor immediately after replay.",
    )
    p_replay.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")
    p_replay.set_defaults(handler=_handle_replay)

    # Subcommand: diff
    p_diff = subparsers.add_parser(
        "diff",
        help="Compare baseline and candidate causal evaluation runs.",
    )
    p_diff.add_argument("--baseline", required=True, help="Path to baseline run directory.")
    p_diff.add_argument("--candidate", required=True, help="Path to candidate run directory.")
    p_diff.add_argument("--json", action="store_true", help="Emit JSON diff output instead of Markdown.")
    p_diff.add_argument("--out", default=None, help="Optional output file path for diff report.")
    p_diff.set_defaults(handler=_handle_diff)

    # Subcommand: audit
    p_audit = subparsers.add_parser(
        "audit",
        help="Execute independent four-layer reverse audit over an evaluation run bundle.",
    )
    p_audit.add_argument("--run-dir", required=True, help="Path to the evaluation run directory to audit.")
    p_audit.add_argument(
        "--baseline",
        default=None,
        help="Optional baseline run directory for single-variable comparability verification.",
    )
    p_audit.add_argument(
        "--sample-pass",
        type=int,
        default=5,
        help="Maximum number of PASS E6_VERDICT events to randomly sample in Layer 3 (default: 5).",
    )
    p_audit.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for PASS verdict sampling (default: 42).",
    )
    p_audit.add_argument(
        "--no-write",
        action="store_true",
        help="Do not write audit_report.json or audit_report.md into the run directory.",
    )
    p_audit.add_argument("--json", action="store_true", help="Emit JSON audit output instead of Markdown.")
    p_audit.set_defaults(handler=_handle_audit)

    # Subcommand: longmemeval
    p_lme = subparsers.add_parser(
        "longmemeval",
        help="Run a stratified LongMemEval-S slice inside isolated DreamWiki sandboxes.",
    )
    p_lme.add_argument(
        "--synthetic",
        action="store_true",
        help="Use built-in zero-network synthetic LongMemEval-S benchmark fixture.",
    )
    p_lme.add_argument(
        "--cache-dir",
        default=None,
        help="Local cache directory for longmemeval_s_cleaned.json (default: eval/datasets_cache).",
    )
    p_lme.add_argument(
        "--download",
        action="store_true",
        help="Download longmemeval_s_cleaned.json into cache-dir if missing.",
    )
    p_lme.add_argument(
        "--proxy",
        default=None,
        help="Optional HTTP/HTTPS proxy URL for dataset download.",
    )
    p_lme.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Number of stratified LongMemEval-S questions to evaluate (default: 30).",
    )
    p_lme.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic stratified sampling seed (default: 42).",
    )
    p_lme.add_argument(
        "--batch-char-budget",
        type=int,
        default=38000,
        help="Dream batch character budget for session packing and consolidation (default: 38000).",
    )
    p_lme.add_argument(
        "--max-batches",
        type=int,
        default=12,
        help="Maximum Dream consolidation batches per question (default: 12).",
    )
    p_lme.add_argument(
        "--engine",
        default="v3_full",
        help="Built-in EngineProfile name or YAML/JSON path (default: v3_full).",
    )
    p_lme.add_argument(
        "--model",
        default="offline_mock",
        help="Built-in ModelProfile name or YAML/JSON path (default: offline_mock).",
    )
    p_lme.add_argument("--run-id", default=None, help="Explicit immutable run_id.")
    p_lme.add_argument("--runs-dir", default=None, help="Root directory for run bundles (default: eval/runs).")
    p_lme.add_argument("--use-judge", action="store_true", help="Enable optional LLM judge evaluation.")
    p_lme.add_argument(
        "--real-embeddings",
        action="store_true",
        help="Use fastembed ONNX embeddings instead of deterministic offline embeddings.",
    )
    p_lme.add_argument("--models-dir", default=None, help="Optional fastembed ONNX model cache directory.")
    p_lme.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Optional hard USD budget cap for this run; halts gracefully on breach.",
    )
    p_lme.add_argument(
        "--pricing-tier",
        choices=["off_peak", "peak"],
        default="off_peak",
        help="LLM pricing tier used for cost accounting and budget guard (default: off_peak).",
    )
    p_lme.add_argument(
        "--audit",
        action="store_true",
        help="Run the four-layer reverse auditor immediately after execution.",
    )
    p_lme.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")
    p_lme.set_defaults(handler=_handle_longmemeval)

    # Subcommand: matrix
    p_mat = subparsers.add_parser(
        "matrix",
        help="Plan or execute a declarative multi-family evaluation matrix under hard budget caps.",
    )
    p_mat.add_argument(
        "--spec",
        required=True,
        help="Path to declarative YAML/JSON matrix specification (e.g. eval/matrices/wave2_budget6_matrix.yaml).",
    )
    p_mat.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pre-flight safety checks and deterministic USD cost estimation without executing jobs.",
    )
    p_mat.add_argument(
        "--offline-mock",
        action="store_true",
        help="Execute the full matrix offline with mock providers and synthetic LongMemEval-S data.",
    )
    p_mat.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override LongMemEval-S slice question limit (e.g. 2 for smoke check, 30 for Scheme B).",
    )
    p_mat.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override LongMemEval-S deterministic sampling seed.",
    )
    p_mat.add_argument(
        "--max-total-budget-usd",
        type=float,
        default=None,
        help="Override global hard USD budget ceiling shared across all matrix jobs.",
    )
    p_mat.add_argument(
        "--pricing-tier",
        choices=["off_peak", "peak"],
        default=None,
        help="Override pricing tier (off_peak or peak).",
    )
    p_mat.add_argument("--runs-dir", default=None, help="Root directory for matrix run bundles (default: eval/runs).")
    p_mat.add_argument("--matrix-id", default=None, help="Explicit matrix run identifier (recommended with --resume).")
    p_mat.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of job IDs to execute (space- or comma-separated).",
    )
    p_mat.add_argument(
        "--resume",
        action="store_true",
        help="Skip jobs whose audit_report.json already exists with VERIFIED status and restore their spend.",
    )
    p_mat.add_argument(
        "--download",
        action="store_true",
        help="Download longmemeval_s_cleaned.json into cache-dir if missing.",
    )
    p_mat.add_argument(
        "--proxy",
        default=None,
        help="Optional HTTP/HTTPS proxy URL for dataset download.",
    )
    p_mat.add_argument(
        "--real-embeddings",
        action="store_true",
        help="Use fastembed ONNX embeddings instead of deterministic offline embeddings.",
    )
    p_mat.add_argument("--models-dir", default=None, help="Optional fastembed ONNX model cache directory.")
    p_mat.add_argument(
        "--export-baseline",
        default=None,
        help="Output path prefix for sanitized VERIFIED baseline export (writes <prefix>.md and <prefix>.json).",
    )
    p_mat.add_argument(
        "--strict-verified",
        action="store_true",
        help="Fail baseline export if any job in the matrix does not achieve VERIFIED audit status.",
    )
    p_mat.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")
    p_mat.set_defaults(handler=_handle_matrix)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning process exit code."""
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
