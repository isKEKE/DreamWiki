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
        "run_id",
        "runs_dir",
        "models_dir",
        "use_real_embeddings",
        "use_judge",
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


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser with run, replay, diff, and audit subcommands."""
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
