#!/usr/bin/env python3
"""Clean-Room Deep Dream Surgeon orchestrator with pluggable strong-agent drivers.

Guarantees (R6, CD-02, CD-03, CD-04):
  1. Strict Clean-Room mount & env guard (`validate_clean_room_mounts`): blocks any host
     `.gemini`, `.pi`, `.codex`, `.antigravity`, `personal-memory`, `.ssh`, `docker.sock`,
     or sensitive credential env leaks before launching a container.
  2. Triple-AND trigger gate enforcement: unless `--force` is passed, skips execution
     immediately when `/audit/health -> trigger_gate.should_trigger` is False.
  3. Isolated branch output (`deep-dream/YYYY-MM-DD`): clones the source repository into an
     isolated working copy and NEVER modifies or pushes `main`.
  4. Automatic Gate 1 + Gate 2 execution (`verify_gates.run_all_gates`) after driver execution.
"""

from __future__ import annotations

import abc
import argparse
import datetime
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SURGEON_DIR = Path(__file__).resolve().parent
REPO_ROOT = SURGEON_DIR.parent
if str(SURGEON_DIR) not in sys.path:
    sys.path.insert(0, str(SURGEON_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools_cli import cmd_xray  # noqa: E402
from verify_gates import run_all_gates  # noqa: E402

try:
    from eval.docker_probe import FORBIDDEN_HOST_MOUNT_PATTERNS  # type: ignore
except Exception:
    FORBIDDEN_HOST_MOUNT_PATTERNS = (
        ".gemini/config",
        ".gemini",
        ".pi",
        ".codex",
        ".antigravity",
        ".config/antigravity",
        "appdata/roaming/antigravity",
        "appdata/local/antigravity",
        "personal-memory",
        "personal_memory",
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        "docker.sock",
    )

_SEGMENT_BOUNDARY_RE = tuple(
    re.compile(rf"(?:^|[/:=,\s~\\]){re.escape(pat)}(?:$|[/:=,\s\\])", re.IGNORECASE)
    for pat in (".gemini", ".pi", ".codex", ".antigravity", ".ssh", ".aws", ".gnupg", ".kube")
)
_SUBSTRING_FORBIDDEN = (
    ".gemini/config",
    ".config/antigravity",
    "appdata/roaming/antigravity",
    "appdata/local/antigravity",
    "personal-memory",
    "personal_memory",
    "docker.sock",
    "mem_hook.py",
)
_BROAD_HOST_ROOTS = {"", "~", "$home", "${home}", "%userprofile%", "/root", "/home", "/users", "/etc", "/"}
_DRIVE_ROOT_RE = re.compile(r"^[a-z]:(?:/users)?$", re.IGNORECASE)
_PROTECTED_BRANCHES = {"main", "master", "develop", "production"}


class CleanRoomViolationError(ValueError):
    """Raised when a surgeon launch spec violates Clean-Room isolation or branch safety."""


def _extract_mount_source(mount_spec: str) -> str:
    norm = (mount_spec or "").strip().replace("\\", "/")
    if "source=" in norm or "src=" in norm:
        for part in norm.split(","):
            k, _, v = part.partition("=")
            if k.strip().lower() in ("source", "src"):
                return v.strip()
    # Standard `-v host:container[:opts]`, handling Windows drive letters like `C:/foo:/bar`
    if re.match(r"^[A-Za-z]:/", norm):
        rest = norm[2:]
        src_part = norm[:2] + rest.split(":", 1)[0]
        return src_part
    return norm.split(":", 1)[0]


def validate_clean_room_mounts(
    mounts: Sequence[str],
    extra_env: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Validate Docker volume mounts & environment overrides against Clean-Room isolation rules.

    Raises `CleanRoomViolationError` if any host hook dir, personal memory repo, credential dir,
    or host root is mounted. Returns normalized mount list on success.
    """
    validated: List[str] = []
    for raw_m in mounts or []:
        spec = str(raw_m or "").strip()
        if not spec:
            continue
        norm = spec.replace("\\", "/")
        low = norm.lower()
        src = _extract_mount_source(norm).lower().rstrip("/")

        if src in _BROAD_HOST_ROOTS or _DRIVE_ROOT_RE.match(src):
            raise CleanRoomViolationError(f"Clean-Room violation: broad host root mount blocked ({spec})")
        for sub in _SUBSTRING_FORBIDDEN:
            if sub in low:
                raise CleanRoomViolationError(f"Clean-Room violation: forbidden host path '{sub}' in mount ({spec})")
        for pat_re in _SEGMENT_BOUNDARY_RE:
            if pat_re.search(norm):
                raise CleanRoomViolationError(
                    f"Clean-Room violation: forbidden host config/credential directory in mount ({spec})"
                )
        validated.append(spec)

    if extra_env:
        for k, v in extra_env.items():
            ku = str(k).strip().upper()
            if ku == "AGY_DISABLE_HOST_HOOKS" and str(v).strip() not in ("1", "true", "yes"):
                raise CleanRoomViolationError("Clean-Room violation: AGY_DISABLE_HOST_HOOKS must remain enabled (1)")
            if ku in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME") and any(
                sub in str(v).lower().replace("\\", "/") for sub in (".gemini", "users/", "/home/")
            ):
                raise CleanRoomViolationError(f"Clean-Room violation: host home leak via env {k}={v}")

    return validated


def _rmtree_force(path: Path) -> None:
    def _on_err(func, p, exc_info):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            func(p)
        except Exception:
            pass

    if path.exists():
        shutil.rmtree(path, onerror=_on_err)


def _git(args: Sequence[str], cwd: Path, *, check: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {res.stderr or res.stdout}")
    return res


def _build_surgeon_prompt(xray_path: Path, skill_path: Path, output_manifest_path: Path) -> str:
    return (
        f"Read the Deep Dream Surgeon protocol at `{skill_path}` and the 0-LLM X-Ray report at `{xray_path}`.\n"
        "Follow the mandatory ReAct investigation order (X-Ray -> `git log -p` / `dreamwiki-ro search-raw` / `dreamwiki-ro graph`) "
        "before editing any card.\n"
        "Execute ONLY high-precision anti-bloat edits (merge duplicates, resolve contradictions with bidirectional supersedes, "
        "split IQR bloated cards, repair L0 drift) while keeping healthy cards untouched, leaving `wiki/profile/*` untouched, "
        "preserving all hard facts, and respecting the <= 15% blast-radius ceiling.\n"
        f"Write the required `gc-manifest.json` strictly matching schema `dreamwiki.gc_manifest.v1` to `{output_manifest_path}`.\n"
        "Do NOT touch or switch to branch `main`."
    )


class SurgeonDriver(abc.ABC):
    """Pluggable external strong-agent driver contract (AGY Claude / Pi / Codex / Mock)."""

    driver_name: str = "base"

    @abc.abstractmethod
    def execute(
        self,
        *,
        work_repo: Path,
        xray_report: Dict[str, Any],
        skill_path: Path,
        output_manifest_path: Path,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Run surgical edits inside `work_repo` on the checked-out isolated branch."""


class AgyClaudeDriver(SurgeonDriver):
    """Default Deep Dream driver: Clean-Room Docker AGY CLI pinned to idle Claude Opus 5.5 pool."""

    driver_name = "agy-claude-opus-5.5"

    def __init__(
        self,
        *,
        image: str = "dreamwiki-surgeon:latest",
        model: str = "claude-opus-5-5-high",
        docker_cmd: Sequence[str] = ("docker",),
        auth_volume: str = "surgeon_auth",
        hub_url: str = "http://127.0.0.1:8788",
        api_token: str = "",
        extra_mounts: Sequence[str] = (),
        docker_network: str = "",
        host_clean_room: bool = False,
        timeout_s: int = 600,
    ) -> None:
        self.image = image
        self.model = model
        self.docker_cmd = list(docker_cmd)
        self.auth_volume = auth_volume
        self.hub_url = hub_url
        self.api_token = api_token
        self.extra_mounts = list(extra_mounts)
        self.docker_network = (docker_network or os.environ.get("SURGEON_DOCKER_NETWORK", "")).strip()
        self.host_clean_room = host_clean_room
        self.timeout_s = timeout_s

    def build_docker_command(self, work_repo: Path, prompt: str) -> List[str]:
        mounts = [
            f"{work_repo.resolve()}:/workspace",
            *self.extra_mounts,
        ]
        if self.auth_volume:
            # Persist isolated container HOME (covers .config, .local, and agy CLI settings/tokens)
            # without ever mounting host ~/.gemini or personal hooks.
            mounts.append(f"{self.auth_volume}:/tmp/surgeon_home")

        env_map = {
            "AGY_DISABLE_HOST_HOOKS": "1",
            "DREAMWIKI_SURGEON_CLEAN_ROOM": "1",
            "DREAMWIKI_HUB_URL": self.hub_url,
            "SURGEON_MODEL": self.model,
        }
        if self.api_token:
            env_map["MEMORY_API_TOKEN"] = self.api_token
        for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"):
            val = os.environ.get(proxy_key, "").strip()
            if val:
                env_map[proxy_key] = val

        validated_mounts = validate_clean_room_mounts(mounts, extra_env=env_map)

        cmd = [
            *self.docker_cmd,
            "run",
            "--rm",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges",
            "--workdir",
            "/workspace",
        ]
        if self.docker_network:
            cmd.extend(["--network", self.docker_network])
        for k, v in env_map.items():
            cmd.extend(["-e", f"{k}={v}"])
        for m in validated_mounts:
            cmd.extend(["-v", m])
        agy_cmd = [
            "agy",
            "-p",
            prompt,
            "--dangerously-skip-permissions",
            "--output-format",
            "json",
            "--print-timeout",
            f"{self.timeout_s}s",
        ]
        if self.model:
            agy_cmd.extend(["--model", self.model])
        cmd.extend([self.image, *agy_cmd])
        return cmd

    def execute(
        self,
        *,
        work_repo: Path,
        xray_report: Dict[str, Any],
        skill_path: Path,
        output_manifest_path: Path,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        xray_path = work_repo / ".surgeon_xray.json"
        xray_path.write_text(json.dumps(xray_report, ensure_ascii=False, indent=2), encoding="utf-8")
        prompt = _build_surgeon_prompt(
            Path("/workspace/.surgeon_xray.json") if not self.host_clean_room else xray_path,
            Path("/opt/surgeon/skills/deep-dream/SKILL.md") if not self.host_clean_room else skill_path,
            Path("/workspace") / output_manifest_path.name if not self.host_clean_room else output_manifest_path,
        )

        if self.host_clean_room:
            # OD-01 Option B fallback: host Clean-Room sandbox with isolated temp HOME and disabled hooks
            with tempfile.TemporaryDirectory(prefix="surgeon_clean_home_") as clean_home:
                env = os.environ.copy()
                env["HOME"] = clean_home
                env["USERPROFILE"] = clean_home
                env["XDG_CONFIG_HOME"] = str(Path(clean_home) / ".config")
                env["AGY_DISABLE_HOST_HOOKS"] = "1"
                env["DREAMWIKI_SURGEON_CLEAN_ROOM"] = "1"
                env["DREAMWIKI_HUB_URL"] = self.hub_url
                cmd = [
                    "agy",
                    "-p",
                    prompt,
                    "--dangerously-skip-permissions",
                    "--output-format",
                    "json",
                    "--print-timeout",
                    f"{self.timeout_s}s",
                ]
                if self.model:
                    cmd.extend(["--model", self.model])
                res = subprocess.run(
                    cmd,
                    cwd=str(work_repo),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                )
        else:
            cmd = self.build_docker_command(work_repo, prompt)
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
            )

        # Clean transient xray file from git working copy
        if xray_path.exists():
            xray_path.unlink(missing_ok=True)

        parsed_json: Optional[Dict[str, Any]] = None
        raw_out = (res.stdout or "").strip()
        if raw_out.startswith("{"):
            try:
                cand = json.loads(raw_out)
                if isinstance(cand, dict):
                    parsed_json = cand
            except Exception:
                parsed_json = None

        out_payload: Dict[str, Any] = {
            "driver": self.driver_name,
            "mode": "host_clean_room" if self.host_clean_room else "docker_clean_room",
            "model": self.model,
            "returncode": res.returncode,
            "stdout_tail": (res.stdout or "")[-2000:],
            "stderr_tail": (res.stderr or "")[-1000:],
            "ok": res.returncode == 0 and (parsed_json is None or parsed_json.get("status", "SUCCESS") == "SUCCESS"),
        }
        if parsed_json:
            for k in ("conversation_id", "status", "duration_seconds", "num_turns", "usage", "error"):
                if k in parsed_json:
                    out_payload[k] = parsed_json[k]
        return out_payload


class PluggableCliDriver(SurgeonDriver):
    """Pluggable Clean-Room Docker adapter for Pi Agents (`pi`) or Codex CLI (`codex`)."""

    def __init__(
        self,
        cli_kind: str = "pi",
        *,
        image: str = "dreamwiki-surgeon:latest",
        model: str = "",
        docker_cmd: Sequence[str] = ("docker",),
        auth_volume: str = "surgeon_auth",
        hub_url: str = "http://127.0.0.1:8788",
        api_token: str = "",
        extra_mounts: Sequence[str] = (),
        timeout_s: int = 600,
    ) -> None:
        kind = cli_kind.strip().lower()
        if kind not in ("pi", "codex"):
            raise ValueError(f"Unsupported cli_kind: {cli_kind} (expected 'pi' or 'codex')")
        self.cli_kind = kind
        self.driver_name = f"pluggable-{kind}"
        self.image = image
        self.model = model
        self.docker_cmd = list(docker_cmd)
        self.auth_volume = auth_volume
        self.hub_url = hub_url
        self.api_token = api_token
        self.extra_mounts = list(extra_mounts)
        self.timeout_s = timeout_s

    def build_docker_command(self, work_repo: Path, prompt: str) -> List[str]:
        mounts = [f"{work_repo.resolve()}:/workspace", *self.extra_mounts]
        if self.auth_volume:
            mounts.append(f"{self.auth_volume}:/tmp/surgeon_home")
        env_map = {
            "AGY_DISABLE_HOST_HOOKS": "1",
            "DREAMWIKI_SURGEON_CLEAN_ROOM": "1",
            "DREAMWIKI_HUB_URL": self.hub_url,
        }
        if self.api_token:
            env_map["MEMORY_API_TOKEN"] = self.api_token
        validated_mounts = validate_clean_room_mounts(mounts, extra_env=env_map)

        cmd = [
            *self.docker_cmd,
            "run",
            "--rm",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges",
            "--workdir",
            "/workspace",
        ]
        for k, v in env_map.items():
            cmd.extend(["-e", f"{k}={v}"])
        for m in validated_mounts:
            cmd.extend(["-v", m])

        if self.cli_kind == "pi":
            agent_cmd = ["pi", "-p", prompt]
            if self.model:
                agent_cmd.extend(["--model", self.model])
        else:
            agent_cmd = ["codex", "exec", prompt]
            if self.model:
                agent_cmd.extend(["-m", self.model])
        cmd.extend([self.image, *agent_cmd])
        return cmd

    def execute(
        self,
        *,
        work_repo: Path,
        xray_report: Dict[str, Any],
        skill_path: Path,
        output_manifest_path: Path,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        xray_path = work_repo / ".surgeon_xray.json"
        xray_path.write_text(json.dumps(xray_report, ensure_ascii=False, indent=2), encoding="utf-8")
        prompt = _build_surgeon_prompt(
            Path("/workspace/.surgeon_xray.json"),
            Path("/opt/surgeon/skills/deep-dream/SKILL.md"),
            Path("/workspace") / output_manifest_path.name,
        )
        cmd = self.build_docker_command(work_repo, prompt)
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_s,
        )
        if xray_path.exists():
            xray_path.unlink(missing_ok=True)
        return {
            "driver": self.driver_name,
            "mode": "docker_clean_room",
            "model": self.model,
            "returncode": res.returncode,
            "stdout_tail": (res.stdout or "")[-2000:],
            "stderr_tail": (res.stderr or "")[-1000:],
            "ok": res.returncode == 0,
        }


class MockSurgeonDriver(SurgeonDriver):
    """Deterministic offline driver for testing the full Deep Dream orchestration & gates."""

    driver_name = "mock-surgeon"

    def __init__(
        self,
        apply_fn: Optional[Callable[[Path, Dict[str, Any], Path], Dict[str, Any]]] = None,
    ) -> None:
        self.apply_fn = apply_fn

    def execute(
        self,
        *,
        work_repo: Path,
        xray_report: Dict[str, Any],
        skill_path: Path,
        output_manifest_path: Path,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        if callable(self.apply_fn):
            manifest = self.apply_fn(work_repo, xray_report, output_manifest_path)
            if isinstance(manifest, dict) and not output_manifest_path.exists():
                output_manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            default_manifest = {
                "schema_version": "dreamwiki.gc_manifest.v1",
                "run_date": datetime.date.today().isoformat(),
                "driver": self.driver_name,
                "operations": [],
                "dropped_facts": [],
                "deferred_profile_proposals": [],
                "summary": "No-op dry mock run",
            }
            output_manifest_path.write_text(json.dumps(default_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"driver": self.driver_name, "mode": "mock", "ok": True, "returncode": 0}


def run_deep_dream_cycle(
    *,
    source_repo: str,
    driver: SurgeonDriver,
    xray_report: Optional[Dict[str, Any]] = None,
    hub_url: str = "",
    api_token: str = "",
    golden_queries: Optional[Sequence[Dict[str, Any]]] = None,
    embed_provider: Any = None,
    output_dir: Optional[Path] = None,
    run_date: Optional[str] = None,
    force: bool = False,
    dry_run: bool = True,
    push_isolated_branch: bool = False,
    max_blast_ratio: float = 0.15,
    max_score_drop: float = 0.12,
) -> Dict[str, Any]:
    """Orchestrate 0-LLM X-Ray triple-AND gate -> isolated clone -> surgeon -> Gate 1+2."""
    date_str = (run_date or datetime.date.today().isoformat())[:10]
    branch_name = f"deep-dream/{date_str}"
    if branch_name.lower() in _PROTECTED_BRANCHES:
        raise CleanRoomViolationError(f"Refusing to run surgeon on protected branch: {branch_name}")

    # 1. Fetch or reuse 0-LLM X-Ray report & enforce triple-AND trigger gate
    report = xray_report if xray_report is not None else cmd_xray(hub_url, api_token=api_token)
    gate = report.get("trigger_gate") or {}
    if not force and not bool(gate.get("should_trigger", False)):
        return {
            "status": "skipped_by_gate",
            "branch": branch_name,
            "reasons": gate.get("reasons") or ["trigger_gate_closed"],
            "trigger_gate": gate,
            "driver": driver.driver_name,
        }

    skill_path = SURGEON_DIR / "skills" / "deep-dream" / "SKILL.md"
    run_root = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix=f"deep_dream_{date_str}_"))
    run_root.mkdir(parents=True, exist_ok=True)
    before_dir = run_root / "before_repo"
    work_dir = run_root / "work_repo"
    if before_dir.exists():
        _rmtree_force(before_dir)
    if work_dir.exists():
        _rmtree_force(work_dir)

    # 2. Clone into isolated working directory & checkout isolated branch (never main!)
    _git(["clone", "--no-hardlinks", str(source_repo), str(work_dir)], cwd=run_root)
    base_sha = _git(["rev-parse", "--short", "HEAD"], cwd=work_dir).stdout.strip()
    _git(["checkout", "-B", branch_name], cwd=work_dir)
    current_branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=work_dir).stdout.strip()
    if current_branch in _PROTECTED_BRANCHES or not current_branch.startswith("deep-dream/"):
        raise CleanRoomViolationError(f"Branch isolation check failed: active branch is '{current_branch}'")

    # Preserve pristine before-surgery snapshot for Gate 1 + Gate 2
    shutil.copytree(work_dir, before_dir, ignore=shutil.ignore_patterns(".git"))

    manifest_path = run_root / "gc-manifest.json"
    work_manifest_path = work_dir / "gc-manifest.json"

    # 3. Execute pluggable strong-agent driver
    driver_res = driver.execute(
        work_repo=work_dir,
        xray_report=report,
        skill_path=skill_path,
        output_manifest_path=work_manifest_path,
        dry_run=dry_run,
    )

    manifest_obj: Dict[str, Any] = {}
    if work_manifest_path.is_file():
        try:
            manifest_obj = json.loads(work_manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest_obj = {}
        shutil.copyfile(work_manifest_path, manifest_path)
        work_manifest_path.unlink(missing_ok=True)
    elif manifest_path.is_file():
        try:
            manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest_obj = {}

    manifest_obj.setdefault("schema_version", "dreamwiki.gc_manifest.v1")
    manifest_obj.setdefault("run_date", date_str)
    manifest_obj.setdefault("driver", driver.driver_name)
    manifest_obj.setdefault("base_commit", base_sha)
    manifest_obj.setdefault("branch", branch_name)
    manifest_path.write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. Run Gate 1 + Gate 2 before committing/pushing isolated branch
    gate_report = run_all_gates(
        before_dir,
        work_dir,
        manifest=manifest_obj,
        golden_queries=golden_queries or [],
        embed_provider=embed_provider,
        max_blast_ratio=max_blast_ratio,
        max_score_drop=max_score_drop,
    )
    gate_report_path = run_root / "gate_report.json"
    gate_report_path.write_text(json.dumps(gate_report, ensure_ascii=False, indent=2), encoding="utf-8")
    review_md_path = run_root / "review_report.md"
    review_md_path.write_text(gate_report["review_markdown"], encoding="utf-8")

    # 5. Commit on isolated branch ONLY (never main)
    _git(["config", "user.name", "DreamWiki Surgeon"], cwd=work_dir)
    _git(["config", "user.email", "surgeon@dreamwiki.local"], cwd=work_dir)
    _git(["add", "-A"], cwd=work_dir)
    st = _git(["status", "--porcelain"], cwd=work_dir).stdout.strip()
    committed = False
    commit_sha = base_sha
    pushed = False
    if st:
        summary = str(manifest_obj.get("summary") or f"Deep Dream metabolism {date_str}").strip()[:72]
        _git(["commit", "-m", f"deep-dream: {summary}"], cwd=work_dir)
        committed = True
        commit_sha = _git(["rev-parse", "--short", "HEAD"], cwd=work_dir).stdout.strip()

        if push_isolated_branch and not dry_run and gate_report["passed"]:
            # Strictly push ONLY the isolated branch, never main
            if current_branch in _PROTECTED_BRANCHES:
                raise CleanRoomViolationError("Blocked attempt to push protected branch")
            _git(["push", "-u", "origin", current_branch], cwd=work_dir)
            pushed = True

    diff_stat = _git(["diff", "--stat", f"{base_sha}..HEAD"], cwd=work_dir, check=False).stdout.strip()

    return {
        "status": "passed_ready_for_review" if gate_report["passed"] else "blocked_by_gates",
        "branch": current_branch,
        "base_commit": base_sha,
        "head_commit": commit_sha,
        "committed": committed,
        "pushed": pushed,
        "dry_run": dry_run,
        "driver": driver_res,
        "gates_passed": gate_report["passed"],
        "gate_report": gate_report,
        "manifest": manifest_obj,
        "diff_stat": diff_stat,
        "artifacts": {
            "run_root": str(run_root),
            "work_repo": str(work_dir),
            "manifest_path": str(manifest_path),
            "gate_report_path": str(gate_report_path),
            "review_report_path": str(review_md_path),
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DreamWiki Deep Dream Clean-Room Surgeon Runner")
    parser.add_argument("--hub-url", default=os.environ.get("DREAMWIKI_HUB_URL", "http://127.0.0.1:8788"))
    parser.add_argument("--api-token", default=os.environ.get("MEMORY_API_TOKEN", ""))
    parser.add_argument("--repo-url", default=os.environ.get("DREAMWIKI_REPO_URL", ""))
    parser.add_argument("--driver", choices=["agy-claude", "pi", "codex", "mock"], default="agy-claude")
    parser.add_argument("--model", default=os.environ.get("SURGEON_MODEL", "claude-opus-5-5-high"))
    parser.add_argument("--image", default=os.environ.get("SURGEON_IMAGE", "dreamwiki-surgeon:latest"))
    parser.add_argument("--docker-network", default=os.environ.get("SURGEON_DOCKER_NETWORK", ""), help="Optional Docker network mode (e.g. 'host' on NAS)")
    parser.add_argument("--host-clean-room", action="store_true", help="OD-01 Option B: isolated temp-HOME host execution")
    parser.add_argument("--golden-queries", default=None, help="Path to golden_queries.json for Gate 2")
    parser.add_argument("--output-dir", default=None, help="Directory to store isolated run artifacts")
    parser.add_argument("--force", action="store_true", help="Bypass triple-AND trigger gate")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Keep isolated branch local (no push)")
    parser.add_argument("--push", action="store_true", help="Push isolated deep-dream/YYYY-MM-DD branch if gates pass")
    args = parser.parse_args(argv)

    if not args.repo_url:
        print(json.dumps({"ok": False, "error": "--repo-url (or DREAMWIKI_REPO_URL) is required"}), file=sys.stderr)
        return 2

    golden_list: List[Dict[str, Any]] = []
    if args.golden_queries and Path(args.golden_queries).is_file():
        g_obj = json.loads(Path(args.golden_queries).read_text(encoding="utf-8"))
        golden_list = g_obj.get("queries") if isinstance(g_obj, dict) else []

    if args.driver == "agy-claude":
        drv: SurgeonDriver = AgyClaudeDriver(
            image=args.image,
            model=args.model,
            hub_url=args.hub_url,
            api_token=args.api_token,
            docker_network=args.docker_network,
            host_clean_room=args.host_clean_room,
        )
    elif args.driver in ("pi", "codex"):
        drv = PluggableCliDriver(
            args.driver,
            image=args.image,
            model=args.model,
            hub_url=args.hub_url,
            api_token=args.api_token,
        )
    else:
        drv = MockSurgeonDriver()

    res = run_deep_dream_cycle(
        source_repo=args.repo_url,
        driver=drv,
        hub_url=args.hub_url,
        api_token=args.api_token,
        golden_queries=golden_list,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        force=args.force,
        dry_run=not args.push,
        push_isolated_branch=bool(args.push),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["status"] in ("skipped_by_gate", "passed_ready_for_review") else 1


if __name__ == "__main__":
    raise SystemExit(main())
