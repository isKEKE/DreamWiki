"""CI, Docker packaging, Clean-Room E2E isolation, and NAS deployment contract tests (Iteration 008)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

YAML_FILES = [
    REPO_ROOT / "docker-compose.yml",
    REPO_ROOT / "server" / "docker-compose.example.yaml",
    REPO_ROOT / "tests" / "e2e" / "docker-compose.e2e.yml",
    REPO_ROOT / ".github" / "workflows" / "ci-release.yml",
]

SHELL_SCRIPTS = [
    REPO_ROOT / "client" / "install.sh",
    REPO_ROOT / "deploy" / "nas" / "deploy-nas.sh",
    REPO_ROOT / "tests" / "e2e" / "run_cleanroom_e2e.sh",
    REPO_ROOT / "tests" / "e2e" / "run_e2e_l2a.sh",
    REPO_ROOT / "tests" / "e2e" / "run_e2e_l2b_pi.sh",
]


def test_workflows_and_compose_yaml_valid() -> None:
    """All Compose manifests and CI workflows parse cleanly as valid YAML mappings."""
    for path in YAML_FILES:
        assert path.is_file(), f"Missing expected YAML file: {path}"
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"YAML root must be mapping: {path}"

    root_compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = root_compose.get("services") or {}
    assert "memory-hub" in services
    assert "qwen3-embed-nas" in services
    assert "qwen3-cpu" in (services["qwen3-embed-nas"].get("profiles") or [])
    assert services["memory-hub"].get("build", {}).get("context") == "."
    assert services["memory-hub"].get("build", {}).get("dockerfile") == "server/Dockerfile"

    dockerfile = (REPO_ROOT / "server" / "Dockerfile").read_text(encoding="utf-8")
    for required_snippet in (
        "COPY server/requirements.txt",
        "client/mem_hook.py",
        "client/install.sh",
        "client/install.ps1",
        "client/pi/memory-hub.ts",
        "COPY wiki-template ./wiki-template",
    ):
        assert required_snippet in dockerfile, f"server/Dockerfile missing: {required_snippet}"


def test_e2e_isolation_invariants() -> None:
    """Clean-Room E2E topology must never touch personal host paths or production networks and always cleans up."""
    e2e_compose_raw = (REPO_ROOT / "tests" / "e2e" / "docker-compose.e2e.yml").read_text(encoding="utf-8")
    e2e_compose = yaml.safe_load(e2e_compose_raw)

    # Strictly forbid production network and host personal data mounts
    for forbidden in ("public-network", "/nas/", "personal-memory", ":/data/repo", ":/data/index", ":/data/inbox"):
        assert forbidden not in e2e_compose_raw, f"Forbidden production reference in e2e compose: {forbidden}"

    hub_svc = e2e_compose["services"]["e2e-memory-hub"]
    tmpfs_list = hub_svc.get("tmpfs") or []
    for req_tmpfs in ("/data/repo", "/data/index", "/data/inbox"):
        assert req_tmpfs in tmpfs_list, f"e2e-memory-hub must mount {req_tmpfs} as tmpfs"

    nets = e2e_compose.get("networks") or {}
    assert "e2e-net" in nets and not nets["e2e-net"].get("external"), "e2e-net must be a local isolated bridge network"

    driver_raw = (REPO_ROOT / "tests" / "e2e" / "run_cleanroom_e2e.sh").read_text(encoding="utf-8")
    assert "trap cleanup EXIT" in driver_raw
    assert "down -v --remove-orphans" in driver_raw

    l2b_raw = (REPO_ROOT / "tests" / "e2e" / "run_e2e_l2b_pi.sh").read_text(encoding="utf-8")
    assert "E2E_LLM_API_KEY" in l2b_raw
    assert "E2E_LLM_MODEL" in l2b_raw


def test_nas_deploy_safety_invariants() -> None:
    """NAS deploy script & workflows must enforce --no-deps, :rollback recovery, LF endings, and zero secret/IP leaks."""
    deploy_sh = (REPO_ROOT / "deploy" / "nas" / "deploy-nas.sh").read_text(encoding="utf-8")
    assert "--no-deps" in deploy_sh
    assert ":rollback" in deploy_sh
    assert "/health" in deploy_sh
    assert "verify_or_rollback" in deploy_sh

    # Ensure zero hardcoded private IPs or tokens in public/CI scripts
    private_ip_re = re.compile(r"\b(?:192\.168\.\d+\.\d+|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+)\b")
    for check_path in (
        REPO_ROOT / "deploy" / "nas" / "deploy-nas.sh",
            REPO_ROOT / ".github" / "workflows" / "ci-release.yml",
        REPO_ROOT / "tests" / "e2e" / "run_cleanroom_e2e.sh",
        REPO_ROOT / "tests" / "e2e" / "run_e2e_l2a.sh",
        REPO_ROOT / "tests" / "e2e" / "run_e2e_l2b_pi.sh",
    ):
        text = check_path.read_text(encoding="utf-8")
        assert not private_ip_re.search(text), f"Hardcoded private host IP leaked in {check_path}"
        assert "sk-" not in text or "Example: E2E_LLM_API_KEY=sk-..." in text, f"Possible secret leaked in {check_path}"

    # Ensure HF_ENDPOINT never defaults to an empty string (breaks huggingface_hub constants.ENDPOINT)
    for compose_p in (REPO_ROOT / "docker-compose.yml", REPO_ROOT / "tests" / "e2e" / "docker-compose.e2e.yml"):
        raw = compose_p.read_text(encoding="utf-8")
        assert "HF_ENDPOINT=${HF_ENDPOINT:-}" not in raw, f"Empty HF_ENDPOINT default in {compose_p}"

    # All Linux shell scripts must use pure LF endings so containers never fail with $'\r'
    for sh in SHELL_SCRIPTS:
        assert sh.is_file(), f"Missing shell script: {sh}"
        raw_bytes = sh.read_bytes()
        assert b"\r" not in raw_bytes, f"CRLF line ending detected in {sh}"
