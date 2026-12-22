"""Offline unit tests for client/setup.py (cross-OS zero-dependency TUI selective installer)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CLIENT_DIR = REPO_ROOT / "client"
SETUP_PATH = CLIENT_DIR / "setup.py"


def _load_setup_module():
    spec = importlib.util.spec_from_file_location("dreamwiki_setup_mod", SETUP_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("selected", ["claude", "codex", "pi", "agy"])
def test_selective_install_never_creates_unselected_dirs(tmp_path: Path, selected: str) -> None:
    """R10: Selecting any single harness strictly creates ONLY its own config dir (zero sibling dir pollution)."""
    setup = _load_setup_module()
    home = tmp_path / f"home_{selected}"
    home.mkdir()

    res = setup.install_selected_harnesses(
        hub_url="http://127.0.0.1:8788",
        harnesses=[selected],
        home=home,
        client_dir=CLIENT_DIR,
        platform_name="linux",
    )
    assert res.harnesses == [selected]
    assert (home / ".memory-hub.json").is_file()

    cfg = json.loads((home / ".memory-hub.json").read_text(encoding="utf-8"))
    assert cfg["urls"] == ["http://127.0.0.1:8788"]
    assert cfg["min_score"] == 0.62

    harness_dirs = {
        "claude": home / ".claude",
        "codex": home / ".codex",
        "pi": home / ".pi",
        "agy": home / ".gemini",
    }
    for name, d in harness_dirs.items():
        if name == selected:
            assert d.is_dir(), f"Expected selected directory {d} to be created"
        else:
            assert not d.exists(), f"Isolation violated: unselected directory {d} exists for {selected}"

    # Selecting pi or agy must not create ~/.dreamwiki; claude/codex must install ~/.dreamwiki/mem_hook.py
    if selected in ("claude", "codex"):
        assert (home / ".dreamwiki" / "mem_hook.py").is_file()
    else:
        assert not (home / ".dreamwiki").exists()

    if selected != "claude":
        assert not (home / ".claude.json").exists()


def test_idempotent_upgrade_preserves_custom_config(tmp_path: Path) -> None:
    """R9/R10: Re-running installer preserves user overrides and merges configs without duplicate entries."""
    setup = _load_setup_module()
    home = tmp_path / "home_upgrade"
    home.mkdir()

    # Pre-seed user overrides across shared config and harness files
    (home / ".memory-hub.json").write_text(
        json.dumps(
            {
                "urls": ["http://old-hub:8788"],
                "min_score": 0.7,
                "recall_format": "excerpt",
                "include_recent": False,
                "token": "existing-secret-token",
                "device": "custom-workstation",
            }
        ),
        encoding="utf-8",
    )
    (home / ".claude").mkdir()
    (home / ".claude" / "settings.json").write_text(
        json.dumps({"permissions": {"allow": ["Bash(git:*)"]}, "hooks": {"PreToolUse": [{"matcher": "Bash"}]}}),
        encoding="utf-8",
    )
    (home / ".claude.json").write_text(
        json.dumps({"hasCompletedOnboarding": True, "mcpServers": {"other-mcp": {"url": "http://localhost:9999"}}}),
        encoding="utf-8",
    )
    (home / ".codex").mkdir()
    (home / ".codex" / "config.toml").write_text(
        'model = "gpt-5"\n\n[features]\ncustom_flag = true\n\n[model_providers.custom]\nbase_url = "https://example.invalid/v1"\n',
        encoding="utf-8",
    )
    (home / ".gemini" / "config").mkdir(parents=True)
    (home / ".gemini" / "config" / "hooks.json").write_text(
        json.dumps({"other-plugin": {"enabled": True}}),
        encoding="utf-8",
    )

    for _ in range(2):
        setup.install_selected_harnesses(
            hub_url="https://memory.example.com",
            fallback_url="http://192.168.10.2:8788",
            harnesses=["claude", "codex", "pi", "agy"],
            home=home,
            client_dir=CLIENT_DIR,
            platform_name="linux",
        )

    # Shared ~/.memory-hub.json preserves recall_format, include_recent, min_score (when omitted), token, device
    cfg = json.loads((home / ".memory-hub.json").read_text(encoding="utf-8"))
    assert cfg["urls"] == ["https://memory.example.com", "http://192.168.10.2:8788"]
    assert cfg["min_score"] == 0.7
    assert cfg["recall_format"] == "excerpt"
    assert cfg["include_recent"] is False
    assert cfg["token"] == "existing-secret-token"
    assert cfg["device"] == "custom-workstation"

    # Claude settings.json & .claude.json preserve custom entries with zero duplicates
    c_settings = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert c_settings["permissions"] == {"allow": ["Bash(git:*)"]}
    assert "PreToolUse" in c_settings["hooks"]
    for ev in ("SessionStart", "UserPromptSubmit", "Stop"):
        assert len(c_settings["hooks"][ev]) == 1

    c_json = json.loads((home / ".claude.json").read_text(encoding="utf-8"))
    assert c_json["hasCompletedOnboarding"] is True
    assert "other-mcp" in c_json["mcpServers"]
    assert c_json["mcpServers"]["memory-hub"]["url"] == "https://memory.example.com/mcp"
    assert c_json["mcpServers"]["memory-hub"]["headers"]["Authorization"] == "Bearer existing-secret-token"

    # Codex hooks.json has 1 entry per event & config.toml preserves custom_flag + model_providers.custom
    codex_hooks = json.loads((home / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    for ev in ("SessionStart", "UserPromptSubmit", "Stop"):
        assert len(codex_hooks["hooks"][ev]) == 1
    toml_text = (home / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert "custom_flag = true" in toml_text
    assert "hooks = true" in toml_text
    assert "[model_providers.custom]" in toml_text
    assert toml_text.count("[mcp_servers.memory_hub]") == 1
    assert 'url = "https://memory.example.com/mcp"' in toml_text

    # AGY preserves other-plugin
    agy_hooks = json.loads((home / ".gemini" / "config" / "hooks.json").read_text(encoding="utf-8"))
    assert "other-plugin" in agy_hooks
    assert "personal-memory-hub" in agy_hooks


def test_windows_and_posix_command_generation(tmp_path: Path) -> None:
    """R9/R10: Generates correct Windows (`python` + `commandWindows`) and POSIX (`python3` + `$HOME`) hook commands."""
    setup = _load_setup_module()

    win_home = tmp_path / "win_home"
    win_home.mkdir()
    setup.install_selected_harnesses(
        hub_url="http://127.0.0.1:8788",
        harnesses=["claude", "codex", "agy"],
        home=win_home,
        client_dir=CLIENT_DIR,
        platform_name="windows",
    )

    win_claude = json.loads((win_home / ".claude" / "settings.json").read_text(encoding="utf-8"))
    win_claude_cmd = win_claude["hooks"]["SessionStart"][0]["hooks"][0]["command"]
    assert win_claude_cmd.startswith('python "')
    assert "/.dreamwiki/mem_hook.py" in win_claude_cmd
    assert "--harness claude --event SessionStart" in win_claude_cmd

    win_codex = json.loads((win_home / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    win_codex_item = win_codex["hooks"]["SessionStart"][0]["hooks"][0]
    assert "commandWindows" in win_codex_item
    assert win_codex_item["commandWindows"].startswith('python "')
    assert "/.dreamwiki/mem_hook.py" in win_codex_item["commandWindows"]

    win_agy = json.loads((win_home / ".gemini" / "config" / "hooks.json").read_text(encoding="utf-8"))
    assert win_agy["personal-memory-hub"]["PreInvocation"][0]["command"].startswith('python "./memory-hub/mem_hook.py"')

    mac_home = tmp_path / "mac_home"
    mac_home.mkdir()
    setup.install_selected_harnesses(
        hub_url="http://127.0.0.1:8788",
        harnesses=["claude", "codex", "agy"],
        home=mac_home,
        client_dir=CLIENT_DIR,
        platform_name="darwin",
    )

    mac_claude = json.loads((mac_home / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert mac_claude["hooks"]["Stop"][0]["hooks"][0]["command"] == (
        'python3 "$HOME/.dreamwiki/mem_hook.py" --harness claude --event Stop'
    )
    mac_codex = json.loads((mac_home / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    mac_codex_item = mac_codex["hooks"]["Stop"][0]["hooks"][0]
    assert "commandWindows" not in mac_codex_item
    assert mac_codex_item["command"].startswith('python3 "$HOME/.dreamwiki/mem_hook.py"')
    mac_agy = json.loads((mac_home / ".gemini" / "config" / "hooks.json").read_text(encoding="utf-8"))
    assert mac_agy["personal-memory-hub"]["PreInvocation"][0]["command"].startswith('python3 "./memory-hub/mem_hook.py"')


def test_claude_code_config_merge_and_generic_mcp_snippet(tmp_path: Path) -> None:
    """R10: Claude Code settings + MCP merge and generic MCP JSON snippet emit valid structures with optional Bearer token."""
    setup = _load_setup_module()
    home = tmp_path / "claude_only"
    home.mkdir()

    setup.install_selected_harnesses(
        hub_url="https://hub.example.org/",
        harnesses=["claude"],
        api_token="tok-abc-123",
        home=home,
        client_dir=CLIENT_DIR,
        platform_name="linux",
    )

    c_json = json.loads((home / ".claude.json").read_text(encoding="utf-8"))
    assert c_json["mcpServers"]["memory-hub"] == {
        "type": "http",
        "url": "https://hub.example.org/mcp",
        "headers": {"Authorization": "Bearer tok-abc-123"},
    }

    snippet = json.loads(setup.build_generic_mcp_snippet("https://hub.example.org/", "tok-abc-123"))
    assert snippet["mcpServers"]["memory-hub"]["type"] == "http"
    assert snippet["mcpServers"]["memory-hub"]["url"] == "https://hub.example.org/mcp"
    assert snippet["mcpServers"]["memory-hub"]["headers"]["Authorization"] == "Bearer tok-abc-123"


def test_detect_harnesses_readonly_and_dry_run_writes_zero_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9/R10: detect_harnesses never creates directories and --dry-run writes zero files."""
    setup = _load_setup_module()
    home = tmp_path / "clean_home"
    home.mkdir()
    (home / ".pi").mkdir()

    probes = setup.detect_harnesses(
        home=home,
        which_fn=lambda name: "/usr/local/bin/claude" if name == "claude" else None,
    )
    assert probes["claude"].detected is True and probes["claude"].binary_found is True
    assert probes["pi"].detected is True and probes["pi"].config_dir_exists is True
    assert probes["codex"].detected is False
    assert probes["agy"].detected is False
    assert sorted(p.name for p in home.iterdir()) == [".pi"]

    monkeypatch.setattr(
        setup,
        "probe_hub_health",
        lambda urls, token="", timeout=3.5: {
            "ok": True,
            "url": urls[0],
            "health": {"version": "4.3.0", "doc_count": 3, "embed_status": "ready"},
        },
    )
    rc = setup.main(
        [
            "--hub-url",
            "http://127.0.0.1:8788",
            "--harnesses",
            "claude,codex",
            "--non-interactive",
            "--dry-run",
            "--print-mcp",
            "--home",
            str(home),
            "--client-dir",
            str(CLIENT_DIR),
        ]
    )
    assert rc == 0
    assert sorted(p.name for p in home.iterdir()) == [".pi"]
