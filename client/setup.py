#!/usr/bin/env python3
"""Cross-OS zero-dependency interactive TUI installer and upgrader for DreamWiki.

Supports macOS, Windows (PowerShell 5.1/7, cmd, Windows Terminal), and Linux/WSL
using only the Python 3 standard library.

Key guarantees:
- Zero third-party dependencies (POSIX termios + Windows msvcrt / VT100).
- Strictly selective installation: NEVER creates config directories for unselected harnesses.
- Idempotent upgrades: preserves existing user overrides in ~/.memory-hub.json and
  merges cleanly into harness config files without overwriting unrelated entries.
- Works both interactively (Clack-style vertical flow) and non-interactively
  (--non-interactive / CI / scripted invocations).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

SETUP_VERSION = "4.3.0"
DEFAULT_HUB_URL = "http://127.0.0.1:8788"
DEFAULT_MIN_SCORE = 0.62
ALL_HARNESSES = ("claude", "codex", "pi", "agy")

HARNESS_META: Dict[str, Dict[str, str]] = {
    "claude": {
        "label": "Claude Code",
        "desc": "Hooks (~/.claude/settings.json) + HTTP MCP (~/.claude.json)",
    },
    "codex": {
        "label": "Codex CLI",
        "desc": "Hooks (~/.codex/hooks.json) + MCP (~/.codex/config.toml)",
    },
    "pi": {
        "label": "Pi Agents",
        "desc": "Extension (~/.pi/agent/extensions/memory-hub.ts) + MCP",
    },
    "agy": {
        "label": "Antigravity (AGY)",
        "desc": "Hooks (~/.gemini/config/hooks.json) + MCP (~/.gemini/config/mcp_config.json)",
    },
}


def _enable_windows_vt100() -> bool:
    """Enable ANSI VT100 processing on Windows 10+ consoles when available."""
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            if kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING):
                return True
    except Exception:
        pass
    return bool(os.environ.get("WT_SESSION") or os.environ.get("ANSICON") or os.environ.get("TERM_PROGRAM"))


def _supports_unicode(stream: Any = None) -> bool:
    target = stream or sys.stdout
    enc = (getattr(target, "encoding", None) or "").lower()
    if "utf" in enc:
        return True
    try:
        "◆│●○✓".encode(enc or "ascii")
        return True
    except Exception:
        return False


class AnsiTheme:
    """Restrained Clack-style ANSI theme with automatic NO_COLOR and ASCII degradation."""

    def __init__(self, stream: Any = None) -> None:
        self.stream = stream or sys.stdout
        is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        no_color = bool(os.environ.get("NO_COLOR")) or os.environ.get("TERM", "").lower() == "dumb"
        vt_ok = _enable_windows_vt100() if is_tty else False
        self.color = is_tty and not no_color and vt_ok
        self.unicode = _supports_unicode(self.stream)

        if self.unicode:
            self.bar = "│"
            self.top = "┌"
            self.end = "└"
            self.step = "◆"
            self.step_done = "◇"
            self.checked = "●"
            self.unchecked = "○"
            self.pointer = "▸"
            self.ok = "✓"
            self.warn = "▲"
            self.err = "✕"
        else:
            self.bar = "|"
            self.top = "+"
            self.end = "+"
            self.step = "*"
            self.step_done = "o"
            self.checked = "[x]"
            self.unchecked = "[ ]"
            self.pointer = ">"
            self.ok = "[OK]"
            self.warn = "[!]"
            self.err = "[X]"

    def _wrap(self, code: str, text: str) -> str:
        if not self.color:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def badge(self, text: str) -> str:
        if not self.color:
            return f"[ {text} ]"
        return f"\033[46;30;1m {text} \033[0m"

    def header(self, title: str, subtitle: str = "") -> None:
        print(f"{self.dim(self.top)}  {self.badge(title)} {self.dim(subtitle)}")
        print(self.dim(self.bar))

    def step_title(self, text: str) -> None:
        print(f"{self.cyan(self.step)}  {self.bold(text)}")

    def info(self, text: str) -> None:
        print(f"{self.dim(self.bar)}  {text}")

    def success(self, text: str) -> None:
        print(f"{self.green(self.step_done)}  {self.green(self.ok)} {text}")

    def warning(self, text: str) -> None:
        print(f"{self.yellow(self.step_done)}  {self.yellow(self.warn)} {text}")

    def error(self, text: str) -> None:
        print(f"{self.red(self.step_done)}  {self.red(self.err)} {text}")

    def outro(self, text: str) -> None:
        print(self.dim(self.bar))
        print(f"{self.cyan(self.end)}  {self.bold(text)}")


def read_key(tty_file: Any = None) -> str:
    """Read a single logical key across Windows (msvcrt) and POSIX (termios)."""
    if os.name == "nt":
        import msvcrt  # type: ignore[import-not-found]

        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            ext = msvcrt.getwch()
            if ext == "H":
                return "UP"
            if ext == "P":
                return "DOWN"
            if ext == "K":
                return "LEFT"
            if ext == "M":
                return "RIGHT"
            return ""
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == " ":
            return "SPACE"
        if ch == "\x1b":
            return "ESC"
        return ch

    import select
    import termios
    import tty

    src = tty_file or sys.stdin
    fd = src.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = os.read(fd, 1).decode("utf-8", errors="ignore")
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == " ":
            return "SPACE"
        if ch == "\x1b":
            rlist, _, _ = select.select([fd], [], [], 0.05)
            if not rlist:
                return "ESC"
            seq = os.read(fd, 2).decode("utf-8", errors="ignore")
            if seq == "[A":
                return "UP"
            if seq == "[B":
                return "DOWN"
            if seq == "[C":
                return "RIGHT"
            if seq == "[D":
                return "LEFT"
            return "ESC"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


@dataclass
class HarnessProbe:
    key: str
    label: str
    desc: str
    detected: bool
    configured: bool
    binary_found: bool
    config_dir_exists: bool


def _safe_read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8") if path.is_file() else ""
    except Exception:
        return ""


def detect_harnesses(
    home: Optional[Path] = None,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
) -> Dict[str, HarnessProbe]:
    """Detect installed and configured harnesses strictly read-only (zero directory creation)."""
    h = home or Path.home()

    # Claude Code
    claude_bin = bool(which_fn("claude"))
    claude_dir = (h / ".claude").is_dir() or (h / ".claude.json").is_file()
    claude_cfg = (
        "--harness claude" in _safe_read_text(h / ".claude" / "settings.json")
        or '"memory-hub"' in _safe_read_text(h / ".claude.json")
    )

    # Codex CLI
    codex_bin = bool(which_fn("codex"))
    codex_dir = (h / ".codex").is_dir()
    codex_cfg = (
        "--harness codex" in _safe_read_text(h / ".codex" / "hooks.json")
        or "[mcp_servers.memory_hub]" in _safe_read_text(h / ".codex" / "config.toml")
    )

    # Pi Agents
    pi_bin = bool(which_fn("pi"))
    pi_dir = (h / ".pi").is_dir()
    pi_cfg = (h / ".pi" / "agent" / "extensions" / "memory-hub.ts").is_file()

    # Antigravity (AGY)
    agy_bin = bool(which_fn("agy"))
    agy_dir = (h / ".gemini" / "antigravity").is_dir() or (h / ".gemini" / "config").is_dir()
    agy_cfg = '"personal-memory-hub"' in _safe_read_text(h / ".gemini" / "config" / "hooks.json")

    raw_map = {
        "claude": (claude_bin, claude_dir, claude_cfg),
        "codex": (codex_bin, codex_dir, codex_cfg),
        "pi": (pi_bin, pi_dir, pi_cfg),
        "agy": (agy_bin, agy_dir, agy_cfg),
    }

    result: Dict[str, HarnessProbe] = {}
    for key in ALL_HARNESSES:
        b_found, d_found, c_found = raw_map[key]
        meta = HARNESS_META[key]
        result[key] = HarnessProbe(
            key=key,
            label=meta["label"],
            desc=meta["desc"],
            detected=b_found or d_found,
            configured=c_found,
            binary_found=b_found,
            config_dir_exists=d_found,
        )
    return result


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def probe_hub_health(urls: Sequence[str], token: str = "", timeout: float = 3.5) -> Dict[str, Any]:
    """Probe /health across candidate URLs bypassing OS HTTP proxies."""
    opener = _no_proxy_opener()
    last_err = ""
    for base in urls:
        clean = base.strip().rstrip("/")
        if not clean:
            continue
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(f"{clean}/health", headers=headers, method="GET")
        try:
            with opener.open(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict):
                    return {"ok": True, "url": clean, "health": data}
        except Exception as exc:
            last_err = f"{clean}: {exc}"
    return {"ok": False, "url": urls[0] if urls else "", "error": last_err or "unreachable"}


def normalize_platform(platform_override: str = "auto") -> str:
    val = (platform_override or "auto").strip().lower()
    if val in ("windows", "win", "win32", "nt"):
        return "windows"
    if val in ("darwin", "macos", "mac"):
        return "darwin"
    if val in ("linux", "posix", "wsl"):
        return "linux"
    sys_name = platform.system().lower()
    if sys_name.startswith("win") or os.name == "nt":
        return "windows"
    if sys_name == "darwin":
        return "darwin"
    return "linux"


def _detect_default_device() -> str:
    env_dev = os.environ.get("MEMORY_HUB_DEVICE", "").strip()
    if env_dev:
        return env_dev[:48]
    try:
        host = socket.gethostname().strip()
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", host).strip("-").lower()
        if cleaned:
            return cleaned[:48]
    except Exception:
        pass
    return "workstation"


def load_existing_hub_config(home: Path) -> Dict[str, Any]:
    cfg_path = home / ".memory-hub.json"
    if not cfg_path.is_file():
        return {}
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def build_generic_mcp_snippet(hub_url: str, token: str = "") -> str:
    mcp_url = f"{hub_url.rstrip('/')}/mcp"
    entry: Dict[str, Any] = {"type": "http", "url": mcp_url}
    if token:
        entry["headers"] = {"Authorization": f"Bearer {token}"}
    return json.dumps({"mcpServers": {"memory-hub": entry}}, indent=2, ensure_ascii=False)


def _merge_json_file(path: Path, updater: Callable[[Dict[str, Any]], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data: Dict[str, Any] = {}
    if path.is_file():
        raw = path.read_text(encoding="utf-8").strip()
        if raw:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
    updater(data)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _install_asset(
    local_rel: str,
    remote_asset: str,
    dst: Path,
    urls: Sequence[str],
    client_dir: Optional[Path],
    executable: bool = False,
) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    local_src = (client_dir / local_rel) if client_dir is not None else None
    if local_src is not None and local_src.is_file():
        shutil.copyfile(local_src, dst)
        source = f"local:{local_src}"
    else:
        opener = _no_proxy_opener()
        last_err: Optional[Exception] = None
        source = ""
        for base in urls:
            asset_url = f"{base.rstrip('/')}/client/{remote_asset}"
            try:
                with opener.open(asset_url, timeout=8) as resp:
                    dst.write_bytes(resp.read())
                last_err = None
                source = asset_url
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"Could not download /client/{remote_asset} from {list(urls)}: {last_err}")
    if executable and os.name != "nt":
        try:
            dst.chmod(0o755)
        except OSError:
            pass
    return source


def _update_codex_toml(toml_path: Path, mcp_url: str, api_token: str = "") -> bool:
    """Idempotently merge [features] hooks = true and [mcp_servers.memory_hub] into Codex config.toml."""
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    existing = toml_path.read_text(encoding="utf-8") if toml_path.is_file() else ""
    lines = existing.splitlines()
    changed = False

    # 1. Ensure [features] with hooks = true
    feat_idx = None
    for i, ln in enumerate(lines):
        if ln.strip() == "[features]":
            feat_idx = i
            break
    if feat_idx is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend(["[features]", "hooks = true"])
        changed = True
    else:
        end_idx = len(lines)
        for j in range(feat_idx + 1, len(lines)):
            if lines[j].strip().startswith("["):
                end_idx = j
                break
        section_text = "\n".join(lines[feat_idx + 1 : end_idx])
        if not re.search(r"^\s*hooks\s*=\s*true\b", section_text, re.MULTILINE):
            # Replace hooks = false if present, else insert hooks = true under [features]
            replaced = False
            for j in range(feat_idx + 1, end_idx):
                if re.match(r"^\s*hooks\s*=", lines[j]):
                    lines[j] = "hooks = true"
                    replaced = True
                    changed = True
                    break
            if not replaced:
                lines.insert(feat_idx + 1, "hooks = true")
                changed = True

    # 2. Ensure [mcp_servers.memory_hub]
    mcp_idx = None
    for i, ln in enumerate(lines):
        if ln.strip() == "[mcp_servers.memory_hub]":
            mcp_idx = i
            break

    desired_block = [f'url = "{mcp_url}"']
    if api_token:
        escaped_tok = api_token.replace("\\", "\\\\").replace('"', '\\"')
        desired_block.append(f'http_headers = {{ Authorization = "Bearer {escaped_tok}" }}')

    if mcp_idx is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append("[mcp_servers.memory_hub]")
        lines.extend(desired_block)
        changed = True
    else:
        end_idx = len(lines)
        for j in range(mcp_idx + 1, len(lines)):
            if lines[j].strip().startswith("["):
                end_idx = j
                break
        # Update url line in-place (preserving any other custom keys in this section)
        url_updated = False
        for j in range(mcp_idx + 1, end_idx):
            if re.match(r"^\s*url\s*=", lines[j]):
                new_ln = f'url = "{mcp_url}"'
                if lines[j] != new_ln:
                    lines[j] = new_ln
                    changed = True
                url_updated = True
                break
        if not url_updated:
            lines.insert(mcp_idx + 1, f'url = "{mcp_url}"')
            end_idx += 1
            changed = True
        if api_token:
            escaped_tok = api_token.replace("\\", "\\\\").replace('"', '\\"')
            hdr_ln = f'http_headers = {{ Authorization = "Bearer {escaped_tok}" }}'
            hdr_updated = False
            for j in range(mcp_idx + 1, end_idx):
                if re.match(r"^\s*http_headers\s*=", lines[j]):
                    if lines[j] != hdr_ln:
                        lines[j] = hdr_ln
                        changed = True
                    hdr_updated = True
                    break
            if not hdr_updated:
                lines.insert(end_idx, hdr_ln)
                changed = True

    new_content = "\n".join(lines).rstrip("\n") + "\n"
    if new_content != existing:
        toml_path.write_text(new_content, encoding="utf-8")
        return True
    return changed


def _upsert_hook_entry(
    entries: List[Any],
    marker: str,
    new_entry: Dict[str, Any],
) -> None:
    """Replace an existing DreamWiki hook entry containing `marker` in-place, or append."""
    for i, item in enumerate(entries):
        if marker in json.dumps(item, ensure_ascii=False):
            entries[i] = new_entry
            return
    entries.append(new_entry)


@dataclass
class InstallResult:
    harnesses: List[str] = field(default_factory=list)
    written_files: List[Path] = field(default_factory=list)
    hook_paths: Dict[str, Path] = field(default_factory=dict)
    dry_run: bool = False


def install_selected_harnesses(
    *,
    hub_url: str,
    harnesses: Sequence[str],
    fallback_url: str = "",
    min_score: Optional[float] = None,
    api_token: str = "",
    device_name: str = "",
    home: Optional[Path] = None,
    client_dir: Optional[Path] = None,
    platform_name: str = "auto",
    dry_run: bool = False,
) -> InstallResult:
    """Install and merge configs ONLY for the selected harnesses; never create unselected dirs."""
    h = (home or Path.home()).resolve()
    plat = normalize_platform(platform_name)
    is_win = plat == "windows"
    py_cmd = "python" if is_win else "python3"

    clean_hub = hub_url.strip().rstrip("/")
    clean_fallback = fallback_url.strip().rstrip("/")
    urls = [clean_hub] + ([clean_fallback] if clean_fallback and clean_fallback != clean_hub else [])
    mcp_url = f"{clean_hub}/mcp"

    selected: List[str] = []
    for item in harnesses:
        k = item.strip().lower()
        if k in ALL_HARNESSES and k not in selected:
            selected.append(k)

    res = InstallResult(harnesses=selected, dry_run=dry_run)
    if dry_run:
        return res

    # 1. Shared ~/.memory-hub.json (idempotent merge preserving user overrides)
    cfg_path = h / ".memory-hub.json"
    cfg_data = load_existing_hub_config(h)
    cfg_data["urls"] = urls
    if min_score is not None:
        cfg_data["min_score"] = float(min_score)
    elif "min_score" not in cfg_data:
        cfg_data["min_score"] = DEFAULT_MIN_SCORE
    if api_token:
        cfg_data["token"] = api_token
    if device_name:
        cfg_data["device"] = device_name[:48]
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    res.written_files.append(cfg_path)

    effective_token = api_token or str(cfg_data.get("token") or "").strip()

    # 2. Shared non-AGY hook script (~/.dreamwiki/mem_hook.py) ONLY when claude or codex is selected.
    #    This strictly preserves the invariant: selecting claude/codex NEVER creates ~/.gemini.
    shared_hook_dst: Optional[Path] = None
    if "claude" in selected or "codex" in selected:
        shared_hook_dst = h / ".dreamwiki" / "mem_hook.py"
        _install_asset("mem_hook.py", "mem_hook.py", shared_hook_dst, urls, client_dir, executable=True)
        res.written_files.append(shared_hook_dst)

    # 3. Claude Code
    if "claude" in selected:
        assert shared_hook_dst is not None
        res.hook_paths["claude"] = shared_hook_dst
        hook_posix = shared_hook_dst.as_posix()
        claude_cmd_prefix = (
            f'python "{hook_posix}"'
            if is_win
            else 'python3 "$HOME/.dreamwiki/mem_hook.py"'
        )

        def _claude_settings(d: Dict[str, Any]) -> None:
            hooks = d.setdefault("hooks", {})
            for ev in ("SessionStart", "UserPromptSubmit", "Stop"):
                entries = hooks.setdefault(ev, [])
                if not isinstance(entries, list):
                    entries = []
                    hooks[ev] = entries
                marker = f"--harness claude --event {ev}"
                _upsert_hook_entry(
                    entries,
                    marker,
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"{claude_cmd_prefix} {marker}",
                                "timeout": 5,
                            }
                        ]
                    },
                )

        claude_settings_path = h / ".claude" / "settings.json"
        _merge_json_file(claude_settings_path, _claude_settings)
        res.written_files.append(claude_settings_path)

        def _claude_mcp(d: Dict[str, Any]) -> None:
            entry: Dict[str, Any] = {"type": "http", "url": mcp_url}
            if effective_token:
                entry["headers"] = {"Authorization": f"Bearer {effective_token}"}
            d.setdefault("mcpServers", {})["memory-hub"] = entry

        claude_json_path = h / ".claude.json"
        _merge_json_file(claude_json_path, _claude_mcp)
        res.written_files.append(claude_json_path)

    # 4. Codex CLI
    if "codex" in selected:
        assert shared_hook_dst is not None
        res.hook_paths["codex"] = shared_hook_dst
        hook_posix = shared_hook_dst.as_posix()

        def _codex_hooks(d: Dict[str, Any]) -> None:
            hooks = d.setdefault("hooks", {})
            for ev, msg in (
                ("SessionStart", "Loading personal memory L0 index"),
                ("UserPromptSubmit", "Recalling personal memory hints"),
                ("Stop", "Capturing turn to personal memory inbox"),
            ):
                entries = hooks.setdefault(ev, [])
                if not isinstance(entries, list):
                    entries = []
                    hooks[ev] = entries
                marker = f"--harness codex --event {ev}"
                hook_item: Dict[str, Any] = {
                    "type": "command",
                    "command": f'python3 "$HOME/.dreamwiki/mem_hook.py" {marker}',
                    "timeout": 5,
                    "statusMessage": msg,
                }
                if is_win:
                    hook_item["commandWindows"] = f'python "{hook_posix}" {marker}'
                _upsert_hook_entry(entries, marker, {"hooks": [hook_item]})

        codex_hooks_path = h / ".codex" / "hooks.json"
        _merge_json_file(codex_hooks_path, _codex_hooks)
        res.written_files.append(codex_hooks_path)

        codex_toml_path = h / ".codex" / "config.toml"
        _update_codex_toml(codex_toml_path, mcp_url, effective_token)
        res.written_files.append(codex_toml_path)

    # 5. Pi Agents
    if "pi" in selected:
        pi_ext_dst = h / ".pi" / "agent" / "extensions" / "memory-hub.ts"
        _install_asset("pi/memory-hub.ts", "pi/memory-hub.ts", pi_ext_dst, urls, client_dir)
        res.written_files.append(pi_ext_dst)
        res.hook_paths["pi"] = pi_ext_dst

        def _pi_mcp(d: Dict[str, Any]) -> None:
            entry: Dict[str, Any] = {"url": mcp_url, "exposure": "direct"}
            if effective_token:
                entry["headers"] = {"Authorization": f"Bearer {effective_token}"}
            d.setdefault("mcpServers", {})["memory_hub"] = entry

        pi_mcp_path = h / ".pi" / "agent" / "mcp.json"
        _merge_json_file(pi_mcp_path, _pi_mcp)
        res.written_files.append(pi_mcp_path)

    # 6. Antigravity (AGY)
    if "agy" in selected:
        agy_hook_dst = h / ".gemini" / "config" / "memory-hub" / "mem_hook.py"
        _install_asset("mem_hook.py", "mem_hook.py", agy_hook_dst, urls, client_dir, executable=True)
        res.written_files.append(agy_hook_dst)
        res.hook_paths["agy"] = agy_hook_dst

        def _agy_hooks(d: Dict[str, Any]) -> None:
            d["personal-memory-hub"] = {
                "enabled": True,
                "SessionStart": [
                    {"type": "command", "command": f'{py_cmd} "./memory-hub/mem_hook.py" --harness agy --event SessionStart', "timeout": 5}
                ],
                "PreInvocation": [
                    {"type": "command", "command": f'{py_cmd} "./memory-hub/mem_hook.py" --harness agy --event PreInvocation', "timeout": 5}
                ],
                "Stop": [
                    {"type": "command", "command": f'{py_cmd} "./memory-hub/mem_hook.py" --harness agy --event Stop', "timeout": 5}
                ],
            }

        agy_hooks_path = h / ".gemini" / "config" / "hooks.json"
        _merge_json_file(agy_hooks_path, _agy_hooks)
        res.written_files.append(agy_hooks_path)

        def _agy_mcp(d: Dict[str, Any]) -> None:
            entry: Dict[str, Any] = {"url": mcp_url}
            if effective_token:
                entry["headers"] = {"Authorization": f"Bearer {effective_token}"}
            d.setdefault("mcpServers", {})["memory-hub"] = entry

        agy_mcp_path = h / ".gemini" / "config" / "mcp_config.json"
        _merge_json_file(agy_mcp_path, _agy_mcp)
        res.written_files.append(agy_mcp_path)

    return res


def run_hook_smoke(
    install_res: InstallResult,
    urls: Sequence[str],
    home: Path,
    token: str = "",
) -> Tuple[bool, str]:
    """Run a fast post-install smoke check verifying real L0 injection or endpoint reachability."""
    env = os.environ.copy()
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)

    for harness in ("claude", "codex", "agy"):
        hook_path = install_res.hook_paths.get(harness)
        if not hook_path or not hook_path.is_file():
            continue
        if harness == "agy":
            event = "PreInvocation"
            payload = json.dumps({"conversationId": "dreamwiki-setup-smoke", "lastUserInput": "smoke check"})
        else:
            event = "SessionStart"
            payload = json.dumps({"session_id": "dreamwiki-setup-smoke"})
        try:
            proc = subprocess.run(
                [sys.executable, str(hook_path), "--harness", harness, "--event", event],
                input=payload,
                text=True,
                capture_output=True,
                timeout=8,
                env=env,
            )
            if proc.returncode == 0 and "<personal_memory_l0_index>" in (proc.stdout or ""):
                return True, f"{HARNESS_META[harness]['label']} hook verified live L0 injection"
            return False, f"{HARNESS_META[harness]['label']} hook returned empty L0 (hub offline or empty index)"
        except Exception as exc:
            return False, f"Hook smoke error: {exc}"

    if "pi" in install_res.harnesses:
        opener = _no_proxy_opener()
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        for base in urls:
            req = urllib.request.Request(f"{base.rstrip('/')}/l0-index", headers=headers)
            try:
                with opener.open(req, timeout=4) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data.get("content"):
                        return True, "Pi Agents extension installed and /l0-index verified live"
            except Exception:
                continue
        return False, "Pi Agents extension installed (hub /l0-index currently unreachable)"

    return True, "Configuration written (no harness hook selected for smoke test)"


def _open_interactive_tty() -> Tuple[Optional[Any], bool]:
    """Return an interactive TTY stream for keyboard input (handles curl | bash via /dev/tty)."""
    if sys.stdin.isatty():
        return sys.stdin, False
    if os.name != "nt":
        try:
            f = open("/dev/tty", "rb+", buffering=0)
            return f, True
        except OSError:
            return None, False
    return None, False


def prompt_text(theme: AnsiTheme, label: str, default: str = "", secret: bool = False) -> str:
    theme.step_title(label)
    hint = f" [{default}]" if default and not secret else (" [configured]" if default and secret else "")
    prompt_str = f"{theme.dim(theme.bar)}  {theme.cyan(theme.pointer)} {hint.strip() + ' ' if hint else ''}"
    try:
        raw = input(prompt_str).strip()
    except EOFError:
        raw = ""
    return raw if raw else default


def prompt_multiselect(
    theme: AnsiTheme,
    title: str,
    options: List[Tuple[str, str, str, bool]],
    tty_file: Any = None,
) -> List[str]:
    """Interactive arrow-key/spacebar multiselect with automatic numbered fallback when non-TTY.

    `options`: list of (key, label, hint, initially_selected).
    """
    selected: Set[int] = {i for i, opt in enumerate(options) if opt[3]}
    cursor = 0

    can_raw = bool(sys.stdout.isatty()) and (
        os.name == "nt" or (tty_file is not None and tty_file.isatty())
    )
    if not can_raw:
        # Clean numbered-input fallback for dumb terminals / piped stdin
        theme.step_title(title)
        for i, (_, label, hint, init_sel) in enumerate(options, start=1):
            mark = theme.checked if init_sel else theme.unchecked
            print(f"{theme.dim(theme.bar)}  {i}. {mark} {label}  {theme.dim(hint)}")
        default_nums = ",".join(str(i + 1) for i in sorted(selected)) or "none"
        raw = input(
            f"{theme.dim(theme.bar)}  Enter numbers comma-separated (Enter = {default_nums}, 'all', 'none'): "
        ).strip().lower()
        if not raw:
            return [options[i][0] for i in sorted(selected)]
        if raw == "none":
            return []
        if raw == "all":
            return [opt[0] for opt in options]
        chosen: List[str] = []
        for part in re.split(r"[,\s]+", raw):
            if part.isdigit():
                idx = int(part) - 1
                if 0 <= idx < len(options) and options[idx][0] not in chosen:
                    chosen.append(options[idx][0])
        return chosen

    def render(first: bool) -> None:
        total_lines = len(options) + 2
        if not first:
            sys.stdout.write(f"\033[{total_lines}A")
        sys.stdout.write("\r\033[J")
        print(f"{theme.cyan(theme.step)}  {theme.bold(title)}")
        for i, (_, label, hint, _) in enumerate(options):
            is_cur = i == cursor
            is_sel = i in selected
            ptr = theme.cyan(theme.pointer) if is_cur else " "
            box = theme.green(theme.checked) if is_sel else theme.dim(theme.unchecked)
            lbl = theme.bold(label) if is_cur else label
            print(f"{theme.dim(theme.bar)}  {ptr} {box} {lbl}  {theme.dim(hint)}")
        print(f"{theme.dim(theme.bar)}  {theme.dim('↑/↓ move · Space toggle · a all · Enter confirm')}")
        sys.stdout.flush()

    render(first=True)
    while True:
        key = read_key(tty_file)
        if key in ("UP", "k", "K"):
            cursor = (cursor - 1) % len(options)
        elif key in ("DOWN", "j", "J"):
            cursor = (cursor + 1) % len(options)
        elif key == "SPACE":
            if cursor in selected:
                selected.remove(cursor)
            else:
                selected.add(cursor)
        elif key in ("a", "A"):
            if len(selected) == len(options):
                selected.clear()
            else:
                selected = set(range(len(options)))
        elif key in ("1", "2", "3", "4", "5"):
            idx = int(key) - 1
            if 0 <= idx < len(options):
                cursor = idx
                if idx in selected:
                    selected.remove(idx)
                else:
                    selected.add(idx)
        elif key == "ENTER":
            break
        elif key in ("ESC", "q", "Q"):
            raise KeyboardInterrupt
        render(first=False)

    return [options[i][0] for i in sorted(selected)]


def parse_harnesses_csv(raw: str) -> List[str]:
    if not raw or not raw.strip():
        return []
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if "all" in tokens:
        return list(ALL_HARNESSES)
    out: List[str] = []
    for t in tokens:
        if t in ALL_HARNESSES and t not in out:
            out.append(t)
        elif t in ("mcp", "mcp-snippet", "generic"):
            if "mcp-snippet" not in out:
                out.append("mcp-snippet")
        else:
            raise ValueError(f"Unknown harness '{t}'. Valid choices: {', '.join(ALL_HARNESSES)}, all")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dreamwiki-setup",
        description="DreamWiki cross-OS zero-dependency TUI installer and upgrader.",
    )
    p.add_argument("--hub-url", default="", help="Primary DreamWiki Hub URL (e.g. http://127.0.0.1:8788)")
    p.add_argument("--fallback-url", default="", help="Optional secondary fallback Hub URL")
    p.add_argument("--min-score", type=float, default=None, help=f"Recall min_score (default {DEFAULT_MIN_SCORE})")
    p.add_argument("--harnesses", default="", help="Comma-separated harnesses: claude,codex,pi,agy or all")
    p.add_argument("--token", default="", help="Optional MEMORY_API_TOKEN Bearer secret")
    p.add_argument("--device", default="", help="Optional device label for telemetry/recall")
    p.add_argument("--non-interactive", "-y", "--yes", action="store_true", help="Run without TUI prompts")
    p.add_argument("--interactive", action="store_true", help="Force interactive TUI even when flags are passed")
    p.add_argument("--dry-run", action="store_true", help="Probe and preview actions without writing any files")
    p.add_argument("--skip-smoke", action="store_true", help="Skip post-install local hook smoke check")
    p.add_argument("--print-mcp", action="store_true", help="Print generic MCP JSON snippet (Cursor/Windsurf/Cline)")
    p.add_argument("--client-dir", default="", help="Local client/ directory (omit for zero-clone remote download)")
    p.add_argument("--home", default="", help="Override target HOME directory")
    p.add_argument("--platform", default="auto", choices=["auto", "windows", "darwin", "linux"])
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = build_arg_parser().parse_args(argv)
    theme = AnsiTheme()
    home = Path(args.home).expanduser().resolve() if args.home else Path.home().resolve()
    plat = normalize_platform(args.platform)
    client_dir = Path(args.client_dir).resolve() if args.client_dir else None
    if client_dir is None:
        here = Path(__file__).resolve().parent
        if (here / "mem_hook.py").is_file() and (here / "pi" / "memory-hub.ts").is_file():
            client_dir = here

    existing_cfg = load_existing_hub_config(home)
    existing_urls = existing_cfg.get("urls") if isinstance(existing_cfg.get("urls"), list) else []
    default_hub = (
        args.hub_url.strip()
        or os.environ.get("DREAMWIKI_HUB_URL", "").strip()
        or (str(existing_urls[0]).strip() if existing_urls else DEFAULT_HUB_URL)
    )
    same_primary = (
        not args.hub_url.strip()
        or (bool(existing_urls) and args.hub_url.strip().rstrip("/") == str(existing_urls[0]).strip().rstrip("/"))
    )
    default_fallback = (
        args.fallback_url.strip()
        or (str(existing_urls[1]).strip() if (same_primary and len(existing_urls) > 1) else "")
    )
    default_token = args.token.strip() or os.environ.get("MEMORY_API_TOKEN", "").strip() or str(existing_cfg.get("token") or "").strip()
    default_device = args.device.strip() or str(existing_cfg.get("device") or "").strip() or _detect_default_device()

    # Determine interactive vs non-interactive mode:
    # - Explicit --non-interactive wins.
    # - If --hub-url and --harnesses are BOTH passed (without --interactive), default to non-interactive
    #   so scripted / curl|bash -s -- --hub-url ... --harnesses ... invocations stay 100% backward-compatible.
    tty_file, should_close_tty = _open_interactive_tty()
    has_tty = tty_file is not None and sys.stdout.isatty()
    auto_non_interactive = bool(args.hub_url.strip() and args.harnesses.strip() and not args.interactive)
    interactive = (not args.non_interactive) and (not auto_non_interactive) and (has_tty or args.interactive)

    try:
        theme.header("DreamWiki", f"v{SETUP_VERSION} · Cross-OS Client Setup ({plat})")
        probes = detect_harnesses(home=home)

        if interactive:
            hub_url = prompt_text(theme, "DreamWiki Hub URL", default=default_hub)
            hub_url = hub_url.strip().rstrip("/") or DEFAULT_HUB_URL
            fallback_url = default_fallback
            api_token = default_token
            device_name = default_device

            # Step 2: Live health probe BEFORE harness installation
            probe_urls = [hub_url] + ([fallback_url] if fallback_url and fallback_url != hub_url else [])
            h_res = probe_hub_health(probe_urls, token=api_token)
            if h_res["ok"]:
                h_info = h_res["health"]
                theme.success(
                    f"Connected to {h_res['url']} "
                    f"(v{h_info.get('version', '?')}, docs={h_info.get('doc_count', 0)}, embed={h_info.get('embed_status', '?')})"
                )
            else:
                theme.warning(f"Hub currently unreachable ({h_res.get('error')}) — you can still configure offline")

            # Step 3: Interactive multiselect
            preselected_cli = set(parse_harnesses_csv(args.harnesses)) if args.harnesses else set()
            options: List[Tuple[str, str, str, bool]] = []
            for key in ALL_HARNESSES:
                pr = probes[key]
                status_parts = []
                if pr.configured:
                    status_parts.append("configured")
                elif pr.detected:
                    status_parts.append("detected")
                else:
                    status_parts.append("not detected")
                hint = f"[{', '.join(status_parts)}] {pr.desc}"
                init_sel = (key in preselected_cli) if preselected_cli else (pr.detected or pr.configured)
                options.append((key, pr.label, hint, init_sel))
            options.append(
                ("mcp-snippet", "Generic MCP JSON Snippet", "Print copy-paste config for Cursor / Windsurf / Cline", args.print_mcp)
            )

            chosen = prompt_multiselect(theme, "Select harnesses to install / upgrade", options, tty_file=tty_file)
            print_mcp = args.print_mcp or ("mcp-snippet" in chosen)
            selected_harnesses = [k for k in chosen if k in ALL_HARNESSES]
        else:
            hub_url = default_hub.strip().rstrip("/")
            if not hub_url:
                theme.error("--hub-url is required in non-interactive mode")
                return 1
            fallback_url = default_fallback
            api_token = default_token
            device_name = default_device
            parsed_h = parse_harnesses_csv(args.harnesses) if args.harnesses else [
                k for k in ALL_HARNESSES if probes[k].detected or probes[k].configured
            ]
            print_mcp = args.print_mcp or ("mcp-snippet" in parsed_h)
            selected_harnesses = [k for k in parsed_h if k in ALL_HARNESSES]

            probe_urls = [hub_url] + ([fallback_url] if fallback_url and fallback_url != hub_url else [])
            h_res = probe_hub_health(probe_urls, token=api_token)
            if h_res["ok"]:
                h_info = h_res["health"]
                theme.success(
                    f"Connected to {h_res['url']} "
                    f"(v{h_info.get('version', '?')}, docs={h_info.get('doc_count', 0)}, embed={h_info.get('embed_status', '?')})"
                )
            else:
                theme.warning(f"Hub unreachable ({h_res.get('error')}); proceeding with configuration")

        if not selected_harnesses and not print_mcp:
            theme.warning("No harnesses selected; nothing was modified.")
            theme.outro("Done (no changes)")
            return 0

        if args.dry_run:
            theme.info(f"Dry-run mode — target home: {home}")
            theme.info(f"Would configure harnesses: {', '.join(selected_harnesses) or '(none)'}")
            if print_mcp:
                theme.info("Generic MCP JSON snippet:")
                for ln in build_generic_mcp_snippet(hub_url, api_token).splitlines():
                    theme.info(f"  {ln}")
            theme.outro("Dry-run complete (zero files written)")
            return 0

        if selected_harnesses:
            install_res = install_selected_harnesses(
                hub_url=hub_url,
                harnesses=selected_harnesses,
                fallback_url=fallback_url,
                min_score=args.min_score,
                api_token=api_token,
                device_name=device_name,
                home=home,
                client_dir=client_dir,
                platform_name=plat,
                dry_run=False,
            )
            for wf in install_res.written_files:
                theme.success(f"Updated {wf}")

            if not args.skip_smoke:
                smoke_ok, smoke_msg = run_hook_smoke(
                    install_res,
                    urls=[hub_url] + ([fallback_url] if fallback_url else []),
                    home=home,
                    token=api_token,
                )
                if smoke_ok:
                    theme.success(f"Smoke test: {smoke_msg}")
                else:
                    theme.warning(f"Smoke test: {smoke_msg}")

        if print_mcp:
            theme.step_title("Generic MCP JSON Snippet (Cursor / Windsurf / Cline)")
            for ln in build_generic_mcp_snippet(hub_url, api_token).splitlines():
                theme.info(f"  {ln}")

        theme.outro(
            f"DreamWiki connected ({', '.join(HARNESS_META[k]['label'] for k in selected_harnesses) or 'MCP snippet only'})"
        )
        return 0
    except KeyboardInterrupt:
        print()
        theme.warning("Setup cancelled by user.")
        return 130
    except Exception as exc:
        theme.error(f"Setup failed: {exc}")
        return 1
    finally:
        if should_close_tty and tty_file is not None:
            try:
                tty_file.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
