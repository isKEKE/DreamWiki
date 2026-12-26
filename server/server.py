import datetime
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from fastapi import Body, FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from connectors import ConnectorManager, SSRFBlockedError
from dream_worker import ALLOWED_CATEGORIES, DreamWorker
from health_xray import HealthXRayConfig, record_surgeon_watermark, run_brain_xray
from indexer import (
    FRONTMATTER_RE,
    PREDICATES,
    MemoryIndex,
    compute_epistemic_state,
    get_default_recall_format,
    get_l3_archive_decay_floor,
    get_l3_archive_half_life_days,
    get_recent_pulse_hours,
    get_ui_locale,
    get_volatile_decay_floor,
    get_volatile_half_life_days,
    get_volatile_stale_days,
    normalize_date_str,
    normalize_trust,
    normalize_volatility,
    redact_text,
    render_markdown_card,
    update_card_frontmatter,
)
from quarantine import QuarantineStore, get_index_auto_pass_max_ratio
from session_digester import SessionDigester

VERSION = "4.4.0"

REPO_DIR = Path(os.environ.get("MEMORY_REPO_DIR", "/data/repo"))
INDEX_DIR = Path(os.environ.get("MEMORY_INDEX_DIR", "/data/index"))
INBOX_DIR = Path(os.environ.get("MEMORY_INBOX_DIR", "/data/inbox"))
MODELS_DIR = Path(os.environ.get("MEMORY_MODELS_DIR", "/data/models"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
GIT_REMOTE_URL = os.environ.get("GIT_REMOTE_URL", "")
GIT_USER_NAME = os.environ.get("GIT_USER_NAME", "Memory Hub")
GIT_USER_EMAIL = os.environ.get("GIT_USER_EMAIL", "memory-hub@example.local")
MEMORY_OWNER_NAME = os.environ.get("MEMORY_OWNER_NAME", "user")
MEMORY_REPO_WEB_URL = os.environ.get("MEMORY_REPO_WEB_URL", "").rstrip("/")
SSH_MOUNT_DIR = Path(os.environ.get("SSH_MOUNT_DIR", "/mnt/ssh"))
RUNTIME_SSH_DIR = Path("/tmp/memory-hub-ssh")
_BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = _BASE_DIR / "static"
CLIENT_ASSETS_DIR = (
    Path(os.environ["DREAMWIKI_CLIENT_DIR"])
    if os.environ.get("DREAMWIKI_CLIENT_DIR", "").strip()
    else (_BASE_DIR / "client" if (_BASE_DIR / "client").is_dir() else _BASE_DIR.parent / "client")
)
WIKI_TEMPLATE_DIR = (
    Path(os.environ["DREAMWIKI_TEMPLATE_DIR"])
    if os.environ.get("DREAMWIKI_TEMPLATE_DIR", "").strip()
    else (_BASE_DIR / "wiki-template" if (_BASE_DIR / "wiki-template").is_dir() else _BASE_DIR.parent / "wiki-template")
)
ALLOWED_CLIENT_ASSETS: Dict[str, Tuple[str, str]] = {
    "mem_hook.py": ("mem_hook.py", "text/x-python; charset=utf-8"),
    "setup.py": ("setup.py", "text/x-python; charset=utf-8"),
    "install.sh": ("install.sh", "text/x-shellscript; charset=utf-8"),
    "install.ps1": ("install.ps1", "text/plain; charset=utf-8"),
    "pi/memory-hub.ts": ("pi/memory-hub.ts", "text/typescript; charset=utf-8"),
}

INBOX_DIR.mkdir(parents=True, exist_ok=True)
(INBOX_DIR / "pending").mkdir(parents=True, exist_ok=True)

GIT_LOCK = threading.RLock()
_INGEST_LOCK = threading.Lock()
_RECENT_INGEST_HASHES: Dict[str, float] = {}
_TURN_KEY_FILES: Dict[Tuple[str, str, str], str] = {}


class SlugCollisionError(ValueError):
    """Raised when attempting to create a card whose slug already exists in another category."""


def prepare_ssh() -> Dict[str, str]:
    env = os.environ.copy()
    key_src = SSH_MOUNT_DIR / "id_ed25519"
    if key_src.exists():
        RUNTIME_SSH_DIR.mkdir(parents=True, exist_ok=True)
        os.chmod(RUNTIME_SSH_DIR, 0o700)
        key_dst = RUNTIME_SSH_DIR / "id_ed25519"
        shutil.copyfile(key_src, key_dst)
        os.chmod(key_dst, 0o600)
        env["GIT_SSH_COMMAND"] = (
            f"ssh -i {key_dst} -o StrictHostKeyChecking=accept-new "
            f"-o UserKnownHostsFile={RUNTIME_SSH_DIR / 'known_hosts'} -o IdentitiesOnly=yes"
        )
    return env


def git_run(args: List[str], check: bool = False) -> Tuple[int, str, str]:
    with GIT_LOCK:
        env = prepare_ssh()
        subprocess.run(
            ["git", "config", "--global", "--add", "safe.directory", str(REPO_DIR)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        r = subprocess.run(
            ["git", *args],
            cwd=str(REPO_DIR),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if check and r.returncode != 0:
            raise RuntimeError(f"git {args} failed: {r.stderr or r.stdout}")
        return r.returncode, r.stdout.strip(), r.stderr.strip()


def git_sync_push(commit_msg: str) -> Dict[str, Any]:
    with GIT_LOCK:
        if GIT_REMOTE_URL:
            git_run(["remote", "set-url", "origin", GIT_REMOTE_URL])
        git_run(["config", "user.name", GIT_USER_NAME])
        git_run(["config", "user.email", GIT_USER_EMAIL])
        git_run(["add", "-A"])
        _, status, _ = git_run(["status", "--porcelain"])
        if not status:
            return {"committed": False, "pushed": False, "note": "nothing_to_commit"}
        msg_norm = (commit_msg or "dream: update").replace("\r\n", "\n").strip()
        if "\n\n" in msg_norm:
            subj, body = msg_norm.split("\n\n", 1)
            commit_args = ["commit", "-m", subj.strip(), "-m", body.strip()]
        else:
            commit_args = ["commit", "-m", msg_norm]
        rc_c, out_c, err_c = git_run(commit_args)
        if rc_c != 0:
            return {"committed": False, "pushed": False, "error": err_c or out_c}
        if not GIT_REMOTE_URL:
            _, sha, _ = git_run(["rev-parse", "--short", "HEAD"])
            return {"committed": True, "commit": sha, "pushed": False, "push_error": "no_remote_configured"}
        rc_p, out_p, err_p = git_run(["push", "origin", "main"])
        _, sha, _ = git_run(["rev-parse", "--short", "HEAD"])
        return {
            "committed": True,
            "commit": sha,
            "pushed": rc_p == 0,
            "push_error": "" if rc_p == 0 else (err_p or out_p),
        }


def git_head() -> str:
    rc, out, _ = git_run(["rev-parse", "--short", "HEAD"])
    return out if rc == 0 else "unknown"


def _parse_bool_env(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def ensure_bootstrap_repo(
    repo_dir: Optional[Path] = None,
    template_dir: Optional[Path] = None,
    auto_bootstrap: Optional[bool] = None,
) -> Dict[str, Any]:
    """Safely initialize a completely empty memory repository from wiki-template/.

    Triple empty-directory guard:
    1. Respects DREAMWIKI_AUTO_BOOTSTRAP (default true).
    2. Refuses if `.git`, `index.md`, or `wiki/` already exist.
    3. Refuses if any non-system entry exists in the target directory.
    """
    enabled = _parse_bool_env("DREAMWIKI_AUTO_BOOTSTRAP", True) if auto_bootstrap is None else bool(auto_bootstrap)
    if not enabled:
        return {"bootstrapped": False, "reason": "disabled"}

    target_repo = Path(repo_dir) if repo_dir is not None else REPO_DIR
    src_template = Path(template_dir) if template_dir is not None else WIKI_TEMPLATE_DIR

    with GIT_LOCK:
        target_repo.mkdir(parents=True, exist_ok=True)
        if (
            (target_repo / ".git").exists()
            or (target_repo / "index.md").exists()
            or (target_repo / "wiki").exists()
        ):
            return {"bootstrapped": False, "reason": "existing_markers"}

        non_ignored = [
            p.name for p in target_repo.iterdir() if p.name not in ("lost+found", ".DS_Store")
        ]
        if non_ignored:
            return {"bootstrapped": False, "reason": "non_empty_directory"}

        if not src_template.is_dir() or not (src_template / "index.md").is_file():
            return {"bootstrapped": False, "reason": "template_missing"}

        shutil.copytree(src_template, target_repo, dirs_exist_ok=True)
        for sub in ("wiki/profile", "wiki/ideas", "wiki/concepts", "wiki/projects", "wiki/decisions", "episodes", "raw"):
            (target_repo / sub).mkdir(parents=True, exist_ok=True)

        sha = ""
        try:
            env = prepare_ssh()
            r_init = subprocess.run(
                ["git", "init", "-b", "main"],
                cwd=str(target_repo),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if r_init.returncode != 0:
                subprocess.run(
                    ["git", "init"],
                    cwd=str(target_repo),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                subprocess.run(
                    ["git", "symbolic-ref", "HEAD", "refs/heads/main"],
                    cwd=str(target_repo),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            subprocess.run(["git", "config", "user.name", GIT_USER_NAME], cwd=str(target_repo), env=env, capture_output=True, text=True)
            subprocess.run(["git", "config", "user.email", GIT_USER_EMAIL], cwd=str(target_repo), env=env, capture_output=True, text=True)
            subprocess.run(["git", "add", "-A"], cwd=str(target_repo), env=env, capture_output=True, text=True)
            subprocess.run(
                ["git", "commit", "-m", "init: bootstrap DreamWiki from wiki-template"],
                cwd=str(target_repo),
                env=env,
                capture_output=True,
                text=True,
            )
            r_sha = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(target_repo),
                env=env,
                capture_output=True,
                text=True,
            )
            if r_sha.returncode == 0:
                sha = r_sha.stdout.strip()
        except Exception:
            sha = ""
        return {"bootstrapped": True, "reason": "bootstrapped", "commit": sha}


BOOTSTRAP_INFO = ensure_bootstrap_repo()
quarantine = QuarantineStore(INDEX_DIR)
index = MemoryIndex(REPO_DIR, INDEX_DIR, MODELS_DIR, EMBED_MODEL, inbox_dir=INBOX_DIR)
session_digester = SessionDigester(index)
connectors = ConnectorManager(INBOX_DIR, INDEX_DIR, quarantine=quarantine)
dream_worker = DreamWorker(
    REPO_DIR,
    INBOX_DIR,
    INDEX_DIR,
    index,
    git_sync_push,
    quarantine=quarantine,
    git_lock=GIT_LOCK,
)
app = FastAPI(title="DreamWiki · Personal Memory Hub", version=VERSION)


def _route_requires_auth(method: str, path: str) -> bool:
    m = method.upper()
    if m == "OPTIONS":
        return False
    if m in ("GET", "HEAD") and (path in ("/health", "/") or path.startswith("/client/")):
        return False
    if m not in ("GET", "HEAD"):
        return True
    protected_prefixes = (
        "/dream",
        "/connectors",
        "/quarantine",
        "/reindex",
        "/mcp",
        "/audit",
        "/cards",
        "/l0-index",
        "/pulse-delta",
        "/graph",
        "/raw",
    )
    return any(path == p or path.startswith(p + "/") for p in protected_prefixes)


@app.middleware("http")
async def bearer_auth_middleware(request: Request, call_next):
    expected = os.environ.get("MEMORY_API_TOKEN", "").strip()
    if expected and _route_requires_auth(request.method, request.url.path):
        auth_header = (request.headers.get("authorization") or "").strip()
        provided = ""
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()
        if not provided or not hmac.compare_digest(provided, expected):
            return JSONResponse(
                {"detail": "Unauthorized: valid Bearer token required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
    return await call_next(request)


@app.on_event("startup")
def on_startup():
    index.load_embedder_async()
    dream_worker.start_scheduler()


@app.on_event("shutdown")
def on_shutdown():
    session_digester.shutdown()


class RecallRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=12)
    min_score: float = Field(default=0.48, ge=0.0, le=1.0)
    include_archived: bool = False
    force: bool = False
    use_ppr: bool = True
    include_raw: Optional[str] = Field(default=None, pattern="^(auto|always|never)$")
    scope: Optional[str] = None
    harness: Optional[str] = None
    workspace: Optional[str] = None
    device: Optional[str] = ""
    session_id: Optional[str] = None
    exclude_session_id: Optional[str] = None
    exclude_slugs: List[str] = Field(default_factory=list)
    exclude_raw_refs: List[str] = Field(default_factory=list)
    recall_format: Optional[str] = Field(default=None, pattern="^(pointer|excerpt)$")
    pulse_since: Optional[str] = None


class RawSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=8, ge=1, le=20)
    min_score: float = Field(default=0.28, ge=0.0, le=1.0)
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    workspace: Optional[str] = None
    tier: Optional[str] = Field(default=None, pattern="^(raw_pending|raw_archive)$")


class IngestRequest(BaseModel):
    harness: str
    session_id: str = ""
    workspace: str = ""
    device: Optional[str] = ""
    user_input: str = ""
    assistant_output: str = ""
    transcript_path: str = ""
    turn_key: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class WriteCardRequest(BaseModel):
    category: str = Field(default="ideas", pattern="^(profile|ideas|concepts|projects|decisions)$")
    slug: str
    title: str
    content: str
    l0_summary: Optional[str] = None
    status: str = "exploring"
    scope: str = "global"
    trust: Optional[str] = None
    volatility: Optional[str] = None
    verified_at: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    related: List[str] = Field(default_factory=list)
    relations: List[Dict[str, str]] = Field(default_factory=list)
    push: bool = True


class VerifyCardRequest(BaseModel):
    volatility: Optional[str] = None
    push: bool = True


class FlagStaleRequest(BaseModel):
    reason: str = ""
    source: str = "api"


class ClipRequest(BaseModel):
    title: str = ""
    url: str = ""
    text: str = ""
    note: str = ""
    tags: List[str] = Field(default_factory=list)


class ApproveQuarantineRequest(BaseModel):
    category: Optional[str] = None
    slug: Optional[str] = None
    title: Optional[str] = None
    trust: Optional[str] = None
    volatility: Optional[str] = None
    status: Optional[str] = None
    tags: Optional[List[str]] = None
    push: bool = True


class RejectQuarantineRequest(BaseModel):
    reason: str = ""


class BaselineRequest(BaseModel):
    days: int = Field(default=7, ge=1, le=365)
    save: bool = False
    label: str = ""


class SurgeonWatermarkRequest(BaseModel):
    commit_sha: str = ""
    note: str = ""
    date: Optional[str] = None


def _safe_slug(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip().lower()).strip("-")


def _append_log(today: str, action: str, detail: str) -> None:
    log_file = REPO_DIR / "log.md"
    log_entry = f"\n## [{today}] {action} | {detail}\n"
    with open(log_file, "a", encoding="utf-8", newline="\n") as f:
        f.write(log_entry)


def write_wiki_card(req: WriteCardRequest) -> Dict[str, Any]:
    safe_slug = _safe_slug(req.slug)
    if not safe_slug:
        raise ValueError("invalid slug")
    today = datetime.date.today().isoformat()
    rel_path = f"wiki/{req.category}/{safe_slug}.md"

    with GIT_LOCK:
        existing = index.docs.get(safe_slug)
        if existing and existing["path"] != rel_path:
            raise SlugCollisionError(
                f"Slug '{safe_slug}' already exists at '{existing['path']}'; "
                f"update category '{existing['category']}' or choose a distinct slug."
            )

        target = REPO_DIR / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)

        valid_from = today
        if target.exists():
            try:
                old_raw = target.read_text(encoding="utf-8")
                m = FRONTMATTER_RE.match(old_raw)
                if m:
                    parsed = yaml.safe_load(m.group(1))
                    if isinstance(parsed, dict) and parsed.get("valid_from"):
                        valid_from = normalize_date_str(parsed["valid_from"]) or today
            except Exception:
                pass

        clean_content = redact_text(req.content.strip())
        typed_map: Dict[str, str] = {}
        for r in req.relations:
            if isinstance(r, dict):
                to_s = _safe_slug(str(r.get("to") or r.get("target") or "").strip("[]"))
                tp = str(r.get("type") or r.get("predicate") or "relates_to").strip().lower()
                if to_s and to_s != safe_slug:
                    typed_map[to_s] = tp if tp in PREDICATES else "relates_to"

        rel_slugs: List[str] = []
        for x in req.related:
            s = _safe_slug(x.strip().strip("[]"))
            if s and s != safe_slug:
                rel_slugs.append(s)
                typed_map.setdefault(s, "relates_to")
        for s in sorted(typed_map.keys()):
            if s not in rel_slugs:
                rel_slugs.append(s)

        trust = normalize_trust(req.trust, req.category)
        volatility = normalize_volatility(req.volatility, req.category)
        verified_at = normalize_date_str(req.verified_at) or today
        clean_tags = [str(t).strip() for t in req.tags if str(t).strip()]

        meta: Dict[str, Any] = {
            "title": req.title.strip(),
            "status": req.status.strip().lower(),
            "scope": req.scope.strip().lower(),
            "trust": trust,
            "volatility": volatility,
            "verified_at": verified_at,
            "updated": today,
            "valid_from": valid_from,
            "superseded_by": None,
            "tags": clean_tags,
            "related": [f"[[{s}]]" for s in rel_slugs],
        }
        if typed_map:
            meta["relations"] = [{"to": to_s, "type": tp} for to_s, tp in sorted(typed_map.items())]
        if req.l0_summary and str(req.l0_summary).strip():
            meta["l0_summary"] = redact_text(str(req.l0_summary).strip())[:80]

        md = render_markdown_card(meta, clean_content)
        target.write_text(md, encoding="utf-8", newline="\n")

        _append_log(today, "write", f"{req.title.strip()} (`{rel_path}`)")

        reindex_info = index.rebuild(with_embeddings=True)
        if req.l0_summary and str(req.l0_summary).strip():
            index.compile_l0_index(write=True)
        git_info = git_sync_push(f"memory: update {rel_path}") if req.push else {"committed": False}
        return {
            "path": rel_path,
            "slug": safe_slug,
            "trust": trust,
            "volatility": volatility,
            "verified_at": verified_at,
            "reindex": reindex_info,
            "git": git_info,
        }


def verify_wiki_card(slug: str, volatility: Optional[str] = None, push: bool = True) -> Optional[Dict[str, Any]]:
    with GIT_LOCK:
        card = index.get_card(slug)
        if not card:
            return None
        target = REPO_DIR / card["path"]
        if not target.exists():
            return None

        today = datetime.date.today().isoformat()
        raw_text = target.read_text(encoding="utf-8")
        new_vol = normalize_volatility(volatility, card["category"]) if volatility else card["volatility"]
        updates = {
            "trust": "user_verified",
            "volatility": new_vol,
            "verified_at": today,
            "updated": today,
        }
        updated_md = update_card_frontmatter(raw_text, updates)
        target.write_text(updated_md, encoding="utf-8", newline="\n")

        _append_log(today, "verify", f"{card['title']} (`{card['path']}`) — re-verified as user_verified")
        index.clear_stale_flag(card["slug"])
        reindex_info = index.rebuild(with_embeddings=True)
        git_info = git_sync_push(f"memory: verify {card['path']}") if push else {"committed": False}

        refreshed = index.get_card(card["slug"]) or {}
        ep = compute_epistemic_state(refreshed) if refreshed else {
            "trust": "user_verified",
            "volatility": new_vol,
            "verified_at": today,
            "age_days": 0,
            "is_stale": False,
        }
        return {
            "ok": True,
            "slug": card["slug"],
            "path": card["path"],
            **ep,
            "reindex": reindex_info,
            "git": git_info,
        }


def _is_safe_core_target(target_path: str) -> bool:
    norm = (target_path or "").replace("\\", "/").strip("/")
    if ".." in norm.split("/"):
        return False
    if norm == "index.md":
        return True
    return norm.startswith("wiki/profile/") and norm.endswith(".md") and len(norm.split("/")) == 3


def approve_quarantine_item(item_id: str, req: Optional[ApproveQuarantineRequest] = None) -> Dict[str, Any]:
    opts = req or ApproveQuarantineRequest()
    today = datetime.date.today().isoformat()

    with GIT_LOCK:
        item = quarantine.get(item_id)
        if not item:
            return {"ok": False, "error": f"quarantine item not found: {item_id}", "status_code": 404}

        kind = item.get("kind")
        if kind == "core_proposal":
            rel_path = str(item.get("target_path") or "")
            if not _is_safe_core_target(rel_path):
                return {"ok": False, "error": f"unsafe core proposal target: {rel_path}", "status_code": 400}
            target = REPO_DIR / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            proposed = redact_text(str(item.get("content") or ""))
            if not proposed.strip():
                return {"ok": False, "error": "empty proposed content", "status_code": 400}
            target.write_text(proposed if proposed.endswith("\n") else proposed + "\n", encoding="utf-8", newline="\n")
            _append_log(today, "quarantine-approve", f"{item.get('title', rel_path)} (`{rel_path}`)")
            quarantine.mark_resolved(item_id, "approved", {"applied_path": rel_path})
            reindex_info = index.rebuild(with_embeddings=True)
            git_info = git_sync_push(f"quarantine: approve {rel_path}") if opts.push else {"committed": False}
            return {
                "ok": True,
                "id": item_id,
                "action": "approved",
                "kind": kind,
                "path": rel_path,
                "slug": item.get("proposed_slug", ""),
                "reindex": reindex_info,
                "git": git_info,
            }

        # Clip approval -> create/update external wiki card
        cat = (opts.category or item.get("proposed_category") or "ideas").strip().lower()
        if cat not in ALLOWED_CATEGORIES:
            cat = "ideas"
        raw_slug = opts.slug or item.get("proposed_slug") or f"clip-{item_id[-6:]}"
        slug = _safe_slug(raw_slug) or f"clip-{item_id[-6:]}"
        rel_path = f"wiki/{cat}/{slug}.md"

        existing = index.docs.get(slug)
        if existing and existing["path"] != rel_path:
            if opts.slug:
                raise SlugCollisionError(
                    f"Slug '{slug}' already exists at '{existing['path']}'; choose a distinct slug."
                )
            slug = f"{slug}-clip-{item_id[-4:]}"
            rel_path = f"wiki/{cat}/{slug}.md"

        title = (opts.title or item.get("title") or slug).strip()
        trust = normalize_trust(opts.trust or item.get("trust") or "external_untrusted", cat)
        volatility = normalize_volatility(opts.volatility or item.get("volatility") or "volatile", cat)
        status = (opts.status or "exploring").strip().lower()
        tags = opts.tags if opts.tags is not None else (item.get("tags") or [])
        tags = [str(t).strip() for t in tags if str(t).strip()]
        if "clip" not in [t.lower() for t in tags]:
            tags.append("clip")

        body_parts: List[str] = []
        if item.get("url"):
            body_parts.append(f"> Source: {item['url']} (clipped {today})")
        if item.get("note"):
            body_parts.append(f"## Note\n\n{redact_text(str(item['note']).strip())}")
        if item.get("content"):
            body_parts.append(f"## Excerpt\n\n{redact_text(str(item['content']).strip())}")
        body = "\n\n".join(body_parts).strip() or title

        meta: Dict[str, Any] = {
            "title": title,
            "status": status,
            "scope": "global",
            "trust": trust,
            "volatility": volatility,
            "verified_at": today,
            "updated": today,
            "valid_from": today,
            "superseded_by": None,
            "tags": tags,
            "related": [],
        }
        target = REPO_DIR / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_markdown_card(meta, body), encoding="utf-8", newline="\n")

        _append_log(today, "quarantine-approve", f"Clip '{title}' (`{rel_path}`, trust={trust})")
        quarantine.mark_resolved(item_id, "approved", {"applied_path": rel_path, "applied_slug": slug})
        reindex_info = index.rebuild(with_embeddings=True)
        git_info = git_sync_push(f"quarantine: approve clip {rel_path}") if opts.push else {"committed": False}
        return {
            "ok": True,
            "id": item_id,
            "action": "approved",
            "kind": kind or "clip",
            "path": rel_path,
            "slug": slug,
            "trust": trust,
            "volatility": volatility,
            "reindex": reindex_info,
            "git": git_info,
        }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    ui_file = STATIC_DIR / "index.html"
    if ui_file.exists():
        return FileResponse(ui_file, media_type="text/html; charset=utf-8")
    return HTMLResponse(f"<h1>DreamWiki v{VERSION}</h1><p>UI static/index.html missing.</p>")


@app.get("/client/{asset:path}")
def get_client_asset(asset: str):
    norm = (asset or "").strip().lstrip("/")
    if "\\" in norm or ".." in norm.split("/") or norm not in ALLOWED_CLIENT_ASSETS:
        return JSONResponse({"detail": "Client asset not found"}, status_code=404)
    rel_file, media_type = ALLOWED_CLIENT_ASSETS[norm]
    base_dir = CLIENT_ASSETS_DIR.resolve()
    target = (base_dir / rel_file).resolve()
    try:
        target.relative_to(base_dir)
    except ValueError:
        return JSONResponse({"detail": "Client asset not found"}, status_code=404)
    if not target.is_file():
        return JSONResponse({"detail": "Client asset not found"}, status_code=404)
    return FileResponse(
        target,
        media_type=media_type,
        headers={
            "X-DreamWiki-Client-Version": VERSION,
            "Cache-Control": "no-cache",
        },
    )


@app.get("/health")
def health():
    ds = dream_worker.status()
    g_stats = index.get_graph().get("stats", {})
    emb_st = index.get_embed_status()
    l3_st = index.get_l3_stats()
    return {
        "status": "ok",
        "version": VERSION,
        "client_version": VERSION,
        "bootstrapped": bool(BOOTSTRAP_INFO.get("bootstrapped", False)),
        "ui_locale": get_ui_locale(),
        "repo_head": git_head(),
        "owner": MEMORY_OWNER_NAME,
        "repo_web_url": MEMORY_REPO_WEB_URL,
        "auth_enabled": bool(os.environ.get("MEMORY_API_TOKEN", "").strip()),
        "doc_count": len(index.docs),
        "edge_count": g_stats.get("edge_count", 0),
        "typed_edge_count": g_stats.get("typed_edge_count", 0),
        "stale_count": g_stats.get("stale_count", 0),
        "volatile_stale_days": get_volatile_stale_days(),
        "volatile_half_life_days": get_volatile_half_life_days(),
        "volatile_decay_floor": get_volatile_decay_floor(),
        "index_auto_pass_max_ratio": get_index_auto_pass_max_ratio(),
        "embed_model": EMBED_MODEL,
        "embed_status": index.embed_status,
        "embed_error": index.embed_error,
        "embed_provider": emb_st.get("provider", ""),
        "embed_active_endpoint": emb_st.get("active_endpoint", ""),
        "embed_endpoints": emb_st.get("endpoints", []),
        "embed_profile": emb_st.get("profile", {}),
        "l3_raw_enabled": l3_st.get("enabled", True),
        "l3_raw_chunks": l3_st.get("raw_chunks_total", 0),
        "l3_raw_pending": l3_st.get("raw_pending_chunks", 0),
        "l3_raw_archive": l3_st.get("raw_archive_chunks", 0),
        "l3_raw_vectors": l3_st.get("raw_vectors_ready", 0),
        "l3_archive_half_life_days": get_l3_archive_half_life_days(),
        "l3_archive_decay_floor": get_l3_archive_decay_floor(),
        "default_recall_format": get_default_recall_format(),
        "recent_pulse_hours": get_recent_pulse_hours(),
        "l25_digests": len(index.session_digests),
        "session_digester": session_digester.status(),
        "pending_inbox": ds["pending_items"],
        "pending_quarantine": quarantine.pending_count(),
        "dream": ds["config"],
        "connectors": connectors.status(),
    }


@app.get("/l0-index")
def l0_index(
    include_recent: bool = False,
    recent_hours: Optional[int] = None,
    workspace: Optional[str] = None,
):
    text = index.render_workspace_guided_l0(workspace) if workspace else index.get_l0_index()
    resp: Dict[str, Any] = {
        "repo_head": git_head(),
        "owner": MEMORY_OWNER_NAME,
        "repo_web_url": MEMORY_REPO_WEB_URL,
        "client_version": VERSION,
        "chars": len(text),
        "content": text,
    }
    if workspace:
        resp["workspace"] = workspace
    if include_recent:
        pulse = index.get_recent_pulse(hours=recent_hours)
        resp["recent_pulse"] = pulse["formatted"]
        resp["recent_pulse_cursor"] = pulse.get("recent_pulse_cursor", "")
        resp["recent_pulse_meta"] = {
            "hours": pulse["hours"],
            "item_count": pulse["item_count"],
            "episode_count": pulse["episode_count"],
            "digest_session_count": pulse.get("digest_session_count", 0),
            "pending_session_count": pulse["pending_session_count"],
            "recent_pulse_cursor": pulse.get("recent_pulse_cursor", ""),
            "chars": pulse["chars"],
        }
    return resp


@app.get("/pulse-delta")
def pulse_delta_http(since: str = "", exclude_session_id: Optional[str] = None, hours: Optional[int] = None):
    return index.get_pulse_delta(
        since=since,
        exclude_session_id=exclude_session_id,
        hours=hours,
    )


@app.get("/graph")
def graph_full():
    return index.get_graph()


@app.get("/graph/{slug}")
def graph_ego(slug: str):
    res = index.get_graph(slug)
    if "error" in res:
        return JSONResponse(res, status_code=404)
    return res


@app.post("/recall")
def recall(req: RecallRequest):
    return index.recall(
        query=req.query,
        top_k=req.top_k,
        min_score=req.min_score,
        include_archived=req.include_archived,
        force=req.force,
        scope_filter=req.scope,
        use_ppr=req.use_ppr,
        include_raw=req.include_raw,
        exclude_session_id=req.exclude_session_id,
        exclude_slugs=req.exclude_slugs,
        exclude_raw_refs=req.exclude_raw_refs,
        recall_format=req.recall_format,
        pulse_since=req.pulse_since,
    )


@app.post("/raw/search")
def search_raw_http(req: RawSearchRequest):
    return index.search_raw(
        query=req.query,
        top_k=req.top_k,
        min_score=req.min_score,
        date_from=req.date_from,
        date_to=req.date_to,
        workspace=req.workspace,
        tier=req.tier,
    )


def _find_pending_file_for_turn_key(
    pending_dir: Path, harness: str, session_id: str, turn_key: str
) -> Optional[Path]:
    """Locate an existing pending JSON file matching `(harness, session_id, turn_key)`."""
    cache_key = (harness, session_id, turn_key)
    cached_name = _TURN_KEY_FILES.get(cache_key)
    if cached_name:
        candidate = pending_dir / cached_name
        if candidate.is_file():
            return candidate
        _TURN_KEY_FILES.pop(cache_key, None)

    if not pending_dir.exists():
        return None
    try:
        candidates = sorted(
            pending_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    for pf in candidates:
        try:
            obj = json.loads(pf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if (
            isinstance(obj, dict)
            and str(obj.get("harness") or "") == harness
            and str(obj.get("session_id") or "") == session_id
            and str(obj.get("turn_key") or "") == turn_key
        ):
            _TURN_KEY_FILES[cache_key] = pf.name
            return pf
    return None


@app.post("/ingest", status_code=202)
def ingest(req: IngestRequest):
    u_clean = redact_text(req.user_input.strip()[:6000])
    a_clean = redact_text(req.assistant_output.strip()[:8000])
    if len(u_clean) < 4 and len(a_clean) < 20:
        return {"queued": False, "reason": "empty_or_too_short"}

    meta = dict(req.metadata or {})
    device = (req.device or "").strip() or str(meta.get("device") or "").strip()
    if device and not meta.get("device"):
        meta["device"] = device

    turn_key = re.sub(r"[^a-zA-Z0-9._:-]+", "-", (req.turn_key or "").strip()).strip("-")[:80]
    pending_dir = INBOX_DIR / "pending"
    pending_dir.mkdir(parents=True, exist_ok=True)

    with _INGEST_LOCK:
        sig = hashlib.sha1(
            f"{req.harness}:{device}:{req.session_id}:{turn_key}:{u_clean[:300]}:{a_clean[:300]}:{a_clean[-200:]}:{len(a_clean)}".encode("utf-8")
        ).hexdigest()
        now_ts = time.time()
        prev_ts = _RECENT_INGEST_HASHES.get(sig, 0.0)
        if now_ts - prev_ts < 30.0:
            return {"queued": False, "reason": "duplicate_within_30s"}
        _RECENT_INGEST_HASHES[sig] = now_ts
        if len(_RECENT_INGEST_HASHES) > 200:
            cutoff = now_ts - 120.0
            for k in [k for k, v in _RECENT_INGEST_HASHES.items() if v < cutoff]:
                _RECENT_INGEST_HASHES.pop(k, None)

        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        replaced = False
        existing_file: Optional[Path] = None
        if turn_key and req.session_id:
            existing_file = _find_pending_file_for_turn_key(
                pending_dir, req.harness, req.session_id, turn_key
            )

        if existing_file is not None:
            item_id = existing_file.stem
            out_file = existing_file
            replaced = True
        else:
            item_id = f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
            out_file = pending_dir / f"{item_id}.json"

        payload: Dict[str, Any] = {
            "id": item_id,
            "received_at": now,
            "harness": req.harness,
            "device": device,
            "session_id": req.session_id,
            "workspace": req.workspace,
            "transcript_path": req.transcript_path,
            "user_input": u_clean,
            "assistant_output": a_clean,
            "metadata": meta,
        }
        if turn_key:
            payload["turn_key"] = turn_key

        source_ref = f"inbox/pending/{out_file.name}"
        out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if turn_key and req.session_id:
            _TURN_KEY_FILES[(req.harness, req.session_id, turn_key)] = out_file.name
            if len(_TURN_KEY_FILES) > 300:
                oldest_keys = list(_TURN_KEY_FILES.keys())[:-300]
                for k in oldest_keys:
                    _TURN_KEY_FILES.pop(k, None)

        try:
            if replaced:
                index.remove_raw_source_ref(source_ref)
            l3_info = index.index_raw_turn(
                payload,
                source_tier="raw_pending",
                source_ref=source_ref,
                with_embeddings=True,
            )
        except Exception as exc:
            l3_info = {"indexed": 0, "embedded": 0, "error": str(exc)[:200]}

        try:
            digest_info = session_digester.submit_turn(payload, replaced=replaced)
        except Exception as exc:
            digest_info = {"accepted": False, "error": str(exc)[:200]}

    resp: Dict[str, Any] = {"queued": True, "id": item_id, "l3": l3_info, "digest": digest_info}
    if turn_key:
        resp["replaced"] = replaced
    return resp


@app.post("/reindex")
def reindex(pull: bool = False, full: bool = False):
    with GIT_LOCK:
        pull_info = {}
        if pull:
            if GIT_REMOTE_URL:
                git_run(["remote", "set-url", "origin", GIT_REMOTE_URL])
            rc, out, err = git_run(["pull", "--ff-only", "origin", "main"])
            pull_info = {"ok": rc == 0, "out": out, "err": err}
        info = index.rebuild(with_embeddings=True, force_full_embeddings=full)
        return {"pull": pull_info, "reindex": info, "repo_head": git_head()}


@app.post("/cards")
def create_or_update_card(req: WriteCardRequest):
    try:
        return write_wiki_card(req)
    except SlugCollisionError as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.get("/cards/{slug}")
def read_card_http(slug: str):
    card = index.get_card(slug)
    if not card:
        return JSONResponse({"error": f"card not found: {slug}"}, status_code=404)
    index.record_card_read(card["slug"])
    return card


@app.post("/cards/{slug}/verify")
def verify_card_http(slug: str, req: Optional[VerifyCardRequest] = Body(default=None)):
    opts = req or VerifyCardRequest()
    res = verify_wiki_card(slug, volatility=opts.volatility, push=opts.push)
    if not res:
        return JSONResponse({"error": f"card not found: {slug}"}, status_code=404)
    return res


@app.post("/cards/{slug}/flag-stale")
def flag_card_stale_http(slug: str, req: Optional[FlagStaleRequest] = Body(default=None)):
    opts = req or FlagStaleRequest()
    res = index.flag_card_stale(slug, reason=opts.reason, source=opts.source)
    if not res:
        return JSONResponse({"error": f"card not found: {slug}"}, status_code=404)
    return res


@app.get("/audit/sparks")
def audit_sparks(days: int = 14, limit: int = 30):
    return index.list_spark_digests(days=days, limit=limit)


@app.get("/audit/stale")
def audit_stale(days: Optional[int] = None):
    return index.get_stale_cards(stale_days=days)


@app.get("/audit/health")
def audit_health(
    cooldown_days: Optional[int] = None,
    min_touched_cards: Optional[int] = None,
    as_of_date: Optional[str] = None,
):
    cfg = HealthXRayConfig.from_env(
        cooldown_days=cooldown_days,
        min_touched_l1_cards=min_touched_cards,
    )
    ref_date: Optional[datetime.date] = None
    if as_of_date:
        try:
            ref_date = datetime.date.fromisoformat(as_of_date[:10])
        except ValueError:
            ref_date = None
    return run_brain_xray(index, REPO_DIR, INDEX_DIR, cfg=cfg, as_of_date=ref_date)


@app.get("/audit/telemetry")
def audit_telemetry(days: int = 7):
    return index.get_telemetry_summary(days=days)


@app.post("/audit/baseline")
def audit_baseline(req: Optional[BaselineRequest] = Body(default=None)):
    opts = req or BaselineRequest()
    xray = run_brain_xray(index, REPO_DIR, INDEX_DIR)
    xray_summary = {
        "actionable_findings_count": xray.get("actionable_findings_count", 0),
        "duplicate_candidates_count": len(xray.get("duplicate_candidates", {}).get("candidates", [])),
        "bloated_cards_count": len(xray.get("length_outliers", {}).get("bloated_cards", [])),
        "orphan_l1_count": len(xray.get("orphan_l1_cards", [])),
        "orphan_episode_ratio": xray.get("corpus", {}).get("orphan_episode_ratio", 0.0),
        "trigger_should_run": xray.get("trigger_gate", {}).get("should_trigger", False),
    }
    save_path: Optional[Path] = None
    if opts.save:
        safe_lbl = _safe_slug(opts.label) or "snapshot"
        ts_tag = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        save_path = INDEX_DIR / "baselines" / f"brain_baseline_{ts_tag}_{safe_lbl}.json"
    return index.export_brain_baseline(
        days=opts.days,
        xray_summary=xray_summary,
        label=opts.label,
        save_path=save_path,
    )


@app.post("/audit/surgeon-watermark")
def audit_surgeon_watermark(req: Optional[SurgeonWatermarkRequest] = Body(default=None)):
    opts = req or SurgeonWatermarkRequest()
    ref_date: Optional[datetime.date] = None
    if opts.date:
        try:
            ref_date = datetime.date.fromisoformat(opts.date[:10])
        except ValueError:
            ref_date = None
    commit_sha = opts.commit_sha.strip() or git_head()
    wm = record_surgeon_watermark(INDEX_DIR, commit_sha=commit_sha, as_of_date=ref_date, note=opts.note)
    return {"ok": True, "watermark": wm}


# ---------------- Quarantine Governance Endpoints (/quarantine) ----------------


@app.get("/quarantine")
def quarantine_list():
    items = quarantine.list_pending()
    return {"count": len(items), "items": items}


@app.post("/quarantine/{item_id}/approve")
def quarantine_approve(item_id: str, req: Optional[ApproveQuarantineRequest] = Body(default=None)):
    try:
        res = approve_quarantine_item(item_id, req)
    except SlugCollisionError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=409)
    if not res.get("ok"):
        return JSONResponse({"ok": False, "error": res.get("error", "approve failed")}, status_code=res.get("status_code", 400))
    return res


@app.post("/quarantine/{item_id}/reject")
def quarantine_reject(item_id: str, req: Optional[RejectQuarantineRequest] = Body(default=None)):
    opts = req or RejectQuarantineRequest()
    resolved = quarantine.mark_resolved(item_id, "rejected", {"reject_reason": opts.reason.strip()})
    if not resolved:
        return JSONResponse({"ok": False, "error": f"quarantine item not found: {item_id}"}, status_code=404)
    return {"ok": True, "id": item_id, "action": "rejected", "reason": opts.reason.strip()}


# ---------------- Dream Worker Endpoints (/dream) ----------------


@app.get("/dream/status")
def dream_status():
    return dream_worker.status()


@app.post("/dream/test-llm")
def dream_test_llm():
    return dream_worker.test_llm_connection()


@app.post("/dream/trigger")
def dream_trigger(dry_run: bool = False, max_items: Optional[int] = None):
    return dream_worker.run_dream(dry_run=dry_run, max_items=max_items)


# ---------------- Lightweight Connectors (/connectors) ----------------


@app.get("/connectors/status")
def connectors_status():
    return connectors.status()


@app.post("/connectors/gitea/sync")
def connectors_gitea_sync(force: bool = False, dry_run: bool = False, max_repos: int = 20):
    return connectors.sync_gitea(force=force, dry_run=dry_run, max_repos=max_repos)


@app.post("/connectors/clip")
def connectors_clip(req: ClipRequest):
    try:
        res = connectors.ingest_clip(
            title=req.title,
            url=req.url,
            text=req.text,
            note=req.note,
            tags=req.tags,
        )
        if not res.get("ok"):
            return JSONResponse(res, status_code=400)
        return res
    except SSRFBlockedError as e:
        return JSONResponse({"ok": False, "blocked": True, "error": f"SSRF blocked: {e}"}, status_code=400)
    except ValueError as e:
        return JSONResponse({"ok": False, "blocked": True, "error": str(e)}, status_code=400)


# ---------------- Native MCP Streamable HTTP Endpoint (/mcp) ----------------

MCP_TOOLS = [
    {
        "name": "memory_index",
        "description": "Read the user's L0 personal worldview index (index.md) listing preferences, active ideas, concepts, and project anchors.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "memory_search",
        "description": "Hybrid semantic + keyword + weighted directed PPR multi-hop search over the user's personal local-first memory wiki with section-level excerpts, epistemic trust/volatility/staleness hints, and sovereign L3 raw fallback.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Concept, question, idea name, or keywords to search."},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 12},
                "include_archived": {"type": "boolean", "default": False},
                "use_ppr": {"type": "boolean", "default": True},
                "include_raw": {"type": "string", "enum": ["auto", "always", "never"], "default": "auto"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_search_raw",
        "description": "Explicitly search the L3 lossless raw cold-tier archive (today's unconsolidated pending turns and historical raw conversation transcripts) with optional date, workspace, and tier filters. Use when distilled cards compress away exact commands, logs, rejected options, or verbatim details.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords, error code, command, or semantic question to search in raw transcripts."},
                "top_k": {"type": "integer", "default": 8, "minimum": 1, "maximum": 20},
                "date_from": {"type": "string", "description": "Optional inclusive lower date bound (YYYY-MM-DD)."},
                "date_to": {"type": "string", "description": "Optional inclusive upper date bound (YYYY-MM-DD)."},
                "workspace": {"type": "string", "description": "Optional workspace path substring filter."},
                "tier": {"type": "string", "enum": ["raw_pending", "raw_archive"], "description": "Optional L3 tier filter."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_read",
        "description": "Read the full Markdown content, epistemic metadata (trust/volatility/verified_at), typed outbound/inbound predicate relations, and backlinks of a specific personal memory card. Accepts either `target` or its alias `slug`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Card slug (e.g. 'persona-agent') or relative path."},
                "slug": {"type": "string", "description": "Alias of target: card slug (e.g. 'persona-agent')."},
            },
        },
    },
    {
        "name": "memory_graph",
        "description": "Inspect the typed predicate knowledge graph and 2-hop PPR neighborhood for a specific card slug, or omit slug for full graph stats.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Optional card slug to inspect typed inbound/outbound relations and 2-hop PPR neighbors."},
            },
        },
    },
    {
        "name": "memory_write",
        "description": "Create or update a Markdown wiki card in the user's personal memory (supports typed micro-ontology relations and epistemic trust/volatility fields), commit & push to Git, and refresh index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": ["profile", "ideas", "concepts", "projects", "decisions"]},
                "slug": {"type": "string", "description": "ASCII kebab-case filename slug (e.g. 'voice-agent-idea')."},
                "title": {"type": "string"},
                "content": {"type": "string", "description": "Markdown body without frontmatter."},
                "status": {"type": "string", "default": "exploring"},
                "scope": {"type": "string", "default": "global"},
                "trust": {"type": "string", "enum": ["user_verified", "self_conversation", "external_untrusted"]},
                "volatility": {"type": "string", "enum": ["timeless", "evolving", "volatile"]},
                "verified_at": {"type": "string", "description": "Optional YYYY-MM-DD verification date."},
                "tags": {"type": "array", "items": {"type": "string"}},
                "related": {"type": "array", "items": {"type": "string"}, "description": "Related card slugs for wikilinks."},
                "relations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "to": {"type": "string"},
                            "type": {"type": "string", "enum": list(PREDICATES.keys())},
                        },
                        "required": ["to", "type"],
                    },
                },
            },
            "required": ["category", "slug", "title", "content"],
        },
    },
    {
        "name": "memory_dream",
        "description": "Inspect Dream Worker status, preview a dry-run consolidation, trigger consolidation, or sync lightweight connectors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["status", "dry_run", "run", "test_llm", "gitea_sync"], "default": "status"},
                "max_items": {"type": "integer", "minimum": 1, "maximum": 50},
            },
        },
    },
    {
        "name": "memory_clip",
        "description": "Quickly clip a web URL (SSRF-guarded), excerpt, or fleeting note into the Quarantine review queue (external untrusted input is never merged straight into wiki/ without approval).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "url": {"type": "string"},
                "text": {"type": "string"},
                "note": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "memory_quarantine",
        "description": "List, approve, or reject pending Quarantine items (untrusted external clips and high-blast-radius index.md / wiki/profile/* proposals).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "approve", "reject"], "default": "list"},
                "item_id": {"type": "string", "description": "Required for approve/reject."},
                "category": {"type": "string", "enum": ["profile", "ideas", "concepts", "projects", "decisions"]},
                "slug": {"type": "string"},
                "title": {"type": "string"},
                "trust": {"type": "string", "enum": ["user_verified", "self_conversation", "external_untrusted"]},
                "volatility": {"type": "string", "enum": ["timeless", "evolving", "volatile"]},
                "reason": {"type": "string", "description": "Optional rejection reason."},
            },
        },
    },
    {
        "name": "memory_verify_card",
        "description": "Re-verify an existing wiki card: updates verified_at to today and promotes trust to user_verified while preserving body and relations verbatim.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Card slug to re-verify."},
                "volatility": {"type": "string", "enum": ["timeless", "evolving", "volatile"]},
            },
            "required": ["slug"],
        },
    },
    {
        "name": "memory_audit_stale",
        "description": "List stale volatile cards whose verified_at exceeds VOLATILE_STALE_DAYS (default 60 days) and should be re-verified.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "minimum": 1, "description": "Optional stale threshold in days."},
            },
        },
    },
    {
        "name": "memory_audit_health",
        "description": "Run a zero-LLM quantile-adaptive full-brain X-Ray across L0/L1/L2/graph/telemetry: duplicate P98 pairs, linked recency skew, flagged stale cards, bloated IQR cards, orphans/cold cards, L0 drift, section audit bundles, and the dual-channel Deep Dream trigger gate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cooldown_days": {"type": "integer", "minimum": 0, "description": "Optional cooldown override in days."},
                "min_touched_cards": {"type": "integer", "minimum": 0, "description": "Optional min touched L1 cards override."},
            },
        },
    },
    {
        "name": "memory_flag_stale",
        "description": "Flag an outdated, superseded, or misleading memory card for Deep Dream Surgeon audit and metabolism without waiting for passive expiry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Card slug to flag as stale or superseded."},
                "reason": {"type": "string", "description": "Concise reason explaining why this card is outdated or replaced."},
            },
            "required": ["slug"],
        },
    },
]


def _mcp_text_result(text: str, is_error: bool = False) -> Dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _handle_mcp_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "memory_index":
        return _mcp_text_result(index.get_l0_index() or "(empty index)")
    if name == "memory_search":
        res = index.recall(
            query=str(args.get("query", "")),
            top_k=int(args.get("top_k", 5)),
            min_score=0.25,
            include_archived=bool(args.get("include_archived", False)),
            force=True,
            use_ppr=bool(args.get("use_ppr", True)),
            include_raw=str(args.get("include_raw", "auto")),
        )
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    if name == "memory_search_raw":
        res = index.search_raw(
            query=str(args.get("query", "")),
            top_k=int(args.get("top_k", 8)),
            date_from=args.get("date_from"),
            date_to=args.get("date_to"),
            workspace=args.get("workspace"),
            tier=args.get("tier"),
        )
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    if name == "memory_read":
        raw_target = str(args.get("target") or args.get("slug") or "").strip()
        if not raw_target:
            return _mcp_text_result("Card target or slug is required", is_error=True)
        card = index.get_card(raw_target)
        if not card:
            return _mcp_text_result(f"Card not found: {raw_target}", is_error=True)
        index.record_card_read(card["slug"])
        out_rels = [f"{e['type']} -> [[{e['slug']}]]" for e in card.get("outbound", [])]
        in_rels = [f"[[{e['slug']}]] -{e['type']}->" for e in card.get("inbound", [])]
        out = (
            f"# File: {card['path']} (status={card['status']}, scope={card['scope']}, "
            f"trust={card['trust']}, volatility={card['volatility']}, verified_at={card['verified_at']}, "
            f"age_days={card['age_days']}, is_stale={card['is_stale']}, pagerank={card.get('pagerank', 0)})\n"
            f"Outbound typed relations: {out_rels}\n"
            f"Inbound typed relations: {in_rels}\n\n"
            f"{card['raw']}"
        )
        return _mcp_text_result(out)
    if name == "memory_graph":
        g = index.get_graph(args.get("slug"))
        return _mcp_text_result(json.dumps(g, ensure_ascii=False, indent=2))
    if name == "memory_write":
        req = WriteCardRequest(
            category=args["category"],
            slug=args["slug"],
            title=args["title"],
            content=args["content"],
            status=args.get("status", "exploring"),
            scope=args.get("scope", "global"),
            trust=args.get("trust"),
            volatility=args.get("volatility"),
            verified_at=args.get("verified_at"),
            tags=args.get("tags") or [],
            related=args.get("related") or [],
            relations=args.get("relations") or [],
        )
        res = write_wiki_card(req)
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    if name == "memory_dream":
        action = str(args.get("action") or "status")
        max_items = args.get("max_items")
        if action == "status":
            res = dream_worker.status()
        elif action == "test_llm":
            res = dream_worker.test_llm_connection()
        elif action == "dry_run":
            res = dream_worker.run_dream(dry_run=True, max_items=max_items)
        elif action == "run":
            res = dream_worker.run_dream(dry_run=False, max_items=max_items)
        elif action == "gitea_sync":
            res = connectors.sync_gitea(force=False, dry_run=False)
        else:
            return _mcp_text_result(f"Unknown dream action: {action}", is_error=True)
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    if name == "memory_clip":
        try:
            res = connectors.ingest_clip(
                title=str(args.get("title") or ""),
                url=str(args.get("url") or ""),
                text=str(args.get("text") or ""),
                note=str(args.get("note") or ""),
                tags=args.get("tags") or [],
            )
            return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2), is_error=not res.get("ok", False))
        except (SSRFBlockedError, ValueError) as e:
            return _mcp_text_result(f"Clip blocked: {e}", is_error=True)
    if name == "memory_quarantine":
        action = str(args.get("action") or "list")
        if action == "list":
            items = quarantine.list_pending()
            return _mcp_text_result(json.dumps({"count": len(items), "items": items}, ensure_ascii=False, indent=2))
        item_id = str(args.get("item_id") or "").strip()
        if not item_id:
            return _mcp_text_result("item_id is required for approve/reject", is_error=True)
        if action == "approve":
            req = ApproveQuarantineRequest(
                category=args.get("category"),
                slug=args.get("slug"),
                title=args.get("title"),
                trust=args.get("trust"),
                volatility=args.get("volatility"),
            )
            res = approve_quarantine_item(item_id, req)
            return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2), is_error=not res.get("ok", False))
        if action == "reject":
            reason = str(args.get("reason") or "")
            resolved = quarantine.mark_resolved(item_id, "rejected", {"reject_reason": reason})
            if not resolved:
                return _mcp_text_result(f"Quarantine item not found: {item_id}", is_error=True)
            return _mcp_text_result(json.dumps({"ok": True, "id": item_id, "action": "rejected"}, ensure_ascii=False, indent=2))
        return _mcp_text_result(f"Unknown quarantine action: {action}", is_error=True)
    if name == "memory_verify_card":
        slug = str(args.get("slug") or "").strip()
        res = verify_wiki_card(slug, volatility=args.get("volatility"))
        if not res:
            return _mcp_text_result(f"Card not found: {slug}", is_error=True)
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    if name == "memory_audit_stale":
        days = args.get("days")
        res = index.get_stale_cards(stale_days=int(days) if days is not None else None)
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    if name == "memory_audit_health":
        cd = args.get("cooldown_days")
        mt = args.get("min_touched_cards")
        cfg = HealthXRayConfig.from_env(
            cooldown_days=int(cd) if cd is not None else None,
            min_touched_l1_cards=int(mt) if mt is not None else None,
        )
        res = run_brain_xray(index, REPO_DIR, INDEX_DIR, cfg=cfg)
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    if name == "memory_flag_stale":
        slug = str(args.get("slug") or "").strip()
        if not slug:
            return _mcp_text_result("slug is required", is_error=True)
        res = index.flag_card_stale(slug, reason=str(args.get("reason") or ""), source="mcp")
        if not res:
            return _mcp_text_result(f"Card not found: {slug}", is_error=True)
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    return _mcp_text_result(f"Unknown tool: {name}", is_error=True)


@app.post("/mcp")
@app.post("/mcp/")
async def mcp_post(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}, status_code=400)

    def dispatch(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            proto = params.get("protocolVersion") or "2025-03-26"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "personal-memory-hub", "version": VERSION},
                    "instructions": "DreamWiki v4.0 local-first dual-tier sovereign memory: governed L1/L2 wiki cards with section-level recall, micro-ontology PPR, smooth volatile decay & JIT verification hints, plus lossless L3 raw cold-tier drill-down via memory_search_raw.",
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                result = _handle_mcp_tool(tool_name, tool_args)
            except Exception as e:
                result = _mcp_text_result(f"Tool error: {e}", is_error=True)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}
        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    if isinstance(body, list):
        responses = [r for r in (dispatch(m) for m in body) if r is not None]
        if not responses:
            return Response(status_code=202)
        return JSONResponse(responses)

    res = dispatch(body)
    if res is None:
        return Response(status_code=202)
    return JSONResponse(res)


@app.get("/mcp")
@app.get("/mcp/")
def mcp_get():
    return Response(status_code=405, headers={"Allow": "POST"})


@app.delete("/mcp")
@app.delete("/mcp/")
def mcp_delete():
    return Response(status_code=204)
