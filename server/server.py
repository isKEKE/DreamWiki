"""Personal Memory Hub — FastAPI server, status dashboard, and native Streamable HTTP MCP."""

import datetime
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from dream_worker import DreamWorker
from indexer import MemoryIndex, redact_text

REPO_DIR = Path(os.environ.get("MEMORY_REPO_DIR", "/data/repo"))
INDEX_DIR = Path(os.environ.get("MEMORY_INDEX_DIR", "/data/index"))
INBOX_DIR = Path(os.environ.get("MEMORY_INBOX_DIR", "/data/inbox"))
MODELS_DIR = Path(os.environ.get("MEMORY_MODELS_DIR", "/data/models"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
GIT_REMOTE_URL = os.environ.get("GIT_REMOTE_URL", "")
GIT_USER_NAME = os.environ.get("GIT_USER_NAME", "Memory Hub")
GIT_USER_EMAIL = os.environ.get("GIT_USER_EMAIL", "memory-hub@example.local")
MEMORY_OWNER_NAME = os.environ.get("MEMORY_OWNER_NAME", "user")
MEMORY_REPO_WEB_URL = os.environ.get("MEMORY_REPO_WEB_URL", "")
SSH_MOUNT_DIR = Path(os.environ.get("SSH_MOUNT_DIR", "/mnt/ssh"))
RUNTIME_SSH_DIR = Path("/tmp/memory-hub-ssh")

INBOX_DIR.mkdir(parents=True, exist_ok=True)
(INBOX_DIR / "pending").mkdir(parents=True, exist_ok=True)

_RECENT_INGEST_HASHES: Dict[str, float] = {}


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
    env = prepare_ssh()
    subprocess.run(
        ["git", "config", "--global", "--add", "safe.directory", str(REPO_DIR)],
        capture_output=True,
        text=True,
    )
    r = subprocess.run(["git", *args], cwd=str(REPO_DIR), env=env, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {args} failed: {r.stderr or r.stdout}")
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def git_sync_push(commit_msg: str) -> Dict[str, Any]:
    if GIT_REMOTE_URL:
        git_run(["remote", "set-url", "origin", GIT_REMOTE_URL])
    git_run(["config", "user.name", GIT_USER_NAME])
    git_run(["config", "user.email", GIT_USER_EMAIL])
    git_run(["add", "-A"])
    _, status, _ = git_run(["status", "--porcelain"])
    if not status:
        return {"committed": False, "pushed": False, "note": "nothing_to_commit"}
    rc_c, out_c, err_c = git_run(["commit", "-m", commit_msg])
    if rc_c != 0:
        return {"committed": False, "pushed": False, "error": err_c or out_c}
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


index = MemoryIndex(REPO_DIR, INDEX_DIR, MODELS_DIR, EMBED_MODEL)
dream_worker = DreamWorker(REPO_DIR, INBOX_DIR, INDEX_DIR, index, git_sync_push)
app = FastAPI(title="Personal Memory Hub", version="1.1.0")


@app.on_event("startup")
def on_startup():
    index.load_embedder_async()
    dream_worker.start_scheduler()


class RecallRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=10)
    min_score: float = Field(default=0.52, ge=0.0, le=1.0)
    include_archived: bool = False
    force: bool = False
    scope: Optional[str] = None
    harness: Optional[str] = None
    workspace: Optional[str] = None


class IngestRequest(BaseModel):
    harness: str
    session_id: str = ""
    workspace: str = ""
    user_input: str = ""
    assistant_output: str = ""
    transcript_path: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class WriteCardRequest(BaseModel):
    category: str = Field(default="ideas", pattern="^(profile|ideas|concepts|projects|decisions)$")
    slug: str
    title: str
    content: str
    status: str = "exploring"
    scope: str = "global"
    tags: List[str] = Field(default_factory=list)
    related: List[str] = Field(default_factory=list)
    push: bool = True


def write_wiki_card(req: WriteCardRequest) -> Dict[str, Any]:
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", req.slug.strip().lower()).strip("-")
    if not safe_slug:
        raise ValueError("invalid slug")
    today = datetime.date.today().isoformat()
    rel_path = f"wiki/{req.category}/{safe_slug}.md"
    target = REPO_DIR / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)

    clean_content = redact_text(req.content.strip())
    rel_links = [
        f'"[[{re.sub(r"[^a-zA-Z0-9_-]+", "-", x.strip().strip("[]").lower())}]]"'
        for x in req.related
        if x.strip()
    ]
    tags_yaml = ", ".join(req.tags)
    related_yaml = ", ".join(rel_links)

    md = (
        f"---\n"
        f"title: {req.title.strip()}\n"
        f"status: {req.status.strip()}\n"
        f"scope: {req.scope.strip()}\n"
        f"updated: {today}\n"
        f"valid_from: {today}\n"
        f"superseded_by: null\n"
        f"tags: [{tags_yaml}]\n"
        f"related: [{related_yaml}]\n"
        f"---\n\n"
        f"{clean_content}\n"
    )
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)

    log_file = REPO_DIR / "log.md"
    log_entry = f"\n## [{today}] write | {req.title.strip()} (`{rel_path}`)\n- Updated via Memory Hub API/MCP.\n"
    with open(log_file, "a", encoding="utf-8", newline="\n") as f:
        f.write(log_entry)

    reindex_info = index.rebuild(with_embeddings=True)
    git_info = git_sync_push(f"memory: update {rel_path}") if req.push else {"committed": False}
    return {"path": rel_path, "slug": safe_slug, "reindex": reindex_info, "git": git_info}


@app.get("/", response_class=HTMLResponse)
def dashboard():
    ds = dream_worker.status()
    st = ds["state"]
    cards = sorted(index.docs.values(), key=lambda d: (d["path"], d["slug"]))
    rows = "".join(
        f"<tr><td><code>{html.escape(c['slug'])}</code></td>"
        f"<td>{html.escape(c['title'])}</td>"
        f"<td><code>{html.escape(c['status'])}</code></td>"
        f"<td><code>{html.escape(c['scope'])}</code></td>"
        f"<td>{html.escape(c['updated'])}</td></tr>"
        for c in cards
    )
    repo_link = (
        f' · <a href="{html.escape(MEMORY_REPO_WEB_URL)}" target="_blank">Git Repo</a>'
        if MEMORY_REPO_WEB_URL
        else ""
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Personal Memory Hub</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:920px;margin:2rem auto;padding:0 1rem;color:#1f2937;background:#f9fafb}}
h1{{margin:0 0 .25rem;font-size:1.5rem}} .sub{{color:#6b7280;margin-bottom:1.25rem;font-size:.92rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.75rem;margin-bottom:1.25rem}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:.85rem 1rem}}
.k{{color:#6b7280;font-size:.8rem}} .v{{font-size:1.2rem;font-weight:600;margin-top:.2rem}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden;font-size:.9rem}}
th,td{{text-align:left;padding:.55rem .75rem;border-bottom:1px solid #f3f4f6}} th{{background:#f3f4f6;font-weight:600}}
code{{background:#f3f4f6;padding:.1rem .35rem;border-radius:4px;font-size:.85em}}
a{{color:#2563eb;text-decoration:none}} a:hover{{text-decoration:underline}}
</style></head><body>
<h1>Personal Memory Hub</h1>
<div class="sub">Local-First Cross-Harness Wiki &amp; Dream Engine · Git HEAD <code>{html.escape(git_head())}</code>{repo_link} · <a href="/health">/health</a> · <a href="/dream/status">/dream/status</a></div>
<div class="grid">
  <div class="card"><div class="k">Wiki Cards</div><div class="v">{len(index.docs)}</div></div>
  <div class="card"><div class="k">Embedder</div><div class="v">{html.escape(index.embed_status)}</div></div>
  <div class="card"><div class="k">Inbox Pending / Archived</div><div class="v">{ds['pending_items']} / {ds['archived_items']}</div></div>
  <div class="card"><div class="k">Dream Model</div><div class="v">{html.escape(str(ds['config']['model']))}</div></div>
</div>
<div class="card" style="margin-bottom:1rem">
  <div class="k">Last Dream Run</div>
  <div style="margin-top:.35rem">Status: <code>{html.escape(str(st.get('last_status')))}</code> · At: <code>{html.escape(str(st.get('last_run_at') or '-'))}</code> · Commit: <code>{html.escape(str(st.get('last_commit') or '-'))}</code><br/>Summary: {html.escape(str(st.get('last_summary') or '—'))}</div>
</div>
<table><thead><tr><th>Slug</th><th>Title</th><th>Status</th><th>Scope</th><th>Updated</th></tr></thead><tbody>{rows}</tbody></table>
</body></html>"""
    return HTMLResponse(page)


@app.get("/health")
def health():
    ds = dream_worker.status()
    return {
        "status": "ok",
        "version": "1.1.0",
        "repo_head": git_head(),
        "doc_count": len(index.docs),
        "embed_model": EMBED_MODEL,
        "embed_status": index.embed_status,
        "embed_error": index.embed_error,
        "pending_inbox": ds["pending_items"],
        "dream": ds["config"],
    }


@app.get("/l0-index")
def l0_index():
    text = index.get_l0_index()
    return {
        "repo_head": git_head(),
        "chars": len(text),
        "content": text,
    }


@app.post("/recall")
def recall(req: RecallRequest):
    return index.recall(
        query=req.query,
        top_k=req.top_k,
        min_score=req.min_score,
        include_archived=req.include_archived,
        force=req.force,
        scope_filter=req.scope,
    )


@app.post("/ingest", status_code=202)
def ingest(req: IngestRequest):
    u_clean = redact_text(req.user_input.strip()[:6000])
    a_clean = redact_text(req.assistant_output.strip()[:8000])
    if len(u_clean) < 4 and len(a_clean) < 20:
        return {"queued": False, "reason": "empty_or_too_short"}

    sig = hashlib.sha1(f"{req.harness}:{req.session_id}:{u_clean[:300]}:{a_clean[:300]}".encode("utf-8")).hexdigest()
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
    item_id = f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    payload = {
        "id": item_id,
        "received_at": now,
        "harness": req.harness,
        "session_id": req.session_id,
        "workspace": req.workspace,
        "transcript_path": req.transcript_path,
        "user_input": u_clean,
        "assistant_output": a_clean,
        "metadata": req.metadata,
    }
    out_file = INBOX_DIR / "pending" / f"{item_id}.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"queued": True, "id": item_id}


@app.post("/reindex")
def reindex(pull: bool = False):
    pull_info = {}
    if pull:
        if GIT_REMOTE_URL:
            git_run(["remote", "set-url", "origin", GIT_REMOTE_URL])
        rc, out, err = git_run(["pull", "--ff-only", "origin", "main"])
        pull_info = {"ok": rc == 0, "out": out, "err": err}
    info = index.rebuild(with_embeddings=True)
    return {"pull": pull_info, "reindex": info, "repo_head": git_head()}


@app.post("/cards")
def create_or_update_card(req: WriteCardRequest):
    return write_wiki_card(req)


@app.get("/cards/{slug}")
def read_card_http(slug: str):
    card = index.get_card(slug)
    if not card:
        return JSONResponse({"error": f"card not found: {slug}"}, status_code=404)
    return card


@app.get("/dream/status")
def dream_status():
    return dream_worker.status()


@app.post("/dream/test-llm")
def dream_test_llm():
    return dream_worker.test_llm_connection()


@app.post("/dream/trigger")
def dream_trigger(dry_run: bool = False, max_items: Optional[int] = None):
    return dream_worker.run_dream(dry_run=dry_run, max_items=max_items)


# ---------------- Native MCP Streamable HTTP Endpoint (/mcp) ----------------

MCP_TOOLS = [
    {
        "name": "memory_index",
        "description": f"Read {MEMORY_OWNER_NAME}'s L0 personal worldview index (index.md) listing preferences, active ideas, concepts, and project anchors.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "memory_search",
        "description": "Hybrid semantic + keyword + wikilink 1-hop search over the personal local-first memory wiki.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Concept, question, idea name, or keywords to search."},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10},
                "include_archived": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_read",
        "description": "Read the full Markdown content and backlinks of a specific memory card by slug or relative path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Card slug (e.g. 'always-on-agents') or relative path."},
            },
            "required": ["target"],
        },
    },
    {
        "name": "memory_graph",
        "description": "Inspect the wikilink graph for a specific card slug, or omit slug to list all cards and links.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Optional card slug to inspect inbound/outbound neighbors."},
            },
        },
    },
    {
        "name": "memory_write",
        "description": "Create or update a Markdown wiki card in personal memory, commit & push to Git, and refresh the search index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": ["profile", "ideas", "concepts", "projects", "decisions"]},
                "slug": {"type": "string", "description": "ASCII kebab-case filename slug."},
                "title": {"type": "string"},
                "content": {"type": "string", "description": "Markdown body without frontmatter."},
                "status": {"type": "string", "default": "exploring"},
                "scope": {"type": "string", "default": "global"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "related": {"type": "array", "items": {"type": "string"}, "description": "Related card slugs for wikilinks."},
            },
            "required": ["category", "slug", "title", "content"],
        },
    },
    {
        "name": "memory_dream",
        "description": "Inspect Dream Worker status, test LLM connectivity, preview a dry-run consolidation, or trigger an immediate consolidation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["status", "dry_run", "run", "test_llm"], "default": "status"},
                "max_items": {"type": "integer", "minimum": 1, "maximum": 50},
            },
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
        )
        return _mcp_text_result(json.dumps(res, ensure_ascii=False, indent=2))
    if name == "memory_read":
        card = index.get_card(str(args.get("target", "")))
        if not card:
            return _mcp_text_result(f"Card not found: {args.get('target')}", is_error=True)
        out = (
            f"# File: {card['path']} (status={card['status']}, scope={card['scope']})\n"
            f"Outbound links: {card['links']}\n"
            f"Backlinks: {card['backlinks']}\n\n"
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
            tags=args.get("tags") or [],
            related=args.get("related") or [],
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
        else:
            return _mcp_text_result(f"Unknown dream action: {action}", is_error=True)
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
                    "serverInfo": {"name": "personal-memory-hub", "version": "1.1.0"},
                    "instructions": "Local-first personal memory wiki. Use memory_search/memory_read/memory_write/memory_dream to inspect or maintain personal memory.",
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
