#!/usr/bin/env python3
"""Read-only investigation CLI for the decoupled Clean-Room Deep Dream Surgeon container.

Exposes strictly read-only evidence commands (zero write/push endpoints):
  - xray        : Fetch GET /audit/health 0-LLM quantile X-Ray report
  - sparks      : Fetch GET /audit/sparks recent has_spark & corrected session buoys
  - search-raw  : Query POST /raw/search L3 raw cold-tier transcripts
  - graph       : Inspect GET /graph or GET /graph/<slug> inbound/outbound dependencies
  - read        : Read GET /cards/<slug> full Markdown card & metadata
  - git-history : Run local read-only `git log -p` on the cloned working copy
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def _direct_request(
    hub_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    api_token: str = "",
    timeout: float = 15.0,
) -> Dict[str, Any]:
    base = (hub_url or "").rstrip("/")
    if not base:
        raise ValueError("DREAMWIKI_HUB_URL (or --hub-url) is required")
    url = f"{base}{path}"
    headers = {"Accept": "application/json"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    # Bypass OS HTTP proxies for LAN / Tailscale direct reachability
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def cmd_xray(hub_url: str, *, api_token: str = "", cooldown_days: Optional[int] = None, min_touched_cards: Optional[int] = None) -> Dict[str, Any]:
    params: Dict[str, str] = {}
    if cooldown_days is not None:
        params["cooldown_days"] = str(cooldown_days)
    if min_touched_cards is not None:
        params["min_touched_cards"] = str(min_touched_cards)
    qs = f"?{urllib.parse.urlencode(params)}" if params else ""
    return _direct_request(hub_url, f"/audit/health{qs}", method="GET", api_token=api_token)


def cmd_sparks(
    hub_url: str,
    *,
    api_token: str = "",
    days: int = 14,
    limit: int = 30,
) -> Dict[str, Any]:
    qs = urllib.parse.urlencode({"days": max(1, int(days)), "limit": max(1, int(limit))})
    return _direct_request(hub_url, f"/audit/sparks?{qs}", method="GET", api_token=api_token)


def cmd_search_raw(
    hub_url: str,
    query: str,
    *,
    api_token: str = "",
    top_k: int = 8,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    workspace: Optional[str] = None,
    tier: Optional[str] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {"query": query, "top_k": top_k}
    if date_from:
        body["date_from"] = date_from
    if date_to:
        body["date_to"] = date_to
    if workspace:
        body["workspace"] = workspace
    if tier:
        body["tier"] = tier
    return _direct_request(hub_url, "/raw/search", method="POST", payload=body, api_token=api_token)


def cmd_graph(hub_url: str, slug: Optional[str] = None, *, api_token: str = "") -> Dict[str, Any]:
    path = f"/graph/{urllib.parse.quote(slug.strip())}" if slug else "/graph"
    return _direct_request(hub_url, path, method="GET", api_token=api_token)


def cmd_read(hub_url: str, slug: str, *, api_token: str = "") -> Dict[str, Any]:
    return _direct_request(hub_url, f"/cards/{urllib.parse.quote(slug.strip())}", method="GET", api_token=api_token)


def cmd_git_history(repo_dir: Path, rel_path: str, *, limit: int = 5) -> Dict[str, Any]:
    r = subprocess.run(
        ["git", "log", f"-n{max(1, min(20, int(limit)))}", "-p", "--", rel_path],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return {
        "ok": r.returncode == 0,
        "path": rel_path,
        "log": r.stdout,
        "error": r.stderr.strip(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dreamwiki-ro",
        description="Read-only evidence investigation CLI for Deep Dream Surgeon (strictly zero writes).",
    )
    parser.add_argument(
        "--hub-url",
        default=os.environ.get("DREAMWIKI_HUB_URL", "http://127.0.0.1:8788"),
        help="DreamWiki server base URL (env: DREAMWIKI_HUB_URL)",
    )
    parser.add_argument(
        "--api-token",
        default=os.environ.get("MEMORY_API_TOKEN", ""),
        help="Optional Bearer token (env: MEMORY_API_TOKEN)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_xray = sub.add_parser("xray", help="Fetch 0-LLM quantile brain X-Ray report")
    p_xray.add_argument("--cooldown-days", type=int, default=None)
    p_xray.add_argument("--min-touched-cards", type=int, default=None)

    p_sparks = sub.add_parser("sparks", help="Fetch recent has_spark and corrected session buoys")
    p_sparks.add_argument("--days", type=int, default=14)
    p_sparks.add_argument("--limit", type=int, default=30)

    p_raw = sub.add_parser("search-raw", help="Search L3 lossless raw transcripts")
    p_raw.add_argument("query", help="Search keywords or semantic query")
    p_raw.add_argument("--top-k", type=int, default=8)
    p_raw.add_argument("--date-from", default=None)
    p_raw.add_argument("--date-to", default=None)
    p_raw.add_argument("--workspace", default=None)
    p_raw.add_argument("--tier", choices=["raw_pending", "raw_archive"], default=None)

    p_graph = sub.add_parser("graph", help="Inspect knowledge graph stats or card ego neighborhood")
    p_graph.add_argument("slug", nargs="?", default=None)

    p_read = sub.add_parser("read", help="Read full Markdown card and metadata")
    p_read.add_argument("slug", help="Card slug")

    p_git = sub.add_parser("git-history", help="Inspect read-only git log -p for a card file")
    p_git.add_argument("rel_path", help="Relative path inside the cloned memory repo (e.g. wiki/projects/foo.md)")
    p_git.add_argument("--repo-dir", default=".", help="Cloned memory repo path")
    p_git.add_argument("--limit", type=int, default=5)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "xray":
            out = cmd_xray(
                args.hub_url,
                api_token=args.api_token,
                cooldown_days=args.cooldown_days,
                min_touched_cards=args.min_touched_cards,
            )
        elif args.cmd == "sparks":
            out = cmd_sparks(
                args.hub_url,
                api_token=args.api_token,
                days=args.days,
                limit=args.limit,
            )
        elif args.cmd == "search-raw":
            out = cmd_search_raw(
                args.hub_url,
                args.query,
                api_token=args.api_token,
                top_k=args.top_k,
                date_from=args.date_from,
                date_to=args.date_to,
                workspace=args.workspace,
                tier=args.tier,
            )
        elif args.cmd == "graph":
            out = cmd_graph(args.hub_url, args.slug, api_token=args.api_token)
        elif args.cmd == "read":
            out = cmd_read(args.hub_url, args.slug, api_token=args.api_token)
        elif args.cmd == "git-history":
            out = cmd_git_history(Path(args.repo_dir), args.rel_path, limit=args.limit)
        else:
            parser.error(f"Unknown command: {args.cmd}")
            return 2
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        print(json.dumps({"ok": False, "http_status": exc.code, "error": err_body}, ensure_ascii=False), file=sys.stderr)
        return 1
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
