import base64
import datetime
import html
import ipaddress
import json
import os
import re
import socket
import urllib.parse
import uuid
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from indexer import redact_text
from quarantine import QuarantineStore

MAX_CLIP_BYTES = 2 * 1024 * 1024  # 2 MB hard cap
MAX_CLIP_REDIRECTS = 5
ALLOWED_CLIP_SCHEMES = {"http", "https"}
CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


class SSRFBlockedError(ValueError):
    """Raised when a target URL violates SSRF safety policy."""


def _is_forbidden_ip(ip_obj: Any) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if _is_forbidden_ip(ip_obj.ipv4_mapped):
            return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in CGNAT_NET:
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def validate_public_url(url: str) -> str:
    """Validate that a URL uses http/https and resolves strictly to public global IP addresses."""
    raw = (url or "").strip()
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_CLIP_SCHEMES:
        raise SSRFBlockedError(f"Blocked URL scheme '{scheme or 'empty'}'; only http/https allowed.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise SSRFBlockedError("Blocked URL with missing hostname.")
    if host in ("localhost", "ip6-localhost", "ip6-loopback") or host.endswith((".localhost", ".local", ".internal")):
        raise SSRFBlockedError(f"Blocked internal hostname '{host}'.")

    # Check direct IP literal first
    try:
        ip_lit = ipaddress.ip_address(host)
    except ValueError:
        ip_lit = None

    if ip_lit is not None:
        if _is_forbidden_ip(ip_lit):
            raise SSRFBlockedError(f"Blocked non-public IP address '{ip_lit}'.")
        return raw

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise SSRFBlockedError(f"DNS resolution failed for '{host}': {e}")

    resolved_ips = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = sockaddr[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        resolved_ips.append(ip_obj)
        if _is_forbidden_ip(ip_obj):
            raise SSRFBlockedError(f"Blocked host '{host}' resolving to non-public IP '{ip_obj}'.")

    if not resolved_ips:
        raise SSRFBlockedError(f"Host '{host}' did not resolve to any valid IP address.")
    return raw


class _ReadableHTMLParser(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe"}
    BLOCK_TAGS = {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li", "blockquote", "pre", "tr", "br"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: List[str] = []
        self.text_parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in self.BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self.BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = data.strip()
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        else:
            self.text_parts.append(cleaned + " ")


def extract_readable_html(raw_html: str) -> Tuple[str, str]:
    parser = _ReadableHTMLParser()
    parser.feed(raw_html)
    title = html.unescape(" ".join(parser.title_parts)).strip()
    body = html.unescape("".join(parser.text_parts))
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return title, body


class ConnectorManager:
    """Lightweight, zero-dependency connectors: Gitea Repo Sync + SSRF-safe Web/Text Quick-Clip."""

    def __init__(self, inbox_dir: Path, index_dir: Path, quarantine: Optional[QuarantineStore] = None) -> None:
        self.inbox_dir = inbox_dir
        self.pending_dir = inbox_dir / "pending"
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = index_dir / "connector_state.json"
        self.quarantine = quarantine or QuarantineStore(index_dir)

    def _gitea_cfg(self) -> Dict[str, Any]:
        return {
            "api_url": os.environ.get("GITEA_API_URL", "").rstrip("/"),
            "owner": os.environ.get("GITEA_OWNER", "").strip(),
            "token": os.environ.get("GITEA_API_TOKEN", "").strip(),
            "ignore_repos": {
                r.strip().lower()
                for r in os.environ.get("GITEA_IGNORE_REPOS", "personal-memory").split(",")
                if r.strip()
            },
        }

    def load_state(self) -> Dict[str, Any]:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {
            "gitea": {
                "last_sync_at": None,
                "last_status": "never_run",
                "last_queued": 0,
                "tracked_repos": {},
            },
            "clip": {
                "total_clips": 0,
                "last_clip_at": None,
                "last_title": "",
            },
        }

    def _save_state(self, state: Dict[str, Any]) -> None:
        self.state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def status(self) -> Dict[str, Any]:
        cfg = self._gitea_cfg()
        st = self.load_state()
        return {
            "gitea": {
                "api_url": cfg["api_url"],
                "owner": cfg["owner"],
                "token_configured": bool(cfg["token"]),
                "last_sync_at": st.get("gitea", {}).get("last_sync_at"),
                "last_status": st.get("gitea", {}).get("last_status", "never_run"),
                "last_queued": st.get("gitea", {}).get("last_queued", 0),
                "tracked_repo_count": len(st.get("gitea", {}).get("tracked_repos", {})),
            },
            "clip": st.get("clip", {"total_clips": 0, "last_clip_at": None, "last_title": ""}),
        }

    def _queue_inbox_item(
        self,
        harness: str,
        session_id: str,
        workspace: str,
        user_input: str,
        assistant_output: str,
        metadata: Dict[str, Any],
    ) -> str:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        item_id = f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        payload = {
            "id": item_id,
            "received_at": now,
            "harness": harness,
            "session_id": session_id,
            "workspace": workspace,
            "transcript_path": "",
            "user_input": redact_text(user_input[:6000]),
            "assistant_output": redact_text(assistant_output[:8000]),
            "metadata": metadata,
        }
        out_file = self.pending_dir / f"{item_id}.json"
        out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return item_id

    def _fetch_public_url(self, url: str) -> Tuple[str, str]:
        """Fetch an external URL safely with per-hop SSRF validation and a strict 2MB response cap."""
        current_url = validate_public_url(url)
        headers = {"User-Agent": "Mozilla/5.0 (compatible; DreamWiki/2.5)"}

        with httpx.Client(timeout=15.0, follow_redirects=False, headers=headers) as client:
            for _ in range(MAX_CLIP_REDIRECTS + 1):
                with client.stream("GET", current_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location", "").strip()
                        if not loc:
                            raise ValueError("Redirect response missing Location header.")
                        next_url = urllib.parse.urljoin(current_url, loc)
                        current_url = validate_public_url(next_url)
                        continue

                    if resp.status_code >= 400:
                        raise RuntimeError(f"HTTP {resp.status_code}")

                    cl_header = resp.headers.get("content-length")
                    if cl_header:
                        try:
                            if int(cl_header) > MAX_CLIP_BYTES:
                                raise ValueError(f"Response Content-Length exceeds {MAX_CLIP_BYTES} bytes limit.")
                        except ValueError as e:
                            if "exceeds" in str(e):
                                raise

                    buf = bytearray()
                    for chunk in resp.iter_bytes(chunk_size=16384):
                        buf.extend(chunk)
                        if len(buf) > MAX_CLIP_BYTES:
                            raise ValueError(f"Response body exceeds {MAX_CLIP_BYTES} bytes (2MB) limit.")

                    ct = (resp.headers.get("content-type") or "").lower()
                    encoding = resp.encoding or "utf-8"
                    text = bytes(buf).decode(encoding, errors="replace")
                    return ct, text

            raise SSRFBlockedError(f"Too many redirects (>{MAX_CLIP_REDIRECTS}).")

    def sync_gitea(self, force: bool = False, dry_run: bool = False, max_repos: int = 20) -> Dict[str, Any]:
        cfg = self._gitea_cfg()
        if not cfg["api_url"]:
            return {"ok": False, "error": "GITEA_API_URL is not configured in .env"}
        headers: Dict[str, str] = {"Accept": "application/json"}
        if cfg["token"]:
            headers["Authorization"] = f"token {cfg['token']}"

        st = self.load_state()
        tracked: Dict[str, str] = st.setdefault("gitea", {}).setdefault("tracked_repos", {})

        list_url = (
            f"{cfg['api_url']}/api/v1/user/repos?limit=50"
            if cfg["token"]
            else f"{cfg['api_url']}/api/v1/users/{cfg['owner']}/repos?limit=50"
        )

        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(list_url, headers=headers)
                if resp.status_code >= 400:
                    raise RuntimeError(f"Gitea HTTP {resp.status_code}: {resp.text[:240]}")
                repos = resp.json()
                if not isinstance(repos, list):
                    raise RuntimeError("Unexpected Gitea repos response")

                repos.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
                changed: List[Dict[str, Any]] = []
                queued_ids: List[str] = []

                for r in repos[:max_repos]:
                    name = str(r.get("name") or "")
                    full_name = str(r.get("full_name") or f"{cfg['owner']}/{name}")
                    if not name or name.lower() in cfg["ignore_repos"] or r.get("archived"):
                        continue
                    updated_at = str(r.get("updated_at") or "")
                    prev_sig = tracked.get(full_name)
                    if not force and prev_sig == updated_at:
                        continue

                    commits_lines: List[str] = []
                    try:
                        cr = client.get(f"{cfg['api_url']}/api/v1/repos/{full_name}/commits?limit=5", headers=headers)
                        if cr.status_code == 200 and isinstance(cr.json(), list):
                            for c in cr.json()[:5]:
                                sha = str(c.get("sha") or "")[:7]
                                msg = str((c.get("commit") or {}).get("message") or "").splitlines()[0][:120]
                                dt_s = str((c.get("commit") or {}).get("committer", {}).get("date") or "")[:10]
                                commits_lines.append(f"- [{dt_s}] `{sha}` {msg}")
                    except Exception:
                        pass

                    readme_excerpt = ""
                    try:
                        rr = client.get(f"{cfg['api_url']}/api/v1/repos/{full_name}/contents/README.md", headers=headers)
                        if rr.status_code == 200:
                            b64_content = (rr.json() or {}).get("content") or ""
                            if b64_content:
                                readme_excerpt = base64.b64decode(b64_content).decode("utf-8", errors="replace")[:2600]
                    except Exception:
                        pass

                    desc = str(r.get("description") or "").strip()
                    lang = str(r.get("language") or "").strip()
                    summary_body = (
                        f"Repository: `{full_name}` (lang={lang or 'unknown'}, private={bool(r.get('private'))}, updated={updated_at[:10]})\n"
                        f"Description: {desc or '(none)'}\n\n"
                        f"Recent commits:\n" + ("\n".join(commits_lines) or "- (no commits)") + "\n\n"
                        + (f"README excerpt:\n{readme_excerpt}" if readme_excerpt else "")
                    )
                    changed.append({"repo": full_name, "updated_at": updated_at, "commits": len(commits_lines)})

                    if not dry_run:
                        iid = self._queue_inbox_item(
                            harness="connector:gitea",
                            session_id=f"gitea-{name.lower()}",
                            workspace=full_name,
                            user_input=f"[Gitea Repo Sync] {full_name} updated at {updated_at[:10]}: {desc}",
                            assistant_output=summary_body,
                            metadata={"source": "gitea", "repo": full_name, "updated_at": updated_at},
                        )
                        queued_ids.append(iid)
                        tracked[full_name] = updated_at

                if not dry_run:
                    st["gitea"]["last_sync_at"] = datetime.datetime.now().isoformat(timespec="seconds")
                    st["gitea"]["last_status"] = "ok"
                    st["gitea"]["last_queued"] = len(queued_ids)
                    self._save_state(st)

                return {
                    "ok": True,
                    "dry_run": dry_run,
                    "scanned_repos": len(repos),
                    "changed_repos": changed,
                    "queued_count": len(queued_ids),
                    "queued_ids": queued_ids,
                }
        except Exception as e:
            if not dry_run:
                st["gitea"]["last_sync_at"] = datetime.datetime.now().isoformat(timespec="seconds")
                st["gitea"]["last_status"] = f"error: {str(e)[:120]}"
                self._save_state(st)
            return {"ok": False, "error": str(e)}

    def ingest_clip(
        self,
        title: str = "",
        url: str = "",
        text: str = "",
        note: str = "",
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        clean_url = (url or "").strip()
        clean_title = (title or "").strip()
        clean_text = (text or "").strip()
        clean_note = (note or "").strip()
        fetched_from_url = False

        if not clean_text and not clean_note and not clean_url:
            return {"ok": False, "error": "Provide at least url, text, or note."}

        if clean_url:
            # Always enforce SSRF safety policy on supplied URLs before any fetch or staging
            validate_public_url(clean_url)

        if clean_url and not clean_text:
            try:
                ct, raw_body = self._fetch_public_url(clean_url)
                if "html" in ct:
                    auto_title, auto_body = extract_readable_html(raw_body)
                    if not clean_title and auto_title:
                        clean_title = auto_title
                    clean_text = auto_body[:6000]
                else:
                    clean_text = raw_body[:6000]
                fetched_from_url = True
            except SSRFBlockedError:
                raise
            except ValueError as e:
                if "exceeds" in str(e).lower():
                    raise
                clean_text = f"(URL fetch failed: {e})"
            except Exception as e:
                clean_text = f"(URL fetch failed: {e})"

        if not clean_title:
            clean_title = clean_url or (clean_text[:48] + "..." if len(clean_text) > 48 else clean_text) or "Quick Clip"

        tags_list = [str(t).strip() for t in (tags or []) if str(t).strip()][:8]
        safe_text = redact_text(clean_text[:8000])
        safe_note = redact_text(clean_note[:3000])
        safe_title = redact_text(clean_title[:200])

        q_item = self.quarantine.add_clip(
            title=safe_title,
            url=clean_url,
            text=safe_text,
            note=safe_note,
            tags=tags_list,
            fetched_from_url=fetched_from_url,
        )

        st = self.load_state()
        clip_st = st.setdefault("clip", {"total_clips": 0, "last_clip_at": None, "last_title": ""})
        clip_st["total_clips"] = int(clip_st.get("total_clips", 0)) + 1
        clip_st["last_clip_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        clip_st["last_title"] = safe_title[:80]
        self._save_state(st)

        return {
            "ok": True,
            "quarantined": True,
            "quarantine_id": q_item["id"],
            "queued_id": q_item["id"],
            "title": safe_title,
            "fetched_from_url": fetched_from_url,
            "chars": len(safe_text),
            "risk_level": q_item["risk_level"],
            "risk_flags": q_item["risk_flags"],
        }
