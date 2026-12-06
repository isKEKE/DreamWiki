"""Derived hybrid search index for Personal Memory Hub.

Combines bilingual SQLite FTS5 (ASCII words + CJK bi/tri-grams),
section-chunked multilingual ONNX embeddings (via fastembed),
1-hop [[wikilink]] graph diffusion, and a low-noise Quiet Gate.
All index artifacts are disposable and can be rebuilt from the Markdown Git repo.
"""

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
ASCII_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*")
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

QUIET_EXACT = {
    "ok", "okay", "yes", "no", "y", "n", "hi", "hello", "thanks", "thx", "continue",
    "done", "sure", "go", "start",
    "\u597d\u7684", "\u597d", "\u55ef", "\u7ee7\u7eed", "\u884c", "\u53ef\u4ee5",
    "\u8c22\u8c22", "\u6536\u5230", "\u6ca1\u95ee\u9898", "\u77e5\u9053\u4e86",
    "\u5f00\u59cb", "\u5f00\u59cb\u5427",
}
NOISE_PATTERNS = [
    re.compile(r"^\s*(Traceback \(most recent call last\)|Error:|Exception:|at\s+\S+\(|\.\/|\$\s)", re.IGNORECASE),
    re.compile(r"^\s*(git|docker|ls|cd|cat|grep|rg|npm|pip|python|pytest|ssh|curl)\b", re.IGNORECASE),
]

REDACT_PATTERNS = [
    (re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|token)\s+)[^\s\"',;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:api[_-]?key|token|secret|password|passwd|cookie)\s*[:=]\s*['\"]?)[^\s\"',;]{6,}"), r"\1[REDACTED]"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,})\b"), "[REDACTED_KEY]"),
    (re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+ PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
]


def redact_text(text: str) -> str:
    """Strip common credential patterns before writing to inbox, wiki, or Git."""
    out = text
    for pat, repl in REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def tokenize_bilingual(text: str) -> str:
    """Emit lowercase ASCII tokens plus CJK 2-grams/3-grams for SQLite FTS5."""
    if not text:
        return ""
    tokens: List[str] = []
    for m in ASCII_TOKEN_RE.finditer(text.lower()):
        w = m.group(0).strip("._:/-")
        if w:
            tokens.append(w)
            if "-" in w:
                tokens.extend(p for p in w.split("-") if len(p) >= 2)
    for m in CJK_RUN_RE.finditer(text):
        run = m.group(0)
        n = len(run)
        if n == 1:
            tokens.append(run)
        else:
            for i in range(n - 1):
                tokens.append(run[i : i + 2])
            for i in range(n - 2):
                tokens.append(run[i : i + 3])
    return " ".join(tokens)


def should_skip_recall(query: str) -> Tuple[bool, str]:
    """Quiet Gate: suppress unnecessary memory lookups for chitchat, commands, or stack traces."""
    q = (query or "").strip()
    if len(q) < 4:
        return True, "query_too_short"
    if q.lower() in QUIET_EXACT:
        return True, "chitchat"
    lines = q.splitlines()
    if len(lines) > 12 and sum(1 for ln in lines if "Traceback" in ln or "Error" in ln or "    at " in ln) >= 2:
        return True, "stacktrace_noise"
    if len(lines) == 1 and len(q) < 60:
        for pat in NOISE_PATTERNS:
            if pat.search(q):
                return True, "command_or_error_line"
    return False, ""


def parse_markdown_card(rel_path: str, raw_text: str) -> Dict[str, Any]:
    """Parse YAML frontmatter, wikilinks, and compact summary snippet from a wiki Markdown card."""
    meta: Dict[str, Any] = {}
    body = raw_text
    m = FRONTMATTER_RE.match(raw_text)
    if m:
        try:
            parsed = yaml.safe_load(m.group(1))
            if isinstance(parsed, dict):
                meta = parsed
        except Exception:
            meta = {}
        body = raw_text[m.end() :]

    slug = Path(rel_path).stem.lower()
    title = str(meta.get("title") or "").strip()
    if not title:
        for ln in body.splitlines():
            s = ln.strip()
            if s.startswith("# "):
                title = s[2:].strip()
                break
    if not title:
        title = slug

    raw_tags = meta.get("tags") or []
    if isinstance(raw_tags, str):
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    elif isinstance(raw_tags, list):
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    else:
        tags = []

    links = set()
    for link_match in WIKILINK_RE.finditer(raw_text):
        target = link_match.group(1).strip().lower()
        if target and target != slug:
            links.add(Path(target).stem)

    summary_lines: List[str] = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith("# "):
            continue
        summary_lines.append(s)
        if sum(len(x) for x in summary_lines) >= 320:
            break
    snippet = " ".join(summary_lines)[:340]

    return {
        "slug": slug,
        "path": rel_path.replace("\\", "/"),
        "title": title,
        "status": str(meta.get("status") or "active").lower(),
        "scope": str(meta.get("scope") or "global").lower(),
        "updated": str(meta.get("updated") or ""),
        "valid_from": str(meta.get("valid_from") or ""),
        "superseded_by": str(meta.get("superseded_by") or "") if meta.get("superseded_by") else "",
        "tags": tags,
        "links": sorted(links),
        "snippet": snippet,
        "body": body.strip(),
        "raw": raw_text,
    }


class MemoryIndex:
    def __init__(self, repo_dir: Path, index_dir: Path, models_dir: Path, embed_model: str):
        self.repo_dir = repo_dir
        self.index_dir = index_dir
        self.models_dir = models_dir
        self.embed_model_name = embed_model
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.index_dir / "memory.sqlite3"
        self.lock = threading.RLock()

        self.docs: Dict[str, Dict[str, Any]] = {}
        self.backlinks: Dict[str, List[str]] = {}
        self.embedder = None
        self.embed_status = "initializing"
        self.embed_error = ""
        self.embeddings: Dict[str, List[np.ndarray]] = {}
        self.l0_cache: Tuple[float, str] = (0.0, "")

        self._init_db()
        self.rebuild(with_embeddings=False)

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS docs (
                    slug TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    updated TEXT,
                    superseded_by TEXT,
                    tags_json TEXT,
                    links_json TEXT,
                    snippet TEXT,
                    body TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                    slug UNINDEXED,
                    title_tok,
                    tags_tok,
                    body_tok,
                    tokenize = 'unicode61'
                )
                """
            )
            conn.commit()

    def load_embedder_async(self) -> None:
        """Load ONNX embedding model in background; degrade cleanly to FTS5 if unavailable."""
        def _worker():
            try:
                self.embed_status = "loading"
                from fastembed import TextEmbedding

                model = TextEmbedding(
                    model_name=self.embed_model_name,
                    cache_dir=str(self.models_dir),
                )
                list(model.embed(["warmup"]))
                with self.lock:
                    self.embedder = model
                    self.embed_status = "ready"
                    self.embed_error = ""
                    self._compute_all_embeddings_locked()
            except Exception as e:
                with self.lock:
                    self.embed_status = "degraded_fts_only"
                    self.embed_error = str(e)

        t = threading.Thread(target=_worker, daemon=True, name="embedder-loader")
        t.start()

    def _compute_all_embeddings_locked(self) -> None:
        if not self.embedder or not self.docs:
            return
        chunk_owner: List[str] = []
        passages: List[str] = []
        for s, d in self.docs.items():
            tags_s = ", ".join(d["tags"])
            sections = [sec.strip() for sec in re.split(r"\n(?=##\s+)", d["body"]) if sec.strip()]
            if not sections:
                sections = [d["body"][:800]]
            passages.append(f"{d['title']}\ntags: {tags_s}\n{d['snippet']}")
            chunk_owner.append(s)
            for sec in sections[:8]:
                passages.append(f"{d['title']} - {sec[:700]}")
                chunk_owner.append(s)

        vecs = list(self.embedder.embed(passages))
        new_map: Dict[str, List[np.ndarray]] = {s: [] for s in self.docs}
        for s, v in zip(chunk_owner, vecs):
            arr = np.asarray(v, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
            new_map[s].append(arr)
        self.embeddings = new_map

    def get_l0_index(self) -> str:
        p = self.repo_dir / "index.md"
        if not p.exists():
            return ""
        mtime = p.stat().st_mtime
        if self.l0_cache[0] == mtime and self.l0_cache[1]:
            return self.l0_cache[1]
        content = p.read_text(encoding="utf-8")
        self.l0_cache = (mtime, content)
        return content

    def rebuild(self, with_embeddings: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        new_docs: Dict[str, Dict[str, Any]] = {}
        scan_roots = [self.repo_dir / "wiki", self.repo_dir / "episodes"]
        for root in scan_roots:
            if not root.exists():
                continue
            for md in sorted(root.rglob("*.md")):
                rel = md.relative_to(self.repo_dir).as_posix()
                raw = md.read_text(encoding="utf-8")
                card = parse_markdown_card(rel, raw)
                new_docs[card["slug"]] = card

        backlinks: Dict[str, List[str]] = {s: [] for s in new_docs}
        for s, d in new_docs.items():
            for tgt in d["links"]:
                if tgt in backlinks and s not in backlinks[tgt]:
                    backlinks[tgt].append(s)

        with self.lock:
            self.docs = new_docs
            self.backlinks = backlinks
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM docs")
                conn.execute("DELETE FROM docs_fts")
                for s, d in new_docs.items():
                    conn.execute(
                        "INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            s,
                            d["path"],
                            d["title"],
                            d["status"],
                            d["scope"],
                            d["updated"],
                            d["superseded_by"],
                            json.dumps(d["tags"], ensure_ascii=False),
                            json.dumps(d["links"], ensure_ascii=False),
                            d["snippet"],
                            d["body"],
                        ),
                    )
                    conn.execute(
                        "INSERT INTO docs_fts (slug, title_tok, tags_tok, body_tok) VALUES (?, ?, ?, ?)",
                        (
                            s,
                            tokenize_bilingual(d["title"] + " " + s.replace("-", " ")),
                            tokenize_bilingual(" ".join(d["tags"])),
                            tokenize_bilingual(d["body"]),
                        ),
                    )
                conn.commit()
            if with_embeddings and self.embedder is not None:
                self._compute_all_embeddings_locked()

        return {
            "doc_count": len(new_docs),
            "embed_status": self.embed_status,
            "rebuild_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _fts_search_locked(self, query: str, limit: int = 12) -> Dict[str, float]:
        toks = tokenize_bilingual(query).split()
        uniq = list(dict.fromkeys(toks))[:40]
        if not uniq:
            return {}
        fts_query = " OR ".join(f'"{t}"' for t in uniq)
        scores: Dict[str, float] = {}
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT slug, bm25(docs_fts, 4.0, 2.5, 1.0) AS rank FROM docs_fts WHERE docs_fts MATCH ? ORDER BY rank LIMIT ?",
                    (fts_query, limit),
                ).fetchall()
            if rows:
                mags = [abs(float(r[1])) for r in rows]
                max_mag = max(mags) if mags else 1.0
                for (slug, _), mag in zip(rows, mags):
                    scores[slug] = min(1.0, (mag / (max_mag + 0.5)) * 0.95 + 0.05)
        except Exception:
            pass
        return scores

    def _vec_search_locked(self, query: str) -> Dict[str, float]:
        if not self.embedder or not self.embeddings:
            return {}
        qvec = np.asarray(next(self.embedder.embed([query])), dtype=np.float32)
        norm = float(np.linalg.norm(qvec))
        if norm > 0:
            qvec = qvec / norm
        return {
            slug: max((float(np.dot(qvec, cvec)) for cvec in cvecs), default=0.0)
            for slug, cvecs in self.embeddings.items()
        }

    def recall(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.52,
        include_archived: bool = False,
        force: bool = False,
        scope_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not force:
            skip, reason = should_skip_recall(query)
            if skip:
                return {
                    "skipped": True,
                    "skip_reason": reason,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "embed_status": self.embed_status,
                    "items": [],
                    "formatted_hint": "",
                }

        with self.lock:
            fts_scores = self._fts_search_locked(query, limit=15)
            vec_scores = self._vec_search_locked(query)
            has_vec = bool(vec_scores)

            combined: Dict[str, float] = {}
            reasons: Dict[str, List[str]] = {}

            for slug, doc in self.docs.items():
                if not include_archived and (doc["status"] == "abandoned" or doc["superseded_by"]):
                    continue
                if scope_filter and doc["scope"] != scope_filter and doc["scope"] != "global":
                    continue

                f_s = fts_scores.get(slug, 0.0)
                v_raw = vec_scores.get(slug, 0.0)
                v_s = max(0.0, min(1.0, (v_raw - 0.30) / 0.45)) if has_vec else 0.0

                if has_vec:
                    if f_s > 0 and v_s > 0:
                        score = 0.62 * v_s + 0.38 * f_s + 0.08
                    elif v_s > 0:
                        score = 0.90 * v_s
                    else:
                        score = 0.55 * f_s
                else:
                    score = f_s

                r = []
                if f_s > 0.15:
                    r.append(f"keyword({f_s:.2f})")
                if v_s > 0.15:
                    r.append(f"semantic({v_raw:.2f})")
                if score > 0:
                    combined[slug] = min(1.0, score)
                    reasons[slug] = r

            seeds = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:2]
            for seed_slug, seed_score in seeds:
                if seed_score < max(min_score, 0.55):
                    continue
                neighbors = set(self.docs[seed_slug]["links"]) | set(self.backlinks.get(seed_slug, []))
                for nb in neighbors:
                    if nb not in self.docs or nb == seed_slug:
                        continue
                    nb_doc = self.docs[nb]
                    if not include_archived and (nb_doc["status"] == "abandoned" or nb_doc["superseded_by"]):
                        continue
                    boost = seed_score * 0.50
                    if boost > combined.get(nb, 0.0):
                        combined[nb] = min(0.92, max(combined.get(nb, 0.0), boost))
                        reasons.setdefault(nb, []).append(f"1-hop([[{seed_slug}]])")
                    elif nb in combined:
                        combined[nb] = min(1.0, combined[nb] + 0.06)
                        if f"1-hop([[{seed_slug}]])" not in reasons.get(nb, []):
                            reasons.setdefault(nb, []).append(f"1-hop([[{seed_slug}]])")

            ranked = [
                (slug, score)
                for slug, score in sorted(combined.items(), key=lambda x: x[1], reverse=True)
                if score >= min_score
            ][:top_k]

            items = []
            for slug, score in ranked:
                d = self.docs[slug]
                items.append(
                    {
                        "slug": slug,
                        "path": d["path"],
                        "title": d["title"],
                        "status": d["status"],
                        "scope": d["scope"],
                        "updated": d["updated"],
                        "score": round(score, 3),
                        "reasons": reasons.get(slug, []),
                        "related": d["links"],
                        "snippet": d["snippet"],
                    }
                )

        formatted = ""
        if items:
            lines = [
                "[Personal Memory Recall · Soft Hints]",
                "Relevant context from the user's local personal memory wiki. "
                "Weave these in naturally ONLY when they genuinely aid explanation, analogy, or continuity; "
                "ignore them completely for unrelated debugging or routine tasks:",
            ]
            for it in items:
                rel_str = f" | links: {', '.join('[[' + x + ']]' for x in it['related'][:4])}" if it["related"] else ""
                lines.append(
                    f"- **{it['title']}** (`{it['path']}`, {it['status']}, score={it['score']}{rel_str}): {it['snippet']}"
                )
            formatted = "\n".join(lines)

        return {
            "skipped": False,
            "skip_reason": "",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "embed_status": self.embed_status,
            "items": items,
            "formatted_hint": formatted,
        }

    def get_card(self, slug_or_path: str) -> Optional[Dict[str, Any]]:
        key = slug_or_path.strip().strip("[]").replace("\\", "/")
        with self.lock:
            if key.lower() in self.docs:
                d = self.docs[key.lower()]
            else:
                stem = Path(key).stem.lower()
                d = self.docs.get(stem)
                if not d:
                    for doc in self.docs.values():
                        if doc["path"] == key:
                            d = doc
                            break
            if not d:
                return None
            return {
                **d,
                "backlinks": self.backlinks.get(d["slug"], []),
            }

    def get_graph(self, slug: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if slug:
                key = Path(slug.strip().strip("[]")).stem.lower()
                d = self.docs.get(key)
                if not d:
                    return {"error": f"card not found: {slug}"}
                return {
                    "slug": key,
                    "title": d["title"],
                    "status": d["status"],
                    "scope": d["scope"],
                    "outbound": [
                        {"slug": x, "title": self.docs[x]["title"], "status": self.docs[x]["status"]}
                        for x in d["links"]
                        if x in self.docs
                    ],
                    "inbound": [
                        {"slug": x, "title": self.docs[x]["title"], "status": self.docs[x]["status"]}
                        for x in self.backlinks.get(key, [])
                        if x in self.docs
                    ],
                }
            return {
                "nodes": [
                    {
                        "slug": s,
                        "title": d["title"],
                        "path": d["path"],
                        "status": d["status"],
                        "scope": d["scope"],
                        "links": d["links"],
                    }
                    for s, d in sorted(self.docs.items())
                ]
            }
