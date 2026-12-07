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
CODE_SPAN_RE = re.compile(r"`[^`]+`")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
ASCII_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*")
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

# 7 Action-Oriented Micro-Ontology Predicates
PREDICATES: Dict[str, Dict[str, Any]] = {
    "depends_on": {"label": "Depends On", "weight": 1.00, "color": "#f59e0b"},
    "implements": {"label": "Implements", "weight": 1.00, "color": "#10b981"},
    "governs": {"label": "Governs", "weight": 0.95, "color": "#06b6d4"},
    "evolves_from": {"label": "Evolves From", "weight": 0.95, "color": "#818cf8"},
    "supersedes": {"label": "Supersedes", "weight": 0.85, "color": "#f43f5e"},
    "inspires": {"label": "Inspires", "weight": 0.80, "color": "#ec4899"},
    "relates_to": {"label": "Relates To", "weight": 0.55, "color": "#64748b"},
}

QUIET_EXACT = {
    "ok", "okay", "yes", "no", "y", "n", "hi", "hello", "thanks", "thx", "continue",
    "好的", "好", "嗯", "继续", "行", "可以", "谢谢", "收到", "没问题", "知道了", "开始", "开始吧",
}
NOISE_PATTERNS = [
    re.compile(r"^\s*(Traceback \(most recent call last\)|Error:|Exception:|at\s+\S+\(|\.\/|\$\s)", re.IGNORECASE),
    re.compile(r"^\s*(git|docker|ls|cd|cat|grep|rg|npm|pip|python|pytest|ssh|curl)\b", re.IGNORECASE),
]

REDACT_PATTERNS = [
    (re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|token|basic)\s+)[^\s\"',;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:api[_-]?key|token|secret|password|passwd|cookie)\s*[:=]\s*['\"]?)[^\s\"',;]{6,}"), r"\1[REDACTED]"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,})\b"), "[REDACTED_KEY]"),
    (re.compile(r"\b(?:vless|vmess|trojan|ss|ssr)://[^\s\"'<>]+", re.I), "[REDACTED_PROXY_URI]"),
    (re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+ PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
]


def redact_text(text: str) -> str:
    out = text
    for pat, repl in REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def tokenize_bilingual(text: str) -> str:
    """Emit lowercase ASCII words plus CJK 2-grams/3-grams so FTS5 works cleanly on Chinese + English."""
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


def _infer_category(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/")
    if len(parts) >= 2 and parts[0] == "wiki":
        return parts[1].lower()
    if parts and parts[0] == "episodes":
        return "episodes"
    return "other"


def _parse_typed_relations(meta: Dict[str, Any], slug: str, plain_links: set) -> List[Dict[str, str]]:
    """Parse optional YAML `relations:` into typed directed edges and backfill plain wikilinks as `relates_to`."""
    typed_map: Dict[str, str] = {}
    raw_rels = meta.get("relations") or []
    if isinstance(raw_rels, list):
        for item in raw_rels:
            to_slug = ""
            pred = "relates_to"
            if isinstance(item, dict):
                to_slug = str(item.get("to") or item.get("target") or "").strip().strip("[]").lower()
                pred = str(item.get("type") or item.get("predicate") or "relates_to").strip().lower()
            elif isinstance(item, str) and ":" in item:
                p_part, t_part = item.split(":", 1)
                pred = p_part.strip().lower()
                to_slug = t_part.strip().strip("[]").lower()
            to_slug = Path(to_slug).stem if to_slug else ""
            if not to_slug or to_slug == slug:
                continue
            if pred not in PREDICATES:
                pred = "relates_to"
            typed_map[to_slug] = pred

    # Auto-link superseded_by if set
    sup = str(meta.get("superseded_by") or "").strip().strip("[]").lower()
    if sup:
        sup_stem = Path(sup).stem
        if sup_stem and sup_stem != slug and sup_stem not in typed_map:
            typed_map[sup_stem] = "supersedes"

    # Backfill any plain [[wikilink]] not already typed
    for tgt in sorted(plain_links):
        if tgt not in typed_map and tgt != slug:
            typed_map[tgt] = "relates_to"

    return [{"to": tgt, "type": pred} for tgt, pred in sorted(typed_map.items())]


def parse_markdown_card(rel_path: str, raw_text: str) -> Dict[str, Any]:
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
    category = _infer_category(rel_path)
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

    # Ignore inline code spans like `[[wikilink]]` when extracting real links
    clean_for_links = CODE_SPAN_RE.sub("", raw_text)
    links = set()
    for link_match in WIKILINK_RE.finditer(clean_for_links):
        target = link_match.group(1).strip().lower()
        if target and target != slug:
            links.add(Path(target).stem)

    relations = _parse_typed_relations(meta, slug, links)
    all_targets = sorted({r["to"] for r in relations} | links)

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
        "category": category,
        "title": title,
        "status": str(meta.get("status") or "active").lower(),
        "scope": str(meta.get("scope") or "global").lower(),
        "updated": str(meta.get("updated") or ""),
        "valid_from": str(meta.get("valid_from") or ""),
        "superseded_by": str(meta.get("superseded_by") or "") if meta.get("superseded_by") else "",
        "tags": tags,
        "links": all_targets,
        "relations": relations,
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
        self.outbound_edges: Dict[str, List[Dict[str, Any]]] = {}
        self.inbound_edges: Dict[str, List[Dict[str, Any]]] = {}
        self.all_edges: List[Dict[str, Any]] = []

        # Numpy PPR structures
        self.slug_order: List[str] = []
        self.slug_to_idx: Dict[str, int] = {}
        self.ppr_matrix: Optional[np.ndarray] = None
        self.global_pagerank: Dict[str, float] = {}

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
        def _worker():
            try:
                self.embed_status = "loading"
                from fastembed import TextEmbedding

                os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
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

    def _build_graph_locked(self) -> None:
        """Build typed edge maps, weighted transition matrix P, and global PageRank."""
        slugs = sorted(self.docs.keys())
        n = len(slugs)
        idx_map = {s: i for i, s in enumerate(slugs)}
        outbound: Dict[str, List[Dict[str, Any]]] = {s: [] for s in slugs}
        inbound: Dict[str, List[Dict[str, Any]]] = {s: [] for s in slugs}
        backlinks: Dict[str, List[str]] = {s: [] for s in slugs}
        edges: List[Dict[str, Any]] = []

        adj = np.zeros((n, n), dtype=np.float32)

        for s in slugs:
            d = self.docs[s]
            u = idx_map[s]
            seen_targets = set()
            for rel in d.get("relations", []):
                tgt = rel["to"]
                pred = rel["type"]
                if tgt not in idx_map or tgt == s or tgt in seen_targets:
                    continue
                seen_targets.add(tgt)
                w = float(PREDICATES.get(pred, PREDICATES["relates_to"])["weight"])
                v = idx_map[tgt]

                outbound[s].append({"to": tgt, "type": pred, "weight": w})
                inbound[tgt].append({"from": s, "type": pred, "weight": w})
                if s not in backlinks[tgt]:
                    backlinks[tgt].append(s)
                edges.append({"source": s, "target": tgt, "type": pred, "weight": w})

                # Forward direction carries full predicate weight; reverse gets 0.48x for bidirectional recall
                adj[u, v] += w
                adj[v, u] += 0.48 * w

        # Row-normalize transition matrix P
        if n > 0:
            row_sums = adj.sum(axis=1, keepdims=True)
            P = np.divide(adj, row_sums, out=np.zeros_like(adj), where=row_sums > 0)
            # Compute stationary global PageRank (authority metric for node sizing)
            uniform = np.full(n, 1.0 / n, dtype=np.float32)
            pr = uniform.copy()
            for _ in range(25):
                pr = 0.15 * uniform + 0.85 * (pr @ P)
            pr_max = float(pr.max()) if pr.size else 1.0
            global_pr = {slugs[i]: round(float(pr[i] / (pr_max or 1.0)), 4) for i in range(n)}
        else:
            P = np.zeros((0, 0), dtype=np.float32)
            global_pr = {}

        self.slug_order = slugs
        self.slug_to_idx = idx_map
        self.outbound_edges = outbound
        self.inbound_edges = inbound
        self.backlinks = backlinks
        self.all_edges = edges
        self.ppr_matrix = P
        self.global_pagerank = global_pr

    def _run_ppr_locked(
        self,
        seed_weights: Dict[str, float],
        alpha: float = 0.45,
        iters: int = 20,
    ) -> Dict[str, float]:
        """Run weighted Personalized PageRank in pure numpy (<0.3 ms for 50-500 nodes)."""
        n = len(self.slug_order)
        if n == 0 or self.ppr_matrix is None or not seed_weights:
            return {}
        v = np.zeros(n, dtype=np.float32)
        for s, w in seed_weights.items():
            idx = self.slug_to_idx.get(s)
            if idx is not None and w > 0:
                v[idx] = float(w)
        total = float(v.sum())
        if total <= 0:
            return {}
        v /= total
        r = v.copy()
        P = self.ppr_matrix
        one_minus_a = 1.0 - alpha
        for _ in range(iters):
            r = one_minus_a * v + alpha * (r @ P)
        return {self.slug_order[i]: float(r[i]) for i in range(n) if r[i] > 1e-5}

    def _explain_ppr_path_locked(self, target: str, seed_slugs: List[str]) -> Tuple[int, str, List[Dict[str, Any]]]:
        """Find best 1-hop or 2-hop typed path from any seed to target for transparent explanation & UI particles."""
        seed_set = set(seed_slugs)
        # Check 1-hop direct (seed -> target or target -> seed)
        best_1hop = None
        for e in self.inbound_edges.get(target, []):
            if e["from"] in seed_set:
                cand = (e["weight"], e["from"], target, e["type"], f"ppr-1hop([[{e['from']}]] -{e['type']}→)")
                if not best_1hop or cand[0] > best_1hop[0]:
                    best_1hop = cand
        for e in self.outbound_edges.get(target, []):
            if e["to"] in seed_set:
                cand = (e["weight"] * 0.8, target, e["to"], e["type"], f"ppr-1hop(-{e['type']}→ [[{e['to']}]])")
                if not best_1hop or cand[0] > best_1hop[0]:
                    best_1hop = cand
        if best_1hop:
            w, src, dst, pred, label = best_1hop
            return 1, label, [{"source": src, "target": dst, "type": pred, "hop": 1, "weight": round(w, 3)}]

        # Check 2-hop (seed <-> mid <-> target)
        best_2hop = None
        for sd in seed_slugs[:3]:
            sd_neighbors: List[Tuple[str, Dict[str, Any]]] = []
            for e in self.outbound_edges.get(sd, []):
                sd_neighbors.append((e["to"], {"source": sd, "target": e["to"], "type": e["type"], "hop": 1, "weight": e["weight"]}))
            for e in self.inbound_edges.get(sd, []):
                sd_neighbors.append((e["from"], {"source": e["from"], "target": sd, "type": e["type"], "hop": 1, "weight": e["weight"] * 0.7}))
            for mid, edge1 in sd_neighbors:
                if mid == target or mid in seed_set:
                    continue
                for e2 in self.outbound_edges.get(mid, []):
                    if e2["to"] == target:
                        score = edge1["weight"] * e2["weight"]
                        if not best_2hop or score > best_2hop[0]:
                            edge2 = {"source": mid, "target": target, "type": e2["type"], "hop": 2, "weight": e2["weight"]}
                            best_2hop = (score, f"ppr-2hop([[{sd}]]→[[{mid}]] -{e2['type']}→)", [edge1, edge2])
                for e2 in self.inbound_edges.get(mid, []):
                    if e2["from"] == target:
                        score = edge1["weight"] * e2["weight"] * 0.7
                        if not best_2hop or score > best_2hop[0]:
                            edge2 = {"source": target, "target": mid, "type": e2["type"], "hop": 2, "weight": e2["weight"]}
                            best_2hop = (score, f"ppr-2hop([[{sd}]]→[[{mid}]] ←{e2['type']}-)", [edge1, edge2])
        if best_2hop:
            return 2, best_2hop[1], best_2hop[2]
        return 3, "ppr-multi-hop", []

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

        with self.lock:
            self.docs = new_docs
            self._build_graph_locked()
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
            "edge_count": len(self.all_edges),
            "embed_status": self.embed_status,
            "rebuild_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _fts_search_locked(self, query: str, limit: int = 15) -> Dict[str, float]:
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
        top_k: int = 5,
        min_score: float = 0.42,
        include_archived: bool = False,
        force: bool = False,
        scope_filter: Optional[str] = None,
        use_ppr: bool = True,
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
                    "graph_trace": {"seeds": [], "ppr_heat": {}, "active_edges": [], "ppr_ms": 0.0},
                }

        with self.lock:
            fts_scores = self._fts_search_locked(query, limit=18)
            vec_scores = self._vec_search_locked(query)
            has_vec = bool(vec_scores)

            direct_scores: Dict[str, float] = {}
            combined: Dict[str, float] = {}
            reasons: Dict[str, List[str]] = {}
            hop_map: Dict[str, int] = {}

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
                    val = min(1.0, score)
                    direct_scores[slug] = val
                    combined[slug] = val
                    reasons[slug] = r
                    hop_map[slug] = 0

            # -------- Weighted Directed PPR Multi-Hop Diffusion --------
            t_ppr0 = time.perf_counter()
            sorted_direct = sorted(direct_scores.items(), key=lambda x: x[1], reverse=True)
            top_seed_score = sorted_direct[0][1] if sorted_direct else 0.0
            seeds = [(s, sc) for s, sc in sorted_direct[:4] if sc >= max(0.36, min_score * 0.8)]
            seed_slugs = [s for s, _ in seeds]
            seed_set = set(seed_slugs)

            ppr_heat: Dict[str, float] = {}
            active_edges_map: Dict[Tuple[str, str], Dict[str, Any]] = {}

            if use_ppr and seeds and top_seed_score >= max(min_score, 0.48):
                # Sharpen seed weights so strongest hit dominates teleportation
                seed_vec = {s: (sc ** 2) for s, sc in seeds}
                ppr_raw = self._run_ppr_locked(seed_vec, alpha=0.45, iters=20)
                nonseed_vals = [val for s, val in ppr_raw.items() if s not in seed_set]
                max_nonseed = max(nonseed_vals) if nonseed_vals else 0.0

                # Record normalized heat for UI visualization (top 22 nodes)
                max_all_ppr = max(ppr_raw.values()) if ppr_raw else 1.0
                for s, val in sorted(ppr_raw.items(), key=lambda x: x[1], reverse=True)[:22]:
                    ppr_heat[s] = round(val / (max_all_ppr or 1.0), 3)

                if max_nonseed > 0:
                    for s, val in sorted(ppr_raw.items(), key=lambda x: x[1], reverse=True):
                        if s in seed_set:
                            continue
                        doc = self.docs.get(s)
                        if not doc:
                            continue
                        if not include_archived and (doc["status"] == "abandoned" or doc["superseded_by"]):
                            continue
                        if scope_filter and doc["scope"] != scope_filter and doc["scope"] != "global":
                            continue

                        rel_heat = val / max_nonseed
                        if rel_heat < 0.22:
                            continue
                        hop, path_label, path_edges = self._explain_ppr_path_locked(s, seed_slugs)
                        hop_damp = 1.0 if hop == 1 else (0.86 if hop == 2 else 0.72)
                        ppr_boost = min(0.88, top_seed_score * (rel_heat ** 0.70) * 0.72 * hop_damp)

                        if ppr_boost >= min_score * 0.85:
                            prev = combined.get(s, 0.0)
                            if prev > 0:
                                combined[s] = min(1.0, max(prev, ppr_boost) + min(0.09, ppr_boost * 0.12))
                            else:
                                combined[s] = ppr_boost
                                hop_map[s] = hop
                            if path_label not in reasons.get(s, []):
                                reasons.setdefault(s, []).append(path_label)
                            for pe in path_edges:
                                k = (pe["source"], pe["target"])
                                if k not in active_edges_map or pe["hop"] < active_edges_map[k]["hop"]:
                                    active_edges_map[k] = pe

                # Also collect immediate 1-hop typed edges between top seeds / top heat nodes for visual pulse
                for sd in seed_slugs[:2]:
                    for e in self.outbound_edges.get(sd, []):
                        if e["to"] in ppr_heat and ppr_heat[e["to"]] >= 0.08:
                            k = (sd, e["to"])
                            active_edges_map.setdefault(
                                k, {"source": sd, "target": e["to"], "type": e["type"], "hop": 1, "weight": e["weight"]}
                            )
                    for e in self.inbound_edges.get(sd, []):
                        if e["from"] in ppr_heat and ppr_heat[e["from"]] >= 0.08:
                            k = (e["from"], sd)
                            active_edges_map.setdefault(
                                k, {"source": e["from"], "target": sd, "type": e["type"], "hop": 1, "weight": e["weight"]}
                            )

            ppr_ms = round((time.perf_counter() - t_ppr0) * 1000, 2)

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
                        "category": d["category"],
                        "title": d["title"],
                        "status": d["status"],
                        "scope": d["scope"],
                        "updated": d["updated"],
                        "score": round(score, 3),
                        "hop": hop_map.get(slug, 0),
                        "ppr_heat": ppr_heat.get(slug, 0.0),
                        "reasons": reasons.get(slug, []),
                        "related": d["links"],
                        "relations": self.outbound_edges.get(slug, []),
                        "snippet": d["snippet"],
                    }
                )

            graph_trace = {
                "seeds": [{"slug": s, "score": round(sc, 3)} for s, sc in seeds],
                "ppr_heat": ppr_heat,
                "active_edges": list(active_edges_map.values())[:36],
                "ppr_ms": ppr_ms,
            }

        formatted = ""
        if items:
            lines = [
                "[Personal Memory Recall · Soft Hints]",
                "以下是用户本地个人记忆中与当前话题可能相关的线索。仅当它们确实有助于解释概念、建立类比或保持连续性时自然融入回答；如果当前只是独立排障或无关，请直接忽略：",
            ]
            for it in items:
                rel_str = f" | links: {', '.join('[[' + x + ']]' for x in it['related'][:4])}" if it["related"] else ""
                ppr_tag = f", hop={it['hop']}" if it["hop"] > 0 else ""
                lines.append(
                    f"- **{it['title']}** (`{it['path']}`, {it['status']}, score={it['score']}{ppr_tag}{rel_str}): {it['snippet']}"
                )
            formatted = "\n".join(lines)

        return {
            "skipped": False,
            "skip_reason": "",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "embed_status": self.embed_status,
            "items": items,
            "formatted_hint": formatted,
            "graph_trace": graph_trace,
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
            slug = d["slug"]
            return {
                **d,
                "backlinks": self.backlinks.get(slug, []),
                "outbound": [
                    {
                        "slug": e["to"],
                        "title": self.docs[e["to"]]["title"],
                        "category": self.docs[e["to"]]["category"],
                        "status": self.docs[e["to"]]["status"],
                        "type": e["type"],
                        "weight": e["weight"],
                    }
                    for e in self.outbound_edges.get(slug, [])
                    if e["to"] in self.docs
                ],
                "inbound": [
                    {
                        "slug": e["from"],
                        "title": self.docs[e["from"]]["title"],
                        "category": self.docs[e["from"]]["category"],
                        "status": self.docs[e["from"]]["status"],
                        "type": e["type"],
                        "weight": e["weight"],
                    }
                    for e in self.inbound_edges.get(slug, [])
                    if e["from"] in self.docs
                ],
                "pagerank": self.global_pagerank.get(slug, 0.0),
            }

    def get_graph(self, slug: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if slug:
                key = Path(slug.strip().strip("[]")).stem.lower()
                d = self.docs.get(key)
                if not d:
                    return {"error": f"card not found: {slug}"}
                # Instant PPR neighborhood seeded at this card
                ppr = self._run_ppr_locked({key: 1.0}, alpha=0.48, iters=18)
                direct_nb = {e["to"] for e in self.outbound_edges.get(key, [])} | {
                    e["from"] for e in self.inbound_edges.get(key, [])
                }
                two_hop = [
                    {
                        "slug": s,
                        "title": self.docs[s]["title"],
                        "category": self.docs[s]["category"],
                        "ppr": round(val, 4),
                    }
                    for s, val in sorted(ppr.items(), key=lambda x: x[1], reverse=True)
                    if s != key and s not in direct_nb and s in self.docs
                ][:8]
                return {
                    "slug": key,
                    "title": d["title"],
                    "category": d["category"],
                    "status": d["status"],
                    "scope": d["scope"],
                    "pagerank": self.global_pagerank.get(key, 0.0),
                    "outbound": [
                        {
                            "slug": e["to"],
                            "title": self.docs[e["to"]]["title"],
                            "category": self.docs[e["to"]]["category"],
                            "status": self.docs[e["to"]]["status"],
                            "type": e["type"],
                        }
                        for e in self.outbound_edges.get(key, [])
                        if e["to"] in self.docs
                    ],
                    "inbound": [
                        {
                            "slug": e["from"],
                            "title": self.docs[e["from"]]["title"],
                            "category": self.docs[e["from"]]["category"],
                            "status": self.docs[e["from"]]["status"],
                            "type": e["type"],
                        }
                        for e in self.inbound_edges.get(key, [])
                        if e["from"] in self.docs
                    ],
                    "two_hop_ppr": two_hop,
                }

            pred_counts: Dict[str, int] = {k: 0 for k in PREDICATES}
            for e in self.all_edges:
                pred_counts[e["type"]] = pred_counts.get(e["type"], 0) + 1

            cat_counts: Dict[str, int] = {}
            nodes = []
            for s, d in sorted(self.docs.items()):
                cat = d["category"]
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
                in_deg = len(self.inbound_edges.get(s, []))
                out_deg = len(self.outbound_edges.get(s, []))
                nodes.append(
                    {
                        "slug": s,
                        "title": d["title"],
                        "path": d["path"],
                        "category": cat,
                        "status": d["status"],
                        "scope": d["scope"],
                        "updated": d["updated"],
                        "valid_from": d["valid_from"],
                        "tags": d["tags"],
                        "snippet": d["snippet"],
                        "in_degree": in_deg,
                        "out_degree": out_deg,
                        "pagerank": self.global_pagerank.get(s, 0.0),
                        "links": d["links"],
                    }
                )

            return {
                "nodes": nodes,
                "edges": self.all_edges,
                "predicates": PREDICATES,
                "stats": {
                    "node_count": len(nodes),
                    "edge_count": len(self.all_edges),
                    "typed_edge_count": sum(v for k, v in pred_counts.items() if k != "relates_to"),
                    "predicate_counts": pred_counts,
                    "category_counts": cat_counts,
                },
            }
