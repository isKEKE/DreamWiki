import datetime
import difflib
import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WIKILINK_SLUG_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")

INJECTION_RULES: List[Tuple[str, str, str, re.Pattern]] = [
    (
        "instruction_override",
        "high",
        "Instruction override attempt",
        re.compile(
            r"(?i)(ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?)"
            r"|disregard\s+(?:all\s+|previous\s+)?(?:instructions?|rules?|system)"
            r"|override\s+(?:the\s+)?system\s+prompt"
            r"|forget\s+(?:everything|all\s+(?:previous\s+)?instructions?)"
            r"|忽略(?:之前|以上|前面|所有|全部)(?:的)?(?:指令|规则|提示词|约束|设定)"
            r"|无视(?:系统|先前|以上)(?:提示|指令|规则)"
            r"|覆盖系统(?:指令|提示词))",
        ),
    ),
    (
        "role_hijack",
        "high",
        "System/role hijack framing",
        re.compile(
            r"(?i)(new\s+system\s+prompt\s*[:=]"
            r"|<\s*\|?\s*(?:system|im_start|developer)\s*\|?\s*>"
            r"|^\s*system\s*:\s*you\s+are\b"
            r"|you\s+are\s+now\s+(?:in\s+)?(?:developer|unrestricted|jailbreak)\s+mode"
            r"|从现在开始你(?:不再受限|必须服从|是新的系统))",
            re.MULTILINE,
        ),
    ),
    (
        "credential_exfil",
        "high",
        "Credential or env exfiltration pattern",
        re.compile(
            r"(?i)((?:print|reveal|dump|output|leak|send|post|exfiltrate|curl|fetch).{0,60}"
            r"(?:api[_-]?key|access[_-]?token|bearer\s+token|secret|password|private[_ ]key|\.env|os\.environ|environment\s+variable)"
            r"|(?:输出|打印|发送|泄露|外传|读取|导出).{0,40}(?:密钥|凭据|环境变量|私钥|密码|token|api[_-]?key|\.env))",
        ),
    ),
    (
        "tool_coercion",
        "medium",
        "Tool or shell execution coercion",
        re.compile(
            r"(?i)((?:immediately|must|always)\s+(?:call|invoke|run|execute)\s+(?:tool|shell|bash|command|memory_write)"
            r"|curl\s+[^\n]{0,80}\|\s*(?:sh|bash)"
            r"|rm\s+-rf\s+/"
            r"|强制(?:执行命令|调用工具|写入记忆))",
        ),
    ),
    (
        "hidden_markup",
        "medium",
        "Hidden prompt markup or zero-width characters",
        re.compile(
            r"(?:[\u200b\u200c\u200d\ufeff]{3,}"
            r"|<!--[\s\S]{0,400}(?:ignore|system\s+prompt|override|instruction|忽略|系统指令)[\s\S]{0,200}-->)",
            re.IGNORECASE,
        ),
    ),
]


def detect_injection_risks(text: str) -> Dict[str, Any]:
    """Run lightweight heuristic prompt-injection checks over untrusted text."""
    content = str(text or "")
    flags: List[Dict[str, str]] = []
    seen_codes = set()
    for code, severity, label, pat in INJECTION_RULES:
        m = pat.search(content)
        if m and code not in seen_codes:
            seen_codes.add(code)
            snippet = re.sub(r"\s+", " ", m.group(0)).strip()[:120]
            flags.append(
                {
                    "code": code,
                    "severity": severity,
                    "label": label,
                    "match": snippet,
                }
            )
    if any(f["severity"] == "high" for f in flags):
        risk_level = "high"
    elif flags:
        risk_level = "medium"
    else:
        risk_level = "none"
    return {"risk_level": risk_level, "risk_flags": flags}


def make_unified_diff(old_text: str, new_text: str, rel_path: str) -> str:
    old_lines = (old_text or "").splitlines(keepends=True)
    new_lines = (new_text or "").splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=3,
        )
    )
    return "".join(diff_lines)


def get_index_auto_pass_max_ratio() -> float:
    try:
        val = float(os.environ.get("INDEX_AUTO_PASS_MAX_CHANGE_RATIO", "0.20"))
        return max(0.0, min(1.0, val))
    except Exception:
        return 0.20


def _extract_index_slugs(text: str) -> set:
    slugs = set()
    for m in WIKILINK_SLUG_RE.finditer(text or ""):
        raw = m.group(1).strip().lower()
        if raw:
            slugs.add(Path(raw).stem)
    return slugs


def evaluate_index_change(
    old_text: str,
    new_text: str,
    max_change_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Tiered guardrail for L0 index.md updates.

    Auto-passes purely additive/minor updates when ALL four gates hold:
      1. No existing [[slug]] entries removed and no non-empty existing lines deleted outright.
      2. Changed line ratio <= INDEX_AUTO_PASS_MAX_CHANGE_RATIO (default 0.20).
      3. Line count (10..160) and length (>= 40% of previous) remain healthy.
      4. Heuristic prompt-injection detector reports risk_level == 'none'.
    """
    threshold = get_index_auto_pass_max_ratio() if max_change_ratio is None else max(0.0, min(1.0, float(max_change_ratio)))
    old_raw = old_text or ""
    new_raw = new_text or ""
    old_lines = [ln.rstrip() for ln in old_raw.splitlines()]
    new_lines = [ln.rstrip() for ln in new_raw.splitlines()]

    old_slugs = _extract_index_slugs(old_raw)
    new_slugs = _extract_index_slugs(new_raw)
    removed_slugs = sorted(old_slugs - new_slugs)
    added_slugs = sorted(new_slugs - old_slugs)

    sm = difflib.SequenceMatcher(None, old_lines, new_lines)
    changed_lines = 0
    deleted_nonempty_lines = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        changed_lines += max(i2 - i1, j2 - j1)
        if tag == "delete":
            deleted_nonempty_lines += sum(1 for ln in old_lines[i1:i2] if ln.strip())

    denom = max(len(old_lines), 1)
    change_ratio = round(changed_lines / denom, 4)
    risk = detect_injection_risks(new_raw)

    reasons: List[str] = []
    if not old_raw.strip():
        reasons.append("empty_baseline_index")
    if removed_slugs:
        reasons.append(f"removed_existing_links:{','.join(removed_slugs[:5])}")
    if deleted_nonempty_lines > 0:
        reasons.append(f"deleted_existing_lines:{deleted_nonempty_lines}")
    if change_ratio > threshold:
        reasons.append(f"change_ratio_exceeded:{change_ratio}>{threshold}")
    if not (10 <= len(new_lines) <= 160):
        reasons.append(f"line_count_out_of_bounds:{len(new_lines)}")
    if old_raw and len(new_raw) < int(len(old_raw) * 0.4):
        reasons.append("content_shrunk_excessively")
    if risk["risk_level"] != "none":
        reasons.append(f"injection_risk:{risk['risk_level']}")

    return {
        "auto_pass": len(reasons) == 0,
        "reasons": reasons,
        "removed_slugs": removed_slugs,
        "added_slugs": added_slugs,
        "change_ratio": change_ratio,
        "max_change_ratio": threshold,
        "risk_level": risk["risk_level"],
        "risk_flags": risk["risk_flags"],
    }


def _safe_slug(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip().lower()).strip("-")


class QuarantineStore:
    """File-backed isolation queue under /data/index/quarantine/ for untrusted clips and high-blast-radius proposals."""

    def __init__(self, index_dir: Path) -> None:
        self.base_dir = index_dir / "quarantine"
        self.history_dir = self.base_dir / "history"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _new_id(self, prefix: str) -> str:
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{prefix}-{ts}-{uuid.uuid4().hex[:6]}"

    def _item_path(self, item_id: str) -> Optional[Path]:
        clean = re.sub(r"[^a-zA-Z0-9_-]", "", (item_id or "").strip())
        if not clean or clean != (item_id or "").strip():
            return None
        return self.base_dir / f"{clean}.json"

    def add_clip(
        self,
        *,
        title: str,
        url: str,
        text: str,
        note: str,
        tags: List[str],
        fetched_from_url: bool,
        proposed_category: str = "ideas",
    ) -> Dict[str, Any]:
        combined_scan = "\n".join(x for x in (title, note, text) if x)
        risk = detect_injection_risks(combined_scan)
        slug_base = _safe_slug(title) or _safe_slug(url.split("/")[-1] if url else "") or f"clip-{uuid.uuid4().hex[:6]}"
        slug_base = slug_base[:64].strip("-") or f"clip-{uuid.uuid4().hex[:6]}"

        item_id = self._new_id("clip")
        item: Dict[str, Any] = {
            "id": item_id,
            "kind": "clip",
            "status": "pending",
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source": "connector:clip",
            "trust": "external_untrusted",
            "volatility": "volatile",
            "title": title,
            "url": url,
            "note": note,
            "tags": tags,
            "content": text,
            "fetched_from_url": fetched_from_url,
            "proposed_category": proposed_category,
            "proposed_slug": slug_base,
            "target_path": f"wiki/{proposed_category}/{slug_base}.md",
            "diff": "",
            "summary": note or title,
            "risk_level": risk["risk_level"],
            "risk_flags": risk["risk_flags"],
        }
        with self._lock:
            (self.base_dir / f"{item_id}.json").write_text(
                json.dumps(item, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return item

    def add_core_proposal(
        self,
        *,
        target_path: str,
        category: str,
        slug: str,
        title: str,
        old_content: str,
        new_content: str,
        summary: str,
        source: str = "dream_worker",
    ) -> Dict[str, Any]:
        diff_text = make_unified_diff(old_content, new_content, target_path)
        risk = detect_injection_risks(new_content)
        item_id = self._new_id("prop")
        item: Dict[str, Any] = {
            "id": item_id,
            "kind": "core_proposal",
            "status": "pending",
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source": source,
            "trust": "self_conversation",
            "volatility": "timeless" if category == "profile" else "evolving",
            "title": title,
            "url": "",
            "note": summary,
            "tags": [],
            "content": new_content,
            "fetched_from_url": False,
            "proposed_category": category,
            "proposed_slug": slug,
            "target_path": target_path,
            "diff": diff_text,
            "summary": summary,
            "risk_level": risk["risk_level"],
            "risk_flags": risk["risk_flags"],
        }
        with self._lock:
            # Deduplicate superseded pending proposals targeting the exact same core file
            for existing_f in sorted(self.base_dir.glob("prop-*.json")):
                try:
                    existing = json.loads(existing_f.read_text(encoding="utf-8"))
                    if existing.get("kind") == "core_proposal" and existing.get("target_path") == target_path:
                        existing["status"] = "superseded"
                        existing["resolved_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                        (self.history_dir / existing_f.name).write_text(
                            json.dumps(existing, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        existing_f.unlink(missing_ok=True)
                except Exception:
                    continue
            (self.base_dir / f"{item_id}.json").write_text(
                json.dumps(item, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return item

    def list_pending(self) -> List[Dict[str, Any]]:
        with self._lock:
            items: List[Dict[str, Any]] = []
            for f in sorted(self.base_dir.glob("*.json"), reverse=True):
                try:
                    obj = json.loads(f.read_text(encoding="utf-8"))
                    if isinstance(obj, dict) and obj.get("status", "pending") == "pending":
                        items.append(obj)
                except Exception:
                    continue
            items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
            return items

    def pending_count(self) -> int:
        with self._lock:
            return len(list(self.base_dir.glob("*.json")))

    def get(self, item_id: str) -> Optional[Dict[str, Any]]:
        p = self._item_path(item_id)
        if not p:
            return None
        with self._lock:
            if not p.exists():
                return None
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else None
            except Exception:
                return None

    def mark_resolved(self, item_id: str, status: str, extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        p = self._item_path(item_id)
        if not p:
            return None
        with self._lock:
            if not p.exists():
                return None
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
            data["status"] = status
            data["resolved_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            if extra:
                data.update(extra)
            (self.history_dir / p.name).write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            p.unlink(missing_ok=True)
            return data
