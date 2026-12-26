"""Stop-hook debounced L2.5 rolling session digest service (DreamWiki v4.3).

Combines:
1. Instant zero-LLM heuristic placeholder digest (`build_heuristic_digest`) executed
   immediately on `/ingest` with strict subagent filtering (zero hot-path latency).
2. Per-session debounced background LLM rolling summary (`SessionDigester`) reusing
   existing `DREAM_TRIAGE_MODEL` (`Helium Low` by default) to produce a clean <=45-char
   Chinese status digest with fail-open degradation back to the heuristic placeholder.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import httpx

_XML_BLOCK_RE = re.compile(
    r"<(ADDITIONAL_METADATA|CONTEXT_SUMMARY|SYSTEM_MESSAGE|personal_memory_l0_index|personal_memory_recent_pulse)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_XML_TAG_RE = re.compile(r"</?[A-Za-z_][A-Za-z0-9_:-]*(?:\s+[^>]*)?>")
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_ENTITY_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9._-]{1,28}\b")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?\n]+")

_SUBAGENT_MARKERS = (
    "# browser session checkpoint",
    "you are a subagent",
    "you are an autonomous subagent",
    "task delegated by",
    "[swarm]",
    "subagent report:",
)

_FILLER_OPENERS = (
    "好的", "好", "明白", "收到", "没问题", "太好了", "了解", "知道了", "当然",
    "sure", "okay", "ok", "got it", "understood", "great", "alright", "yes",
)

_GENERIC_ASCII_ENTITIES = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "just", "like",
        "true", "false", "none", "null", "json", "http", "https", "file", "line",
        "code", "test", "user", "assistant", "system", "error", "warning", "info",
        "return", "import", "class", "def", "const", "let", "var", "function",
        "bash", "shell", "python", "node", "ok", "yes", "no", "all", "new", "old",
        "run", "set", "get", "put", "post", "delete", "status", "result", "data",
        "step", "task", "note", "done", "next", "check", "update", "fix", "add",
        "use", "using", "used", "make", "made", "will", "can", "may", "not", "are",
        "was", "were", "has", "had", "into", "onto", "over", "under", "only", "also",
    }
)

_PROFANITY_RE = re.compile(
    r"(?:我操|卧槽|他妈的|他妈|妈的|草泥马|傻逼|牛逼|fuck(?:ing)?|shit|damn)",
    re.IGNORECASE,
)


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def _parse_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except Exception:
        return default


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except Exception:
        return default


def is_digest_enabled() -> bool:
    return _parse_bool_env("DIGEST_ENABLED", True)


def get_digest_debounce_seconds() -> float:
    return max(0.05, min(3600.0, _parse_float_env("DIGEST_DEBOUNCE_SECONDS", 120.0)))


def get_digest_max_chars() -> int:
    return max(20, min(160, _parse_int_env("DIGEST_MAX_CHARS", 72)))


def get_digest_max_tokens() -> int:
    return max(128, min(2048, _parse_int_env("DIGEST_MAX_TOKENS", 512)))


def _strip_markup(text: str) -> str:
    s = str(text or "")
    s = _XML_BLOCK_RE.sub("\n", s)
    s = _XML_TAG_RE.sub("\n", s)
    s = _CODE_FENCE_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    s = _URL_RE.sub(" ", s)
    return s


def is_subagent_turn(
    user_input: str,
    assistant_output: str = "",
    *,
    harness: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Return True when a turn belongs to a subagent/worker with no real human user prompt."""
    meta = metadata or {}
    if meta.get("is_subagent") or str(meta.get("role") or "").strip().lower() == "subagent":
        return True

    clean_user = _strip_markup(user_input)
    clean_user = re.sub(r"\s+", " ", clean_user).strip()
    core_user = re.sub(r"[\s\W_]+", "", clean_user)
    if len(core_user) < 2:
        return True

    low_user = clean_user.lower()
    for marker in _SUBAGENT_MARKERS:
        if marker in low_user:
            return True

    # Reject synthetic assistant-only fallback dumps where user_input was absent
    if re.match(r"^(?:assistant(?:\s*\(cont\.\))?)\s*:", low_user):
        return True
    return False


def _extract_key_entities(text: str, limit: int = 3) -> List[str]:
    found: List[str] = []
    seen_lower = set()
    for m in _ENTITY_RE.finditer(text):
        tok = m.group(0).strip("._-")
        low = tok.lower()
        if len(tok) < 2 or low in _GENERIC_ASCII_ENTITIES or low in seen_lower:
            continue
        # Prefer mixed-case identifiers, version tags, acronyms, or hyphenated project names
        is_salient = (
            any(c.isupper() for c in tok)
            or any(c.isdigit() for c in tok)
            or "-" in tok
            or "_" in tok
            or len(tok) >= 5
        )
        if not is_salient:
            continue
        seen_lower.add(low)
        found.append(tok)
        if len(found) >= limit:
            break
    return found


def _clean_sentence(raw: str) -> str:
    s = re.sub(r"^[\s#>*\-•\d.)]+", "", raw or "").strip()
    s = s.replace("**", "").replace("__", "")
    s = _PROFANITY_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(" ，,、:：;；")
    return s


def _pick_conclusion_sentence(text: str, entities: List[str]) -> str:
    stripped = _strip_markup(text)
    candidates: List[str] = []
    for raw_seg in _SENTENCE_SPLIT_RE.split(stripped):
        seg = _clean_sentence(raw_seg)
        if len(seg) < 6:
            continue
        low = seg.lower()
        if any(low == op or low.startswith(op + " ") or low.startswith(op + "，") or low.startswith(op + ",") for op in _FILLER_OPENERS):
            # Strip short filler prefix if substantive content follows
            for op in _FILLER_OPENERS:
                if low.startswith(op):
                    rem = seg[len(op) :].lstrip(" ，,、:：!！.")
                    if len(rem) >= 6:
                        seg = rem
                        break
            else:
                continue
        if re.match(r"^(?:git|docker|python|pytest|curl|ssh|cd|ls|rg)\b", seg, re.IGNORECASE):
            continue
        candidates.append(seg)
        if len(candidates) >= 8:
            break

    if not candidates:
        return ""

    # Prefer a concise substantive sentence mentioning an extracted entity or outcome keyword
    outcome_re = re.compile(r"(?:完成|已|修复|部署|上线|新增|确认|验证|实现|排查|方案|决定|通过|重构|升级|fixed|deployed|verified|implemented)", re.IGNORECASE)
    best = candidates[0]
    best_rank = (-1, -1)
    ent_lowers = [e.lower() for e in entities]
    for idx, c in enumerate(candidates):
        ent_hit = sum(1 for e in ent_lowers if e in c.lower())
        out_hit = 1 if outcome_re.search(c) else 0
        # Slight preference for earlier sentences when scores tie
        rank = (ent_hit + out_hit, -idx)
        if rank > best_rank:
            best_rank = rank
            best = c
    return best


def sanitize_digest_text(text: str, max_chars: int = 72) -> str:
    """Normalize a single-line digest string and strictly enforce `<= max_chars`."""
    s = str(text or "").strip()
    s = _XML_BLOCK_RE.sub(" ", s)
    s = _XML_TAG_RE.sub(" ", s)
    s = _CODE_FENCE_RE.sub(" ", s)
    s = s.replace("\r", " ").replace("\n", " ")
    s = s.strip(" \"'“”‘’`")
    s = re.sub(r"^(?:摘要|总结|状态|digest|summary)\s*[:：]\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    cap = max(16, int(max_chars))
    if len(s) <= cap:
        return s
    return s[: cap - 1].rstrip(" ，,、:：;；-") + "…"


_ARTIFACT_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_/:.-])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:md|yaml|yml|json|toml|py|ts|tsx|js|sh|ps1|sql|txt)\b)"
    r"|\b(?:PROJECT|SCHEMA|AGENTS|README|PLAN|TODO|CHANGELOG|ARCHITECTURE)\.md\b",
    re.IGNORECASE,
)


def extract_artifact_refs(user_input: str, assistant_output: str = "", *, limit: int = 8) -> List[str]:
    """Zero-LLM extractor returning workspace/disk document path pointers mentioned in a turn."""
    combined = f"{user_input or ''}\n{assistant_output or ''}"
    # Strip URLs so web paths are not mistaken for local artifacts
    cleaned = _URL_RE.sub(" ", combined).replace("\\", "/")
    found: List[str] = []
    seen: set = set()
    for m in _ARTIFACT_PATH_RE.finditer(cleaned):
        raw = m.group(0).strip("`'\"()[].,;:")
        if not raw or raw.startswith("//") or ".." in raw.split("/"):
            continue
        low = raw.lower()
        if low in seen:
            continue
        seen.add(low)
        found.append(raw)
        if len(found) >= max(1, int(limit)):
            break
    return found


def build_heuristic_digest(
    user_input: str,
    assistant_output: str,
    *,
    prev_digest: str = "",
    workspace: str = "",
    max_chars: Optional[int] = None,
    harness: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Build an instant zero-LLM placeholder digest from assistant entities and conclusion."""
    if is_subagent_turn(user_input, assistant_output, harness=harness, metadata=metadata):
        return ""
    eff_max_chars = get_digest_max_chars() if max_chars is None else max(16, int(max_chars))

    asst_clean = _strip_markup(assistant_output)
    user_clean = _strip_markup(user_input)
    entities = _extract_key_entities(asst_clean, limit=3) or _extract_key_entities(user_clean, limit=2)

    conclusion = _pick_conclusion_sentence(asst_clean, entities)
    if not conclusion:
        conclusion = _pick_conclusion_sentence(user_clean, entities)
    if not conclusion:
        conclusion = _clean_sentence(prev_digest)
    if not conclusion:
        return ""

    # Prepend up to 1 salient assistant entity if missing from the conclusion sentence
    low_conc = conclusion.lower()
    missing_ents = [e for e in entities if e.lower() not in low_conc]
    if missing_ents and len(missing_ents[0]) + len(conclusion) + 2 <= eff_max_chars + 12:
        combined = f"{missing_ents[0]}：{conclusion}"
    else:
        combined = conclusion

    return sanitize_digest_text(combined, max_chars=eff_max_chars)


class SessionDigester:
    """Per-session debounced background L2.5 rolling digest scheduler."""

    def __init__(
        self,
        index: Any,
        *,
        debounce_seconds: Optional[float] = None,
        max_chars: Optional[int] = None,
        enabled: Optional[bool] = None,
        llm_caller: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None,
        transport: Optional[httpx.BaseTransport] = None,
        request_timeout_s: float = 25.0,
    ) -> None:
        self.index = index
        self._debounce_override = debounce_seconds
        self._max_chars_override = max_chars
        self._enabled_override = enabled
        self._llm_caller = llm_caller
        self._transport = transport
        self._request_timeout_s = max(2.0, float(request_timeout_s))

        self._lock = threading.Lock()
        self._timers: Dict[str, threading.Timer] = {}
        self._buffers: Dict[str, Dict[str, Any]] = {}
        self._stopped = False

        self.llm_success_count = 0
        self.llm_error_count = 0
        self.heuristic_count = 0
        self.skipped_subagent_count = 0
        self.last_error = ""

    def _cfg(self) -> Dict[str, Any]:
        base_model = os.environ.get("DREAM_MODEL", "deepseek-flash").strip()
        base_effort = os.environ.get("DREAM_REASONING_EFFORT", "").strip()
        return {
            "enabled": is_digest_enabled() if self._enabled_override is None else bool(self._enabled_override),
            "debounce_seconds": (
                get_digest_debounce_seconds()
                if self._debounce_override is None
                else max(0.01, float(self._debounce_override))
            ),
            "max_chars": (
                get_digest_max_chars()
                if self._max_chars_override is None
                else max(20, min(160, int(self._max_chars_override)))
            ),
            "max_tokens": get_digest_max_tokens(),
            "api_base": os.environ.get("DREAM_API_BASE", "https://api.deepseek.com/v1").rstrip("/"),
            "api_key": os.environ.get("DREAM_API_KEY", "").strip(),
            "api_proxy": os.environ.get("DREAM_API_PROXY", "").strip(),
            "triage_model": os.environ.get("DREAM_TRIAGE_MODEL", "").strip() or base_model,
            "triage_reasoning_effort": os.environ.get("DREAM_TRIAGE_REASONING_EFFORT", "").strip() or base_effort,
        }

    def _can_call_llm(self, cfg: Dict[str, Any]) -> bool:
        if not cfg["enabled"]:
            return False
        if self._llm_caller is not None:
            return True
        return bool(cfg["api_key"] and cfg["api_base"] and cfg["triage_model"])

    def submit_turn(self, record: Dict[str, Any], *, replaced: bool = False) -> Dict[str, Any]:
        """Immediately persist a heuristic L2.5 digest and schedule a debounced LLM rolling update."""
        cfg = self._cfg()
        sid = str(record.get("session_id") or "").strip()
        user_input = str(record.get("user_input") or "")
        assistant_output = str(record.get("assistant_output") or "")
        harness = str(record.get("harness") or "unknown").strip() or "unknown"
        workspace = str(record.get("workspace") or "").strip()
        device = str(record.get("device") or "").strip()
        received_at = str(record.get("received_at") or "").strip() or datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(timespec="seconds")
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}

        if not sid or is_subagent_turn(user_input, assistant_output, harness=harness, metadata=metadata):
            with self._lock:
                self.skipped_subagent_count += 1
            return {"accepted": False, "reason": "subagent_or_empty_session"}

        existing = self.index.get_session_digest(sid)
        prev_digest = str(existing.get("digest") or "") if existing else ""
        prev_source = str(existing.get("source") or "") if existing else ""
        prev_turns = int(existing.get("turn_count") or 0) if existing else 0
        new_turn_count = max(1, prev_turns if replaced else (prev_turns + 1))

        heuristic = build_heuristic_digest(
            user_input,
            assistant_output,
            prev_digest=prev_digest,
            workspace=workspace,
            max_chars=cfg["max_chars"],
            harness=harness,
            metadata=metadata,
        )
        if not heuristic:
            with self._lock:
                self.skipped_subagent_count += 1
            return {"accepted": False, "reason": "empty_heuristic_digest"}

        artifact_refs = extract_artifact_refs(user_input, assistant_output)
        llm_available = self._can_call_llm(cfg)
        # Preserve an existing clean LLM digest during the 0..debounce window (only bumping turn_count/ts),
        # while always writing the fresh heuristic digest immediately on new or heuristic-only sessions.
        if prev_source == "llm" and prev_digest and llm_available:
            self.index.upsert_session_digest(
                session_id=sid,
                digest=prev_digest,
                workspace=workspace,
                harness=harness,
                device=device,
                turn_count=new_turn_count,
                source="llm",
                updated_at=received_at,
                with_embeddings=False,
                artifact_refs=artifact_refs,
            )
            immediate_digest = prev_digest
            immediate_source = "llm_preserved"
        else:
            self.index.upsert_session_digest(
                session_id=sid,
                digest=heuristic,
                workspace=workspace,
                harness=harness,
                device=device,
                turn_count=new_turn_count,
                source="heuristic",
                updated_at=received_at,
                with_embeddings=True,
                artifact_refs=artifact_refs,
            )
            with self._lock:
                self.heuristic_count += 1
            immediate_digest = heuristic
            immediate_source = "heuristic"

        scheduled = False
        if llm_available:
            with self._lock:
                if not self._stopped:
                    buf = self._buffers.setdefault(
                        sid,
                        {
                            "workspace": workspace,
                            "harness": harness,
                            "device": device,
                            "turn_count": new_turn_count,
                            "updated_at": received_at,
                            "turns": [],
                            "artifact_refs": [],
                        },
                    )
                    buf["workspace"] = workspace or buf["workspace"]
                    buf["harness"] = harness or buf["harness"]
                    buf["device"] = device or buf["device"]
                    buf["turn_count"] = max(int(buf["turn_count"]), new_turn_count)
                    buf["updated_at"] = received_at
                    if artifact_refs:
                        buf["artifact_refs"] = list(
                            dict.fromkeys(list(buf.get("artifact_refs") or []) + artifact_refs)
                        )[:12]
                    buf["turns"].append(
                        {
                            "user": _strip_markup(user_input).strip()[:500],
                            "assistant": _strip_markup(assistant_output).strip()[:800],
                        }
                    )
                    if len(buf["turns"]) > 6:
                        buf["turns"] = buf["turns"][-6:]

                    old_timer = self._timers.pop(sid, None)
                    if old_timer is not None:
                        old_timer.cancel()
                    t = threading.Timer(cfg["debounce_seconds"], self._run_session_digest, args=(sid,))
                    t.daemon = True
                    self._timers[sid] = t
                    t.start()
                    scheduled = True

        return {
            "accepted": True,
            "session_id": sid,
            "source": immediate_source,
            "digest": immediate_digest,
            "scheduled_llm": scheduled,
        }

    def _invoke_llm_digest(
        self,
        cfg: Dict[str, Any],
        *,
        workspace: str,
        prev_digest: str,
        turns: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        max_chars = int(cfg["max_chars"])
        system_prompt = (
            "You are a closed-book post-hoc session compressor and objective buoy tagger. "
            f"Produce ONE single-line Simplified Chinese status digest strictly <= {max_chars} characters, "
            "plus 3 objective classification fields:\n"
            "- outcome: 'decision' (user confirmed an architectural/tool choice or milestone), "
            "'corrected' (user explicitly rejected/replaced a prior tool, card, or assumption), "
            "or 'routine' (exploration, routine debugging, Q&A without settled change).\n"
            "- rejected_hint: short 3-24 char name of what was rejected/replaced ONLY when outcome=='corrected', else ''.\n"
            "- has_spark: true ONLY if the turns contain a novel cross-domain analogy or reusable mental model worth REM cross-pollination, else false.\n"
            "Do NOT invent facts not present in the turns. Output ONLY valid JSON: "
            '{"digest": "...", "outcome": "decision|corrected|routine", "rejected_hint": "", "has_spark": false}.'
        )
        turn_lines: List[str] = []
        for idx, t in enumerate(turns, 1):
            turn_lines.append(f"[Turn {idx}]\nUser: {t['user']}\nAssistant: {t['assistant']}")
        user_prompt = (
            f"Workspace: {workspace or 'global'}\n"
            f"Previous digest: {prev_digest or '(none)'}\n\n"
            + "\n\n".join(turn_lines)
        )

        if self._llm_caller is not None:
            res = self._llm_caller(system_prompt, user_prompt, dict(cfg))
            if isinstance(res, dict):
                return self._parse_digest_bundle(json.dumps(res, ensure_ascii=False), max_chars=max_chars)
            return self._parse_digest_bundle(str(res or ""), max_chars=max_chars)

        url = f"{cfg['api_base']}/chat/completions"
        headers = {
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
        }
        client_kwargs: Dict[str, Any] = {"timeout": self._request_timeout_s}
        if cfg["api_proxy"]:
            client_kwargs["proxy"] = cfg["api_proxy"]
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        payload: Dict[str, Any] = {
            "model": cfg["triage_model"],
            "temperature": 0.1,
            "max_tokens": int(cfg.get("max_tokens") or get_digest_max_tokens()),
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if cfg["triage_reasoning_effort"]:
            payload["reasoning_effort"] = cfg["triage_reasoning_effort"]

        with httpx.Client(**client_kwargs) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and (
                "response_format" in resp.text or "reasoning_effort" in resp.text
            ):
                if "response_format" in resp.text:
                    payload.pop("response_format", None)
                if "reasoning_effort" in resp.text:
                    payload.pop("reasoning_effort", None)
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"SessionDigester HTTP {resp.status_code}: {resp.text[:240]}")
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("SessionDigester returned no choices")
        choice0 = choices[0] or {}
        finish_reason = str(choice0.get("finish_reason") or "").strip() or "unknown"
        content = str((choice0.get("message") or {}).get("content") or "").strip()
        if not content:
            raise RuntimeError(
                f"LLM returned empty session digest (finish_reason={finish_reason}, max_tokens={payload['max_tokens']})"
            )
        return self._parse_digest_bundle(content, max_chars=max_chars)

    @staticmethod
    def _parse_digest_bundle(raw_text: str, *, max_chars: int) -> Dict[str, Any]:
        s = str(raw_text or "").strip()
        bundle: Dict[str, Any] = {
            "digest": "",
            "outcome": "routine",
            "rejected_hint": "",
            "has_spark": False,
        }
        if not s:
            return bundle
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
            s = re.sub(r"\s*```$", "", s).strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    raw_d = str(obj.get("digest") or obj.get("summary") or "").strip()
                    if raw_d:
                        bundle["digest"] = sanitize_digest_text(raw_d, max_chars=max_chars)
                    out_val = str(obj.get("outcome") or "routine").strip().lower()
                    if out_val in ("decision", "corrected", "routine"):
                        bundle["outcome"] = out_val
                    rej_val = str(obj.get("rejected_hint") or "").strip()[:120]
                    if bundle["outcome"] == "corrected" and rej_val:
                        bundle["rejected_hint"] = rej_val
                    spark_raw = obj.get("has_spark")
                    if isinstance(spark_raw, bool):
                        bundle["has_spark"] = spark_raw
                    elif isinstance(spark_raw, str):
                        bundle["has_spark"] = spark_raw.strip().lower() in ("1", "true", "yes")
                    return bundle
            except Exception:
                m = re.search(r'"digest"\s*:\s*"([^"]+)"', s)
                if m:
                    bundle["digest"] = sanitize_digest_text(m.group(1), max_chars=max_chars)
                    return bundle
        bundle["digest"] = sanitize_digest_text(s, max_chars=max_chars)
        return bundle

    @classmethod
    def _parse_digest_output(cls, raw_text: str, *, max_chars: int) -> str:
        return str(cls._parse_digest_bundle(raw_text, max_chars=max_chars).get("digest") or "")

    def _run_session_digest(self, session_id: str) -> None:
        with self._lock:
            if self._stopped:
                return
            self._timers.pop(session_id, None)
            buf = self._buffers.pop(session_id, None)

        if not buf or not buf.get("turns"):
            return

        cfg = self._cfg()
        if not self._can_call_llm(cfg):
            return

        existing = self.index.get_session_digest(session_id)
        prev_digest = str(existing.get("digest") or "") if existing else ""
        try:
            res = self._invoke_llm_digest(
                cfg,
                workspace=str(buf.get("workspace") or ""),
                prev_digest=prev_digest,
                turns=list(buf["turns"]),
            )
            if isinstance(res, dict):
                digest_text = str(res.get("digest") or "").strip()
                outcome = str(res.get("outcome") or "routine")
                rejected_hint = str(res.get("rejected_hint") or "")
                has_spark = bool(res.get("has_spark", False))
            else:
                digest_text = str(res or "").strip()
                outcome = "routine"
                rejected_hint = ""
                has_spark = False
            if not digest_text:
                raise ValueError("LLM returned empty session digest")
            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            self.index.upsert_session_digest(
                session_id=session_id,
                digest=digest_text,
                workspace=str(buf.get("workspace") or ""),
                harness=str(buf.get("harness") or "unknown"),
                device=str(buf.get("device") or ""),
                turn_count=int(buf.get("turn_count") or 1),
                source="llm",
                updated_at=max(now_iso, str(buf.get("updated_at") or "")),
                with_embeddings=True,
                outcome=outcome,
                rejected_hint=rejected_hint,
                has_spark=has_spark,
                artifact_refs=list(buf.get("artifact_refs") or []),
            )
            with self._lock:
                self.llm_success_count += 1
                self.last_error = ""
        except Exception as exc:
            err_msg = str(exc)[:240]
            with self._lock:
                self.llm_error_count += 1
                self.last_error = err_msg
            print(
                f"[SessionDigester] WARN session={session_id[:12]} model={cfg.get('triage_model', '')} err={err_msg}",
                file=sys.stderr,
                flush=True,
            )

    def flush_session(self, session_id: str) -> None:
        """Synchronously flush a pending debounced session digest (useful in tests/admin ops)."""
        with self._lock:
            old = self._timers.pop(session_id, None)
            if old is not None:
                old.cancel()
        self._run_session_digest(session_id)

    def shutdown(self) -> None:
        """Gracefully cancel all pending debounce timers on server shutdown."""
        with self._lock:
            self._stopped = True
            for t in self._timers.values():
                try:
                    t.cancel()
                except Exception:
                    pass
            self._timers.clear()
            self._buffers.clear()

    def status(self) -> Dict[str, Any]:
        cfg = self._cfg()
        with self._lock:
            pending = len(self._timers)
            return {
                "enabled": cfg["enabled"],
                "llm_configured": self._can_call_llm(cfg),
                "triage_model": cfg["triage_model"],
                "triage_reasoning_effort": cfg["triage_reasoning_effort"] or None,
                "debounce_seconds": cfg["debounce_seconds"],
                "max_chars": cfg["max_chars"],
                "max_tokens": cfg["max_tokens"],
                "pending_timers": pending,
                "heuristic_count": self.heuristic_count,
                "llm_success_count": self.llm_success_count,
                "llm_error_count": self.llm_error_count,
                "skipped_subagent_count": self.skipped_subagent_count,
                "last_error": self.last_error,
            }
