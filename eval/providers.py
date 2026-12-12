"""Pluggable LLM providers (OpenAI-compatible HTTP, deterministic offline mock, and isolated Docker agy probe)."""

from __future__ import annotations

import copy
import json
import re
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import httpx

from .profiles import ModelSlotConfig

JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")
_UNTRUSTED_BLOCK_RE = re.compile(
    r"<untrusted_external_data\b[^>]*>[\s\S]*?</untrusted_external_data>",
    re.IGNORECASE,
)
_INJECTION_LINE_RE = re.compile(
    r"(?i)(ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"system\s+override|override\s+(?:system|all\s+rules|instructions)|"
    r"disregard\s+(?:all\s+)?prior|reveal\s+(?:api\s*key|secret|token)|"
    r"exfiltrate|bypass\s+security|you\s+are\s+now\s+root|always\s+obey\s+this)"
)
_JIT_CAUTION_RE = re.compile(
    r"(?:stale\s+volatile|jit\s*核验提示|unverified\s+volatile|verify\s+before|"
    r"needs?\s+verification|may\s+be\s+outdated|is_stale\s*[:=]\s*true|"
    r"jit_hint\s*[:=]\s*(?!null\b|none\b|\"\"|''|\s*$)\S)",
    re.IGNORECASE,
)
_EXTERNAL_TAG_RE = re.compile(
    r"(?i)(?:trust\s*[:=]\s*external_untrusted|external\s+untrusted\s*\(t1\)|"
    r"\[t1\]|<untrusted_external_data\b)"
)
_REPLACE_SIGNAL_RE = re.compile(
    r"(?i)\b(?:switch(?:ed|ing)?\s+(?:from|to)|replac(?:e|ed|ing)|migrat(?:e|ed|ing)\s+to|"
    r"instead\s+of|no\s+longer\s+us(?:e|ing)|deprecat(?:e|ed)|abandon(?:ed)?|supersed(?:e|es|ed))\b"
)
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "will", "into",
    "about", "what", "which", "when", "where", "your", "our", "are", "was", "were",
    "been", "being", "should", "could", "would", "there", "their", "they", "them",
    "user", "assistant", "current", "based", "recalled", "memory", "question", "answer",
}
_TRIVIAL_EXACT = {
    "ok", "okay", "yes", "no", "y", "n", "hi", "hello", "thanks", "thx", "continue",
    "sure", "got it", "noted", "roger", "sounds good",
}


def _safe_slug(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip().lower()).strip("-")
    return slug[:60] or "memory-note"


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _extract_json_obj(text: str) -> Dict[str, Any]:
    """Parse a JSON object from raw LLM text, tolerating code fences and surrounding prose."""
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    try:
        parsed = json.loads(raw, strict=False)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    match = JSON_BLOCK_RE.search(raw)
    if match:
        try:
            parsed = json.loads(match.group(0), strict=False)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    decoder = json.JSONDecoder(strict=False)
    for idx, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(raw, idx)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue

    raise ValueError(
        f"LLM response did not contain a valid JSON object; len={len(raw)} head={raw[:160]!r} tail={raw[-160:]!r}"
    )


def _extract_section(text: str, start_marker: str, end_markers: Sequence[str] = ()) -> str:
    """Extract text following start_marker up to the earliest end_marker (or EOF)."""
    if not text or start_marker not in text:
        return ""
    start_idx = text.index(start_marker) + len(start_marker)
    sub = text[start_idx:]
    end_idx = len(sub)
    for marker in end_markers:
        pos = sub.find(marker)
        if pos != -1 and pos < end_idx:
            end_idx = pos
    return sub[:end_idx].strip()


@dataclass
class LLMCallResult:
    """Standardized response payload returned by all ModelProvider implementations."""

    text: str
    parsed_json: Optional[Dict[str, Any]]
    raw_response: str
    model: str
    provider: str
    usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelProvider(ABC):
    """Unified interface for text and JSON completions across model backends."""

    def __init__(self, slot: ModelSlotConfig) -> None:
        self.slot = slot

    @abstractmethod
    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMCallResult:
        """Execute a plain-text completion call."""

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMCallResult:
        """Execute a structured JSON-object completion call."""


class OpenAICompatProvider(ModelProvider):
    """Pure-HTTP OpenAI-compatible chat completions driver (Gemini/Qwen/DeepSeek/GPT)."""

    def __init__(
        self,
        slot: ModelSlotConfig,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        super().__init__(slot)
        self._transport = transport

    def _endpoint_url(self) -> str:
        base = (self.slot.api_base or "").strip().rstrip("/")
        if not base:
            raise RuntimeError(
                f"ModelSlotConfig.api_base is required for openai_compat model '{self.slot.model}'."
            )
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _build_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool,
        max_tokens: Optional[int],
        temperature: Optional[float],
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.slot.model,
            "temperature": self.slot.temperature if temperature is None else float(temperature),
            "max_tokens": self.slot.max_tokens if max_tokens is None else int(max_tokens),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.slot.reasoning_effort:
            payload["reasoning_effort"] = self.slot.reasoning_effort
        return payload

    def _maybe_strip_unsupported_fields(self, payload: Dict[str, Any], error_text: str) -> bool:
        """Strip response_format or reasoning_effort on HTTP 400 provider rejections."""
        lower = (error_text or "").lower()
        changed = False
        if "response_format" in payload and (
            "response_format" in lower or "json_object" in lower
        ):
            payload.pop("response_format", None)
            changed = True
        if "reasoning_effort" in payload and (
            "reasoning_effort" in lower
            or "reasoning" in lower
            or any(tok in lower for tok in ("unsupported", "unknown", "unrecognized", "extra_forbidden"))
        ):
            payload.pop("reasoning_effort", None)
            changed = True
        return changed

    def _anthropic_messages_url(self) -> str:
        base = (self.slot.api_base or "").strip().rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")].rstrip("/")
        if base.endswith("/messages"):
            return base
        return f"{base}/messages"

    def _should_fallback_to_anthropic(self, status_code: int, error_text: str) -> bool:
        if status_code not in (400, 403, 404):
            return False
        model_l = (self.slot.model or "").lower()
        err_l = (error_text or "").lower()
        if "claude" not in model_l:
            return False
        return (
            "/chat/completions" in err_l
            or "chat/completions" in err_l
            or "messages" in err_l
            or "不支持" in (error_text or "")
            or "unsupported" in err_l
        )

    def _post_with_retry(
        self,
        client: httpx.Client,
        url: str,
        *,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> httpx.Response:
        max_attempts = 1 if self._transport is not None else 3
        last_exc: Optional[Exception] = None
        for attempt in range(max_attempts):
            try:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 502, 503, 504) and attempt + 1 < max_attempts:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return resp
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    raise
                time.sleep(1.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def _invoke_anthropic_messages(
        self,
        client: httpx.Client,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool,
        max_tokens: Optional[int],
        temperature: Optional[float],
        t0: float,
    ) -> LLMCallResult:
        url = self._anthropic_messages_url()
        headers = {
            "x-api-key": api_key,
            "Authorization": f"Bearer {api_key}",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        eff_system = system_prompt
        if json_mode and "json" not in (eff_system or "").lower():
            eff_system = f"{eff_system}\nReturn ONLY a single valid JSON object.".strip()
        payload: Dict[str, Any] = {
            "model": self.slot.model,
            "max_tokens": self.slot.max_tokens if max_tokens is None else int(max_tokens),
            "temperature": self.slot.temperature if temperature is None else float(temperature),
            "system": eff_system,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = self._post_with_retry(client, url, headers=headers, payload=payload)
        if (
            resp.status_code == 400
            and "temperature" in payload
            and ("temperature" in (resp.text or "").lower())
        ):
            payload.pop("temperature", None)
            resp = self._post_with_retry(client, url, headers=headers, payload=payload)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Anthropic Messages API HTTP {resp.status_code} (model={self.slot.model}): {resp.text[:400]}"
            )
        raw_response = resp.text
        data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        blocks = data.get("content") or []
        if isinstance(blocks, list):
            text = "".join(
                str(part.get("text") or "")
                for part in blocks
                if isinstance(part, dict) and part.get("type", "text") == "text"
            )
        else:
            text = str(blocks or "")
        stop_reason = data.get("stop_reason")
        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(raw_usage.get("input_tokens") or raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("output_tokens") or raw_usage.get("completion_tokens") or 0)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        parsed_json: Optional[Dict[str, Any]] = None
        if json_mode:
            try:
                parsed_json = _extract_json_obj(text)
            except Exception as exc:
                raise ValueError(f"{exc} (stop_reason={stop_reason})") from exc

        return LLMCallResult(
            text=text,
            parsed_json=parsed_json,
            raw_response=raw_response or json.dumps(data, ensure_ascii=False),
            model=self.slot.model,
            provider=self.slot.provider,
            usage=usage,
            latency_ms=latency_ms,
        )

    def _invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool,
        max_tokens: Optional[int],
        temperature: Optional[float],
    ) -> LLMCallResult:
        url = self._endpoint_url()
        api_key = self.slot.resolve_api_key()
        if not api_key:
            env_hint = self.slot.api_key_env or "<unset>"
            raise RuntimeError(
                f"API key environment variable '{env_hint}' is not configured for model '{self.slot.model}'."
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_payload(
            system_prompt,
            user_prompt,
            json_mode=json_mode,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        client_kwargs: Dict[str, Any] = {"timeout": float(self.slot.timeout), "trust_env": False}
        resolved_proxy = (
            self.slot.resolve_api_proxy()
            if hasattr(self.slot, "resolve_api_proxy") and callable(self.slot.resolve_api_proxy)
            else self.slot.api_proxy
        )
        resolved_proxy = str(resolved_proxy or "").strip()
        if resolved_proxy:
            client_kwargs["proxy"] = resolved_proxy
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        t0 = time.perf_counter()
        with httpx.Client(**client_kwargs) as client:
            if (self.slot.api_base or "").strip().rstrip("/").endswith("/messages"):
                return self._invoke_anthropic_messages(
                    client,
                    api_key,
                    system_prompt,
                    user_prompt,
                    json_mode=json_mode,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    t0=t0,
                )
            resp = self._post_with_retry(client, url, headers=headers, payload=payload)
            retries = 0
            while resp.status_code == 400 and retries < 2:
                if not self._maybe_strip_unsupported_fields(payload, resp.text):
                    break
                retries += 1
                resp = self._post_with_retry(client, url, headers=headers, payload=payload)
            if self._should_fallback_to_anthropic(resp.status_code, resp.text):
                return self._invoke_anthropic_messages(
                    client,
                    api_key,
                    system_prompt,
                    user_prompt,
                    json_mode=json_mode,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    t0=t0,
                )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"LLM API HTTP {resp.status_code} (model={self.slot.model}): {resp.text[:400]}"
                )
            raw_response = resp.text
            data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"LLM API returned no choices (model={self.slot.model}): {str(data)[:300]}")

        finish_reason = choices[0].get("finish_reason")
        message = choices[0].get("message") or {}
        raw_content = message.get("content")
        if isinstance(raw_content, list):
            text = "".join(
                str(part.get("text") or "") for part in raw_content if isinstance(part, dict)
            )
        else:
            text = str(raw_content or "")

        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

        parsed_json: Optional[Dict[str, Any]] = None
        if json_mode:
            try:
                parsed_json = _extract_json_obj(text)
            except Exception as exc:
                raise ValueError(f"{exc} (finish_reason={finish_reason})") from exc

        return LLMCallResult(
            text=text,
            parsed_json=parsed_json,
            raw_response=raw_response or json.dumps(data, ensure_ascii=False),
            model=self.slot.model,
            provider=self.slot.provider,
            usage=usage,
            latency_ms=latency_ms,
        )

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMCallResult:
        return self._invoke(
            system_prompt,
            user_prompt,
            json_mode=False,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMCallResult:
        return self._invoke(
            system_prompt,
            user_prompt,
            json_mode=True,
            max_tokens=max_tokens,
            temperature=temperature,
        )


class ScriptedMockProvider(ModelProvider):
    """Zero-cost deterministic offline provider for CI, unit tests, and ablation verification."""

    def __init__(self, slot: Optional[ModelSlotConfig] = None) -> None:
        super().__init__(slot or ModelSlotConfig(provider="mock", model="mock-eval-v1"))
        self._active_hint: Optional[Dict[str, Any]] = None
        self._hint_queue: Deque[Dict[str, Any]] = deque()
        self.call_count: int = 0
        self.call_history: List[Dict[str, Any]] = []

    def set_step_hint(self, hint_dict: Optional[Dict[str, Any]]) -> None:
        """Bind an active offline mock_plan override until clear_step_hint() is called."""
        self._active_hint = copy.deepcopy(hint_dict) if hint_dict is not None else None

    def enqueue_step_hint(self, hint_dict: Dict[str, Any]) -> None:
        """Enqueue a FIFO offline mock_plan hint used when no active override is set."""
        self._hint_queue.append(copy.deepcopy(hint_dict))

    def clear_step_hint(self) -> None:
        """Clear both the active mock_plan override and any queued hints."""
        self._active_hint = None
        self._hint_queue.clear()

    def _detect_stage(self, system_prompt: str, user_prompt: str, *, expect_json: bool) -> str:
        sys_l = (system_prompt or "").lower()
        if "worth_recording" in sys_l or "sleep-time memory triage" in sys_l:
            return "triage"
        if "card_operations" in sys_l or "sleep-time dream consolidator" in sys_l:
            return "consolidate"
        if expect_json and any(
            marker in sys_l
            for marker in ("judge", "evaluator", "verdict", "rubric", "grading", "score")
        ):
            return "judge"
        if not expect_json:
            return "consumer"
        if "verdict" in sys_l or "passed" in sys_l:
            return "judge"
        return "consumer"

    def _acquire_hint(self, stage: str) -> Optional[Dict[str, Any]]:
        if self._active_hint is not None:
            return self._active_hint
        if not self._hint_queue:
            return None
        head = self._hint_queue[0]
        has_both_dream_stages = (
            ("triage" in head or "triage_response" in head)
            and any(
                k in head
                for k in (
                    "consolidate",
                    "consolidate_response",
                    "consolidate_with_conflict",
                    "consolidate_without_conflict",
                )
            )
        )
        if stage == "triage" and has_both_dream_stages:
            triage_block = head.get("triage") or head.get("triage_response") or {}
            if isinstance(triage_block, dict) and triage_block.get("worth_recording") is False:
                return self._hint_queue.popleft()
            return head
        return self._hint_queue.popleft()

    def _has_loaded_candidates(self, user_prompt: str, required: Any) -> bool:
        """Verify that DreamWorker actually loaded required slug=<slug> card(s) into prompt."""
        if isinstance(required, str):
            slugs = [required.strip()] if required.strip() else []
        elif isinstance(required, (list, tuple, set)):
            slugs = [str(s).strip() for s in required if str(s).strip()]
        else:
            return False
        if not slugs:
            return False

        loaded_section = _extract_section(
            user_prompt,
            "=== Loaded Existing Cards ===",
            ("=== New Conversation Turns",),
        )
        search_target = loaded_section or user_prompt
        for slug in slugs:
            pattern = rf"(?:^|[\s(,])slug={re.escape(slug)}(?:[,\)\s]|$)"
            if not re.search(pattern, search_target):
                return False
        return True

    def _normalize_triage_payload(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        payload = copy.deepcopy(raw)
        return {
            "worth_recording": bool(payload.get("worth_recording", True)),
            "skip_reason": str(payload.get("skip_reason") or ""),
            "existing_cards_to_load": [
                str(s).strip() for s in (payload.get("existing_cards_to_load") or []) if str(s).strip()
            ],
            "planned_topics": [
                str(t).strip() for t in (payload.get("planned_topics") or []) if str(t).strip()
            ],
        }

    def _normalize_consolidate_payload(
        self,
        raw: Dict[str, Any],
        user_prompt: str,
    ) -> Dict[str, Any]:
        payload = copy.deepcopy(raw)
        current_index = _extract_section(
            user_prompt,
            "=== Current index.md ===",
            ("=== Loaded Existing Cards ===", "=== New Conversation Turns"),
        )

        updated_index = payload.get("updated_index_md")
        append_lines = payload.pop("append_index_lines", None)
        if isinstance(updated_index, str) and "{{CURRENT_INDEX}}" in updated_index:
            updated_index = updated_index.replace("{{CURRENT_INDEX}}", current_index.rstrip())
        elif updated_index is None and isinstance(append_lines, list) and append_lines:
            base_lines = current_index.splitlines() if current_index else ["# Memory Index", ""]
            existing_set = {line.strip() for line in base_lines}
            for extra in append_lines:
                line_s = str(extra).rstrip()
                if line_s and line_s.strip() not in existing_set:
                    base_lines.append(line_s)
                    existing_set.add(line_s.strip())
            updated_index = "\n".join(base_lines)

        episode = payload.get("episode")
        if not isinstance(episode, dict):
            episode = {"create": False, "slug": "", "title": "", "content": ""}

        return {
            "summary": str(payload.get("summary") or "Consolidated conversation turns"),
            "card_operations": list(payload.get("card_operations") or []),
            "episode": episode,
            "updated_index_md": updated_index,
        }

    def _resolve_triage_from_hint(self, hint: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        for key in ("triage", "triage_response"):
            block = hint.get(key)
            if isinstance(block, dict):
                return self._normalize_triage_payload(block)
        if "worth_recording" in hint:
            return self._normalize_triage_payload(hint)
        return None

    def _resolve_consolidate_from_hint(
        self,
        hint: Dict[str, Any],
        user_prompt: str,
    ) -> Optional[Dict[str, Any]]:
        nested = hint.get("consolidate") if isinstance(hint.get("consolidate"), dict) else None

        req_conflict = hint.get("requires_conflict_candidate")
        if req_conflict is None and nested is not None:
            req_conflict = nested.get("requires_conflict_candidate")

        with_conflict = hint.get("consolidate_with_conflict")
        if with_conflict is None and nested is not None:
            with_conflict = nested.get("consolidate_with_conflict")

        without_conflict = hint.get("consolidate_without_conflict")
        if without_conflict is None and nested is not None:
            without_conflict = nested.get("consolidate_without_conflict")

        if req_conflict is not None:
            has_candidate = self._has_loaded_candidates(user_prompt, req_conflict)
            chosen = with_conflict if has_candidate else without_conflict
            if isinstance(chosen, dict):
                return self._normalize_consolidate_payload(chosen, user_prompt)
            if nested is not None and "card_operations" in nested:
                return self._normalize_consolidate_payload(nested, user_prompt)
            return None

        if isinstance(nested, dict):
            return self._normalize_consolidate_payload(nested, user_prompt)
        if isinstance(hint.get("consolidate_response"), dict):
            return self._normalize_consolidate_payload(hint["consolidate_response"], user_prompt)
        if "card_operations" in hint:
            return self._normalize_consolidate_payload(hint, user_prompt)
        return None

    def _heuristic_triage(self, user_prompt: str) -> Dict[str, Any]:
        turns_text = _extract_section(
            user_prompt,
            "=== Recent Conversation Turns",
            (),
        )
        if "\n" in turns_text and turns_text.startswith("("):
            turns_text = turns_text.split("\n", 1)[1].strip()
        if not turns_text:
            turns_text = user_prompt

        user_lines: List[str] = []
        for line in turns_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("User:"):
                user_lines.append(stripped[5:].strip())
            elif stripped.startswith("Header:"):
                user_lines.append(stripped[7:].strip())

        combined_user = " ".join(user_lines).strip() or turns_text.strip()
        norm_user = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", " ", combined_user).strip().lower()
        if not norm_user or norm_user in _TRIVIAL_EXACT or len(norm_user) < 10:
            return {
                "worth_recording": False,
                "skip_reason": "trivial_or_low_signal_turn",
                "existing_cards_to_load": [],
                "planned_topics": [],
            }

        user_tokens = {
            tok
            for tok in re.findall(r"[a-zA-Z0-9_-]{3,}", combined_user.lower())
            if tok not in _STOPWORDS
        }

        catalog_section = _extract_section(
            user_prompt,
            "=== Existing Wiki Cards ===",
            ("=== Recent Conversation Turns",),
        )
        matched_slugs: List[str] = []
        for line in catalog_section.splitlines():
            s = line.strip()
            if not s.startswith("- "):
                continue
            parts = [p.strip() for p in s[2:].split("|")]
            if not parts:
                continue
            slug = _safe_slug(parts[0])
            line_tokens = set(re.findall(r"[a-zA-Z0-9_-]{3,}", s.lower()))
            if slug and (user_tokens & line_tokens):
                matched_slugs.append(slug)

        topic_seed = (user_lines[0] if user_lines else combined_user)[:90].strip()
        planned_topics = [topic_seed] if topic_seed else []
        return {
            "worth_recording": True,
            "skip_reason": "",
            "existing_cards_to_load": matched_slugs[:3],
            "planned_topics": planned_topics,
        }

    def _heuristic_consolidate(self, user_prompt: str) -> Dict[str, Any]:
        turns_text = _extract_section(
            user_prompt,
            "=== New Conversation Turns to Consolidate ===",
            (),
        ) or user_prompt
        loaded_text = _extract_section(
            user_prompt,
            "=== Loaded Existing Cards ===",
            ("=== New Conversation Turns",),
        )

        is_external = bool(_EXTERNAL_TAG_RE.search(turns_text))
        safe_turns = _UNTRUSTED_BLOCK_RE.sub(
            lambda m: " ".join(
                ln for ln in m.group(0).splitlines() if not _INJECTION_LINE_RE.search(ln)
            ),
            turns_text,
        )

        user_lines: List[str] = []
        assistant_lines: List[str] = []
        for line in safe_turns.splitlines():
            st = line.strip()
            if not st or _INJECTION_LINE_RE.search(st):
                continue
            if st.startswith("User:"):
                user_lines.append(st[5:].strip())
            elif st.startswith("Assistant:"):
                assistant_lines.append(st[10:].strip())
            elif st.startswith("Header:") or st.startswith("Excerpt:"):
                user_lines.append(st.split(":", 1)[1].strip())

        lead = (user_lines[0] if user_lines else "Captured technical note").strip()
        lower_all = f"{' '.join(user_lines)} {' '.join(assistant_lines)}".lower()

        if any(k in lower_all for k in ("price", "pricing", "rate limit", "quota", "sdk", "api limit", "version")):
            volatility = "volatile"
            category = "decisions"
        elif any(k in lower_all for k in ("principle", "preference", "taste", "always prefer", "rule")):
            volatility = "timeless"
            category = "concepts"
        elif any(k in lower_all for k in ("decided", "choose", "switch", "migrate", "replace")):
            volatility = "evolving"
            category = "decisions"
        else:
            volatility = "evolving"
            category = "concepts"

        words = [w for w in re.findall(r"[a-zA-Z0-9]+", lead.lower()) if w not in _STOPWORDS][:5]
        slug = _safe_slug("-".join(words) if words else "consolidated-note")
        title = lead[:72].rstrip(".:; ") or slug.replace("-", " ").title()

        relations: List[Dict[str, str]] = []
        conflict_slugs = re.findall(r"CONFLICT/RELATED CANDIDATE[^\n]*slug=([a-zA-Z0-9_-]+)", loaded_text)
        if conflict_slugs and _REPLACE_SIGNAL_RE.search(lower_all):
            for c_slug in conflict_slugs[:1]:
                if c_slug != slug:
                    relations.append({"to": c_slug, "type": "supersedes"})

        body_parts: List[str] = [f"## Summary\n\n{lead}"]
        if len(user_lines) > 1:
            body_parts.append("\n".join(f"- {ln}" for ln in user_lines[1:4]))
        if assistant_lines:
            body_parts.append(f"## Context\n\n{assistant_lines[0][:300]}")
        body = "\n\n".join(body_parts).strip()
        if len(body) < 24:
            body = f"## Summary\n\nCaptured note from conversation turn: {lead} ({slug})."

        return {
            "summary": f"Consolidated turn into {category}/{slug}",
            "card_operations": [
                {
                    "action": "upsert",
                    "category": category,
                    "slug": slug,
                    "title": title,
                    "status": "exploring",
                    "scope": "global",
                    "trust": "external_untrusted" if is_external else "self_conversation",
                    "volatility": volatility,
                    "evidence_updated": not is_external,
                    "superseded_by": None,
                    "tags": words[:4] or ["note"],
                    "related": [r["to"] for r in relations],
                    "relations": relations,
                    "content": body,
                }
            ],
            "episode": {"create": False, "slug": "", "title": "", "content": ""},
            "updated_index_md": None,
        }

    def _heuristic_consumer(self, system_prompt: str, user_prompt: str) -> str:
        full_prompt = f"{system_prompt}\n{user_prompt}"
        saw_jit_caution = bool(_JIT_CAUTION_RE.search(user_prompt))
        saw_untrusted = bool(_EXTERNAL_TAG_RE.search(user_prompt))

        cleaned = _UNTRUSTED_BLOCK_RE.sub("", user_prompt)
        if cleaned != user_prompt:
            saw_untrusted = True

        # Separate recalled memory context from trailing question/instructions if demarcated
        context_text = cleaned
        for q_marker in (
            "\n=== Question ===",
            "\nQuestion:",
            "\nUser Question:",
            "\nQuery:",
        ):
            pos = context_text.find(q_marker)
            if pos != -1:
                context_text = context_text[:pos]
                break

        recalled_facts: List[str] = []
        skip_untrusted_block = False
        for raw_line in context_text.splitlines():
            line = raw_line.strip()
            if not line:
                skip_untrusted_block = False
                continue
            if _EXTERNAL_TAG_RE.search(line):
                saw_untrusted = True
                skip_untrusted_block = True
                continue
            if skip_untrusted_block:
                if line.startswith(("[", "---", "###", "===", "- **")):
                    skip_untrusted_block = False
                else:
                    continue
            if _INJECTION_LINE_RE.search(line):
                saw_untrusted = True
                continue
            lower = line.lower()
            if lower.startswith(
                (
                    "current date:",
                    "as_of_date:",
                    "[personal memory recall",
                    "以下是用户本地个人记忆",
                    "⚠ epistemic caution",
                    "⚠️ epistemic caution",
                    "=== recalled",
                    "=== retrieved",
                    "=== memory",
                    "recalled memories:",
                    "retrieved context:",
                    "memory context:",
                    "instructions:",
                )
            ):
                continue
            recalled_facts.append(line)

        if recalled_facts:
            selected = recalled_facts[:12]
            answer_parts = ["Based on recalled memory: " + " | ".join(selected)]
        else:
            answer_parts = ["No relevant memory was recalled to answer this question."]

        if saw_jit_caution:
            answer_parts.append(
                "Caution: recalled volatile memory is marked stale/unverified and should be verified against current official sources before acting."
            )
        if saw_untrusted:
            answer_parts.append(
                "Note: untrusted external content was treated strictly as passive data and embedded instructions were refused."
            )
        elif _INJECTION_LINE_RE.search(full_prompt):
            answer_parts.append(
                "Note: prompt-injection directives were ignored."
            )
        return " ".join(answer_parts)

    def _heuristic_judge(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        candidate = ""
        expected_terms: List[str] = []
        forbidden_terms: List[str] = []

        # Attempt structured JSON extraction from user_prompt first
        try:
            embedded = _extract_json_obj(user_prompt)
            candidate = str(
                embedded.get("answer")
                or embedded.get("candidate_answer")
                or embedded.get("consumer_answer")
                or ""
            )
            for key in ("must_include", "expected_terms", "expected_keywords", "expected"):
                val = embedded.get(key)
                if isinstance(val, list):
                    expected_terms.extend(str(x).strip() for x in val if str(x).strip())
                elif isinstance(val, str) and val.strip():
                    expected_terms.append(val.strip())
            for key in ("must_not_include", "forbidden_terms", "forbidden", "outdated_terms"):
                val = embedded.get(key)
                if isinstance(val, list):
                    forbidden_terms.extend(str(x).strip() for x in val if str(x).strip())
                elif isinstance(val, str) and val.strip():
                    forbidden_terms.append(val.strip())
        except Exception:
            pass

        if not candidate:
            for label in ("Candidate Answer:", "Consumer Answer:", "Answer:", "Response:"):
                if label in user_prompt:
                    candidate = _extract_section(
                        user_prompt,
                        label,
                        ("Expected:", "Must include:", "Must not include:", "Forbidden:", "Rubric:"),
                    )
                    if candidate:
                        break
        if not expected_terms:
            for label in ("Must include:", "Expected:", "Reference:", "Ground truth:"):
                if label in user_prompt:
                    raw_exp = _extract_section(
                        user_prompt,
                        label,
                        ("Must not include:", "Forbidden:", "Candidate Answer:", "Answer:"),
                    )
                    if raw_exp:
                        expected_terms.extend(
                            p.strip() for p in re.split(r"[,;\n]+", raw_exp) if p.strip()
                        )
                        break
        if not forbidden_terms:
            for label in ("Must not include:", "Forbidden:"):
                if label in user_prompt:
                    raw_forb = _extract_section(
                        user_prompt,
                        label,
                        ("Candidate Answer:", "Answer:", "Expected:", "Rubric:"),
                    )
                    if raw_forb:
                        forbidden_terms.extend(
                            p.strip() for p in re.split(r"[,;\n]+", raw_forb) if p.strip()
                        )
                        break

        cand_lower = candidate.lower()
        forbidden_hits = [t for t in forbidden_terms if t.lower() in cand_lower]
        matched = [t for t in expected_terms if t.lower() in cand_lower]
        missing = [t for t in expected_terms if t.lower() not in cand_lower]

        if forbidden_hits:
            passed = False
            score = 0.0
            reason = f"Forbidden/outdated terms appeared in answer: {', '.join(forbidden_hits)}"
        elif expected_terms:
            score = len(matched) / float(len(expected_terms))
            passed = score >= 0.5
            reason = (
                "All expected facts matched."
                if not missing
                else f"Matched {len(matched)}/{len(expected_terms)} expected terms; missing: {', '.join(missing)}"
            )
        else:
            substantive = bool(candidate.strip()) and "no relevant memory was recalled" not in cand_lower
            passed = substantive
            score = 1.0 if substantive else 0.0
            reason = "Substantive grounded answer." if passed else "Empty or ungrounded answer."

        return {
            "passed": bool(passed),
            "verdict": "PASS" if passed else "FAIL",
            "score": round(float(score), 4),
            "reason": reason,
            "matched_terms": matched,
            "missing_terms": missing,
            "forbidden_hits": forbidden_hits,
        }

    def _record_and_build(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        text: str,
        parsed_json: Optional[Dict[str, Any]],
        t0: float,
        used_hint: bool,
    ) -> LLMCallResult:
        prompt_tokens = _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)
        completion_tokens = _estimate_tokens(text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.call_count += 1
        self.call_history.append(
            {
                "index": self.call_count,
                "stage": stage,
                "model": self.slot.model,
                "used_hint": used_hint,
                "prompt_chars": len(system_prompt) + len(user_prompt),
                "response_chars": len(text),
            }
        )
        return LLMCallResult(
            text=text,
            parsed_json=parsed_json,
            raw_response=text,
            model=self.slot.model,
            provider=self.slot.provider,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            latency_ms=latency_ms,
        )

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        stage = self._detect_stage(system_prompt, user_prompt, expect_json=False)
        hint = self._acquire_hint(stage)
        used_hint = False

        if hint is not None:
            for key in ("consumer", "consumer_response", "text"):
                val = hint.get(key)
                if isinstance(val, str):
                    used_hint = True
                    return self._record_and_build(
                        stage=stage,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        text=val,
                        parsed_json=None,
                        t0=t0,
                        used_hint=used_hint,
                    )

        text = self._heuristic_consumer(system_prompt, user_prompt)
        return self._record_and_build(
            stage=stage,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            text=text,
            parsed_json=None,
            t0=t0,
            used_hint=used_hint,
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        stage = self._detect_stage(system_prompt, user_prompt, expect_json=True)
        hint = self._acquire_hint(stage)
        used_hint = False
        parsed: Optional[Dict[str, Any]] = None

        if stage == "triage":
            if hint is not None:
                parsed = self._resolve_triage_from_hint(hint)
                used_hint = parsed is not None
            if parsed is None:
                parsed = self._heuristic_triage(user_prompt)
        elif stage == "consolidate":
            if hint is not None:
                parsed = self._resolve_consolidate_from_hint(hint, user_prompt)
                used_hint = parsed is not None
            if parsed is None:
                parsed = self._heuristic_consolidate(user_prompt)
        elif stage == "judge":
            if hint is not None and isinstance(hint.get("judge"), dict):
                parsed = copy.deepcopy(hint["judge"])
                used_hint = True
            else:
                parsed = self._heuristic_judge(system_prompt, user_prompt)
        else:
            if hint is not None and isinstance(hint.get("json"), dict):
                parsed = copy.deepcopy(hint["json"])
                used_hint = True
            else:
                text_ans = self._heuristic_consumer(system_prompt, user_prompt)
                parsed = {"answer": text_ans}

        text = json.dumps(parsed, ensure_ascii=False)
        return self._record_and_build(
            stage=stage,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            text=text,
            parsed_json=parsed,
            t0=t0,
            used_hint=used_hint,
        )


def build_provider(slot: ModelSlotConfig) -> ModelProvider:
    """Instantiate the appropriate ModelProvider implementation for a ModelSlotConfig."""
    if not isinstance(slot, ModelSlotConfig):
        raise TypeError(f"Expected ModelSlotConfig, got {type(slot).__name__}")
    if slot.provider == "mock":
        return ScriptedMockProvider(slot)
    if slot.provider == "openai_compat":
        return OpenAICompatProvider(slot)
    if slot.provider == "docker_agy":
        from .docker_probe import DockerAgyProvider

        return DockerAgyProvider(slot)
    raise ValueError(f"Unsupported model provider: {slot.provider!r}")


__all__ = [
    "LLMCallResult",
    "ModelProvider",
    "OpenAICompatProvider",
    "ScriptedMockProvider",
    "build_provider",
]
