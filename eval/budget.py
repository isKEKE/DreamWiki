"""Real-time LLM cost estimation (including Gemini thinking tokens) and hard budget circuit-breaker."""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Tuple

VALID_PRICING_TIERS: Tuple[str, ...] = ("off_peak", "peak")

# Pricing rates in USD per 1,000,000 tokens (peak and off_peak).
# For Gemini models, hidden thinking tokens (total_tokens - prompt_tokens - completion_tokens)
# are billed at the output rate via billable_output = max(completion_tokens, total_tokens - prompt_tokens).
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, Dict[str, float]]] = {
    # Gemini 4 & 2.5
    "gemini-4-hydrogen": {
        "peak": {"input": 1.50, "output": 7.50},
        "off_peak": {"input": 1.50, "output": 7.50},
    },
    "gemini-4-neon": {
        "peak": {"input": 3.00, "output": 15.00},
        "off_peak": {"input": 3.00, "output": 15.00},
    },
    "gemini-2.5-flash": {
        "peak": {"input": 0.30, "output": 2.50},
        "off_peak": {"input": 0.30, "output": 2.50},
    },
    "gemini-2.5-pro": {
        "peak": {"input": 1.25, "output": 10.00},
        "off_peak": {"input": 1.25, "output": 10.00},
    },
    # DeepSeek (50% off-peak discount)
    "deepseek-v4.1-flash": {
        "peak": {"input": 0.30, "output": 1.20},
        "off_peak": {"input": 0.15, "output": 0.60},
    },
    "deepseek-chat": {
        "peak": {"input": 0.30, "output": 1.20},
        "off_peak": {"input": 0.15, "output": 0.60},
    },
    # Qwen
    "qwen4-max": {
        "peak": {"input": 1.50, "output": 4.50},
        "off_peak": {"input": 1.50, "output": 4.50},
    },
    "qwen-max": {
        "peak": {"input": 1.50, "output": 4.50},
        "off_peak": {"input": 1.50, "output": 4.50},
    },
    "qwen-plus": {
        "peak": {"input": 0.40, "output": 1.20},
        "off_peak": {"input": 0.40, "output": 1.20},
    },
    # OpenAI
    "gpt-4.1": {
        "peak": {"input": 2.00, "output": 8.00},
        "off_peak": {"input": 2.00, "output": 8.00},
    },
    "gpt-4.1-mini": {
        "peak": {"input": 0.40, "output": 1.60},
        "off_peak": {"input": 0.40, "output": 1.60},
    },
    # Claude
    "claude-haiku-5-5": {
        "peak": {"input": 0.10, "output": 0.50},
        "off_peak": {"input": 0.10, "output": 0.50},
    },
    "claude-sonnet-5-5": {
        "peak": {"input": 2.00, "output": 10.00},
        "off_peak": {"input": 2.00, "output": 10.00},
    },
    "claude-opus-5-5": {
        "peak": {"input": 5.00, "output": 25.00},
        "off_peak": {"input": 5.00, "output": 25.00},
    },
    # Zero-cost offline / local probe drivers
    "mock": {
        "peak": {"input": 0.0, "output": 0.0},
        "off_peak": {"input": 0.0, "output": 0.0},
    },
    "docker_agy": {
        "peak": {"input": 0.0, "output": 0.0},
        "off_peak": {"input": 0.0, "output": 0.0},
    },
}

_FALLBACK_UNKNOWN_RATES: Dict[str, float] = {"input": 2.00, "output": 10.00}
_MODEL_ALIASES: Dict[str, str] = {
    "deepseek-flash": "deepseek-v4.1-flash",
    "docker-agy": "docker_agy",
    "agy": "docker_agy",
}
_ORDERED_PRICING_KEYS: Tuple[str, ...] = tuple(
    sorted(
        (k for k in MODEL_PRICING_USD_PER_1M if k not in ("mock", "docker_agy")),
        key=len,
        reverse=True,
    )
)


def normalize_pricing_tier(pricing_tier: Optional[str]) -> str:
    """Normalize pricing tier into 'off_peak' or 'peak'."""
    raw = str(pricing_tier or "off_peak").strip().lower().replace("-", "_")
    if raw == "peak":
        return "peak"
    return "off_peak"


def infer_account_key(model: str, explicit_account_key: str = "") -> str:
    """Resolve an explicit account key or infer the billing family from a model identifier."""
    explicit = str(explicit_account_key or "").strip().lower()
    if explicit:
        return explicit
    norm = str(model or "").strip().lower()
    if "/" in norm:
        norm = norm.split("/")[-1]
    if not norm or norm == "mock" or norm.startswith(("mock-", "mock_")):
        return "mock"
    if norm in ("docker_agy", "docker-agy", "agy") or norm.startswith(("docker_agy", "docker-agy", "agy-")):
        return "docker_agy"
    if "gemini" in norm:
        return "gemini"
    if "deepseek" in norm:
        return "deepseek"
    if "qwen" in norm:
        return "qwen"
    if "claude" in norm:
        return "claude"
    if norm.startswith(("gpt-", "o1", "o3", "o4")) or "openai" in norm:
        return "openai"
    return "other"


def resolve_model_pricing(
    model: str,
    pricing_tier: str = "off_peak",
) -> Tuple[str, float, float, bool]:
    """Resolve (matched_model, input_usd_per_1m, output_usd_per_1m, pricing_known)."""
    tier = normalize_pricing_tier(pricing_tier)
    raw = str(model or "").strip().lower()
    norm = raw.split("/")[-1] if "/" in raw else raw

    if not norm or norm == "mock" or norm.startswith(("mock-", "mock_")):
        rates = MODEL_PRICING_USD_PER_1M["mock"][tier]
        return "mock", float(rates["input"]), float(rates["output"]), True

    if norm in ("docker_agy", "docker-agy", "agy") or norm.startswith(("docker_agy", "docker-agy", "agy-")):
        rates = MODEL_PRICING_USD_PER_1M["docker_agy"][tier]
        return "docker_agy", float(rates["input"]), float(rates["output"]), True

    if norm in _MODEL_ALIASES:
        alias = _MODEL_ALIASES[norm]
        rates = MODEL_PRICING_USD_PER_1M[alias][tier]
        return alias, float(rates["input"]), float(rates["output"]), True

    if norm in MODEL_PRICING_USD_PER_1M:
        rates = MODEL_PRICING_USD_PER_1M[norm][tier]
        return norm, float(rates["input"]), float(rates["output"]), True

    for key in _ORDERED_PRICING_KEYS:
        if norm.startswith(key) or key in norm:
            rates = MODEL_PRICING_USD_PER_1M[key][tier]
            return key, float(rates["input"]), float(rates["output"]), True

    return (
        "unknown",
        float(_FALLBACK_UNKNOWN_RATES["input"]),
        float(_FALLBACK_UNKNOWN_RATES["output"]),
        False,
    )


def estimate_call_cost_usd(
    model: str,
    usage: Optional[Dict[str, Any]],
    pricing_tier: str = "off_peak",
) -> Dict[str, Any]:
    """Compute per-call USD cost estimate, billing Gemini hidden thinking tokens as output."""
    tier = normalize_pricing_tier(pricing_tier)
    model_str = str(model or "").strip()
    matched_key, input_rate, output_rate, pricing_known = resolve_model_pricing(model_str, tier)

    raw_usage = usage if isinstance(usage, dict) else {}
    prompt_tokens = max(0, int(raw_usage.get("prompt_tokens") or 0))
    completion_tokens = max(0, int(raw_usage.get("completion_tokens") or 0))
    raw_total = int(raw_usage.get("total_tokens") or 0)
    total_tokens = max(raw_total, prompt_tokens + completion_tokens) if raw_total > 0 else (prompt_tokens + completion_tokens)

    is_gemini = "gemini" in model_str.lower() or "gemini" in matched_key
    if is_gemini:
        billable_output_tokens = max(completion_tokens, max(0, total_tokens - prompt_tokens))
    else:
        billable_output_tokens = completion_tokens

    thinking_tokens = max(0, billable_output_tokens - completion_tokens)
    input_cost = (prompt_tokens / 1_000_000.0) * input_rate
    output_cost = (billable_output_tokens / 1_000_000.0) * output_rate
    total_cost = input_cost + output_cost

    return {
        "model": model_str,
        "matched_pricing_model": matched_key,
        "pricing_tier": tier,
        "pricing_known": pricing_known,
        "input_rate_per_1m": input_rate,
        "output_rate_per_1m": output_rate,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "billable_output_tokens": billable_output_tokens,
        "thinking_tokens": thinking_tokens,
        "input_cost_usd": round(input_cost, 8),
        "output_cost_usd": round(output_cost, 8),
        "cost_usd": round(total_cost, 8),
        "total_usd": round(total_cost, 8),
    }


class BudgetExceededError(RuntimeError):
    """Structured hard-stop error raised when cumulative spend exceeds configured budget limits."""

    def __init__(
        self,
        message: str,
        *,
        scope: str = "total",
        account_key: str = "",
        spent_usd: float = 0.0,
        limit_usd: float = 0.0,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.scope = str(scope or "total")
        self.account_key = str(account_key or "")
        self.spent_usd = float(spent_usd)
        self.limit_usd = float(limit_usd)
        self.summary = dict(summary) if isinstance(summary, dict) else {}


def _exceeds_limit(spent: float, limit: float) -> bool:
    if limit <= 0.0:
        return spent > 1e-12
    return spent >= (limit - 1e-12)


class BudgetTracker:
    """Thread-safe real-time LLM cost tracker with global and per-account hard circuit-breakers."""

    def __init__(
        self,
        max_budget_usd: Optional[float] = None,
        pricing_tier: str = "off_peak",
        per_account_limits: Optional[Dict[str, float]] = None,
    ) -> None:
        self.max_budget_usd: Optional[float] = (
            None if max_budget_usd is None else max(0.0, float(max_budget_usd))
        )
        self.pricing_tier: str = normalize_pricing_tier(pricing_tier)
        self.per_account_limits: Dict[str, float] = {}
        if isinstance(per_account_limits, dict):
            for k, v in per_account_limits.items():
                key = str(k or "").strip().lower()
                if key and v is not None:
                    self.per_account_limits[key] = max(0.0, float(v))

        self._lock = threading.RLock()
        self._total_usd: float = 0.0
        self._call_count: int = 0
        self._by_model: Dict[str, Dict[str, Any]] = {}
        self._by_stage: Dict[str, Dict[str, Any]] = {}
        self._by_account: Dict[str, Dict[str, Any]] = {}
        self._source_event_ids: List[str] = []
        self._halted: bool = False
        self._halt_reason: str = ""

    def _new_bucket(self) -> Dict[str, Any]:
        return {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "billable_output_tokens": 0,
            "thinking_tokens": 0,
            "input_cost_usd": 0.0,
            "output_cost_usd": 0.0,
            "cost_usd": 0.0,
            "event_ids": [],
        }

    def _accumulate_bucket(
        self,
        bucket: Dict[str, Any],
        est: Dict[str, Any],
        event_id: str,
    ) -> None:
        bucket["calls"] += 1
        bucket["prompt_tokens"] += int(est["prompt_tokens"])
        bucket["completion_tokens"] += int(est["completion_tokens"])
        bucket["total_tokens"] += int(est["total_tokens"])
        bucket["billable_output_tokens"] += int(est["billable_output_tokens"])
        bucket["thinking_tokens"] += int(est["thinking_tokens"])
        bucket["input_cost_usd"] += float(est["input_cost_usd"])
        bucket["output_cost_usd"] += float(est["output_cost_usd"])
        bucket["cost_usd"] += float(est["cost_usd"])
        if event_id and event_id not in bucket["event_ids"]:
            bucket["event_ids"].append(event_id)

    def record_call(
        self,
        model: str,
        usage: Optional[Dict[str, Any]],
        stage: str,
        account_key: str = "",
        event_id: str = "",
    ) -> Dict[str, Any]:
        """Record one completed LLM call and return its structured cost breakdown."""
        est = estimate_call_cost_usd(model, usage, pricing_tier=self.pricing_tier)
        model_key = str(model or est["matched_pricing_model"] or "unknown").strip() or "unknown"
        stage_key = str(stage or "unknown").strip().lower() or "unknown"
        acct_key = infer_account_key(model_key, account_key)
        eid = str(event_id or "").strip()

        with self._lock:
            self._call_count += 1
            self._total_usd += float(est["cost_usd"])
            if eid and eid not in self._source_event_ids:
                self._source_event_ids.append(eid)

            m_bucket = self._by_model.setdefault(model_key, self._new_bucket())
            self._accumulate_bucket(m_bucket, est, eid)

            s_bucket = self._by_stage.setdefault(stage_key, self._new_bucket())
            self._accumulate_bucket(s_bucket, est, eid)

            a_bucket = self._by_account.setdefault(acct_key, self._new_bucket())
            self._accumulate_bucket(a_bucket, est, eid)

        result = dict(est)
        result["stage"] = stage_key
        result["account_key"] = acct_key
        if eid:
            result["event_id"] = eid
        return result

    def check_budget(self, account_key: str = "") -> None:
        """Raise BudgetExceededError immediately if global or per-account USD cap is reached."""
        norm_acct = str(account_key or "").strip().lower()
        with self._lock:
            if self.max_budget_usd is not None and _exceeds_limit(self._total_usd, self.max_budget_usd):
                reason = (
                    f"Global budget limit reached: spent=${self._total_usd:.6f} >= "
                    f"limit=${self.max_budget_usd:.6f} (pricing_tier={self.pricing_tier})"
                )
                self._halted = True
                self._halt_reason = reason
                raise BudgetExceededError(
                    reason,
                    scope="total",
                    account_key=norm_acct,
                    spent_usd=round(self._total_usd, 6),
                    limit_usd=round(self.max_budget_usd, 6),
                    summary=self.summary(),
                )

            accounts_to_check: List[str]
            if norm_acct:
                accounts_to_check = [norm_acct] if norm_acct in self.per_account_limits else []
            else:
                accounts_to_check = sorted(self.per_account_limits.keys())

            for acct in accounts_to_check:
                limit = self.per_account_limits[acct]
                spent = float((self._by_account.get(acct) or {}).get("cost_usd", 0.0))
                if _exceeds_limit(spent, limit):
                    reason = (
                        f"Account '{acct}' budget limit reached: spent=${spent:.6f} >= "
                        f"limit=${limit:.6f} (pricing_tier={self.pricing_tier})"
                    )
                    self._halted = True
                    self._halt_reason = reason
                    raise BudgetExceededError(
                        reason,
                        scope="account",
                        account_key=acct,
                        spent_usd=round(spent, 6),
                        limit_usd=round(limit, 6),
                        summary=self.summary(),
                    )

    @property
    def total_usd(self) -> float:
        with self._lock:
            return round(self._total_usd, 6)

    @property
    def halted(self) -> bool:
        with self._lock:
            return bool(self._halted)

    @property
    def halt_reason(self) -> str:
        with self._lock:
            return self._halt_reason

    def account_spent_usd(self, account_key: str) -> float:
        norm_acct = str(account_key or "").strip().lower()
        with self._lock:
            return round(float((self._by_account.get(norm_acct) or {}).get("cost_usd", 0.0)), 6)

    def remaining_usd(self, account_key: str = "") -> Optional[float]:
        """Return remaining USD allowance for global or specific account cap (None if uncapped)."""
        norm_acct = str(account_key or "").strip().lower()
        with self._lock:
            candidates: List[float] = []
            if self.max_budget_usd is not None:
                candidates.append(max(0.0, self.max_budget_usd - self._total_usd))
            if norm_acct and norm_acct in self.per_account_limits:
                acct_spent = float((self._by_account.get(norm_acct) or {}).get("cost_usd", 0.0))
                candidates.append(max(0.0, self.per_account_limits[norm_acct] - acct_spent))
            if not candidates:
                return None
            return round(min(candidates), 6)

    def _finalize_buckets(self, raw_map: Dict[str, Dict[str, Any]], include_limits: bool = False) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for key in sorted(raw_map.keys()):
            b = raw_map[key]
            entry: Dict[str, Any] = {
                "calls": int(b["calls"]),
                "prompt_tokens": int(b["prompt_tokens"]),
                "completion_tokens": int(b["completion_tokens"]),
                "total_tokens": int(b["total_tokens"]),
                "billable_output_tokens": int(b["billable_output_tokens"]),
                "thinking_tokens": int(b["thinking_tokens"]),
                "input_cost_usd": round(float(b["input_cost_usd"]), 6),
                "output_cost_usd": round(float(b["output_cost_usd"]), 6),
                "cost_usd": round(float(b["cost_usd"]), 6),
                "event_ids": list(b["event_ids"]),
            }
            if include_limits and key in self.per_account_limits:
                entry["limit_usd"] = round(self.per_account_limits[key], 6)
            out[key] = entry
        return out

    def summary(self) -> Dict[str, Any]:
        """Return a deterministic, serializable budget and cost snapshot."""
        with self._lock:
            remaining = None
            if self.max_budget_usd is not None:
                remaining = round(max(0.0, self.max_budget_usd - self._total_usd), 6)
            return {
                "pricing_tier": self.pricing_tier,
                "max_budget_usd": round(self.max_budget_usd, 6) if self.max_budget_usd is not None else None,
                "per_account_limits": {
                    k: round(v, 6) for k, v in sorted(self.per_account_limits.items())
                },
                "total_usd": round(self._total_usd, 6),
                "remaining_usd": remaining,
                "call_count": int(self._call_count),
                "budget_halted": bool(self._halted),
                "budget_halt_reason": self._halt_reason,
                "by_model": self._finalize_buckets(self._by_model),
                "by_stage": self._finalize_buckets(self._by_stage),
                "by_account": self._finalize_buckets(self._by_account, include_limits=True),
                "source_event_ids": list(self._source_event_ids),
            }


__all__ = [
    "BudgetExceededError",
    "BudgetTracker",
    "MODEL_PRICING_USD_PER_1M",
    "VALID_PRICING_TIERS",
    "estimate_call_cost_usd",
    "infer_account_key",
    "normalize_pricing_tier",
    "resolve_model_pricing",
]
