"""Orthogonal engine strategy and model slot profiles for causal evaluation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlsplit, urlunsplit

import yaml

VALID_ENGINE_MODES = ("naive_rag", "dreamwiki")
VALID_MODEL_PROVIDERS = ("mock", "openai_compat", "docker_agy")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_KEY_FALLBACKS: Dict[str, tuple[str, ...]] = {
    "GEMINI_API_KEY": ("DREAM_API_KEY",),
}


def _coerce_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def _validate_env_var_spec(raw: str, field_name: str = "api_key_env") -> str:
    """Validate that an env var spec contains only env var name(s), never raw secrets."""
    spec = (raw or "").strip()
    if not spec:
        return ""
    parts = [p.strip() for p in re.split(r"[|,/]", spec) if p.strip()]
    if not parts:
        return ""
    for part in parts:
        if not _ENV_NAME_RE.match(part):
            raise ValueError(
                f"{field_name} must reference environment variable name(s), not raw credentials: {raw!r}"
            )
    return spec


def _sanitize_proxy_url(proxy_url: str) -> str:
    """Strip any embedded username/password from proxy URLs before serialization."""
    raw = (proxy_url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
        if parsed.username is not None or parsed.password is not None:
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = f"[REDACTED]@{host}"
            if parsed.port is not None:
                netloc = f"{netloc}:{parsed.port}"
            return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    except Exception:
        return "[REDACTED_PROXY]"
    return raw


@dataclass
class EngineProfile:
    """Strategy-axis configuration controlling memory retrieval and epistemic governance."""

    name: str
    mode: str = "dreamwiki"
    enable_conflict_retrieval: bool = True
    enable_supersedes_filter: bool = True
    enable_volatile_decay: bool = True
    enable_jit_hints: bool = True
    enable_quarantine: bool = True
    enable_anti_echo: bool = True
    enable_verified_at_auto_refresh: bool = True
    volatile_stale_days: int = 60
    volatile_half_life_days: float = 90.0
    volatile_decay_floor: float = 0.75
    index_auto_pass_max_ratio: float = 0.20
    top_k: int = 5
    min_score: float = 0.42
    use_ppr: bool = True
    output_language: str = "English"
    dream_batch_char_budget: Optional[int] = None

    def __post_init__(self) -> None:
        self.name = str(self.name or "custom").strip() or "custom"
        self.mode = str(self.mode or "dreamwiki").strip().lower()
        if self.mode not in VALID_ENGINE_MODES:
            raise ValueError(
                f"Invalid EngineProfile mode {self.mode!r}; expected one of {VALID_ENGINE_MODES}"
            )
        self.enable_conflict_retrieval = bool(self.enable_conflict_retrieval)
        self.enable_supersedes_filter = bool(self.enable_supersedes_filter)
        self.enable_volatile_decay = bool(self.enable_volatile_decay)
        self.enable_jit_hints = bool(self.enable_jit_hints)
        self.enable_quarantine = bool(self.enable_quarantine)
        self.enable_anti_echo = bool(self.enable_anti_echo)
        self.enable_verified_at_auto_refresh = bool(self.enable_verified_at_auto_refresh)
        self.volatile_stale_days = max(1, int(self.volatile_stale_days))
        self.volatile_half_life_days = max(1.0, float(self.volatile_half_life_days))
        self.volatile_decay_floor = max(0.1, min(1.0, float(self.volatile_decay_floor)))
        self.index_auto_pass_max_ratio = max(0.0, min(1.0, float(self.index_auto_pass_max_ratio)))
        self.top_k = max(1, int(self.top_k))
        self.min_score = max(0.0, float(self.min_score))
        self.use_ppr = bool(self.use_ppr)
        self.output_language = str(self.output_language or "English").strip() or "English"
        if self.dream_batch_char_budget is not None:
            self.dream_batch_char_budget = max(2000, int(self.dream_batch_char_budget))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize engine profile parameters into a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EngineProfile":
        """Construct an EngineProfile from a plain dictionary (with optional 'extends')."""
        if not isinstance(data, dict):
            raise ValueError("EngineProfile configuration must be a mapping/dictionary.")

        base_values: Dict[str, Any] = {}
        extends = str(data.get("extends") or "").strip()
        if extends:
            if extends not in BUILTIN_ENGINE_PROFILES:
                raise ValueError(f"Unknown base EngineProfile in 'extends': {extends!r}")
            base_values = BUILTIN_ENGINE_PROFILES[extends].to_dict()

        known_fields = {f.name: f for f in fields(cls)}
        merged: Dict[str, Any] = dict(base_values)
        for key, raw_val in data.items():
            if key not in known_fields:
                continue
            if raw_val is None:
                continue
            merged[key] = raw_val

        if "name" not in merged or not str(merged["name"]).strip():
            merged["name"] = "custom"

        bool_keys = (
            "enable_conflict_retrieval",
            "enable_supersedes_filter",
            "enable_volatile_decay",
            "enable_jit_hints",
            "enable_quarantine",
            "enable_anti_echo",
            "enable_verified_at_auto_refresh",
            "use_ppr",
        )
        for bk in bool_keys:
            if bk in merged:
                merged[bk] = _coerce_bool(merged[bk], True)

        return cls(**merged)

    def to_dream_overrides(self) -> Dict[str, Any]:
        """Convert profile governance toggles into DreamWorker cfg_overrides."""
        overrides: Dict[str, Any] = {
            "enable_conflict_retrieval": bool(self.enable_conflict_retrieval),
            "enable_supersedes_filter": bool(self.enable_supersedes_filter),
            "enable_volatile_decay": bool(self.enable_volatile_decay),
            "enable_jit_hints": bool(self.enable_jit_hints),
            "enable_quarantine": bool(self.enable_quarantine),
            "quarantine_core_index": bool(self.enable_quarantine),
            "enable_anti_echo": bool(self.enable_anti_echo),
            "enable_verified_at_auto_refresh": bool(self.enable_verified_at_auto_refresh),
            "volatile_stale_days": int(self.volatile_stale_days),
            "volatile_half_life_days": float(self.volatile_half_life_days),
            "volatile_decay_floor": float(self.volatile_decay_floor),
            "index_auto_pass_max_ratio": float(self.index_auto_pass_max_ratio),
            "output_language": self.output_language,
            "archive_raw_to_git": True,
        }
        if self.dream_batch_char_budget is not None:
            overrides["batch_char_budget"] = int(self.dream_batch_char_budget)
        return overrides

    def to_recall_kwargs(self) -> Dict[str, Any]:
        """Convert read-side retrieval flags into MemoryIndex.recall keyword arguments."""
        return {
            "top_k": int(self.top_k),
            "min_score": float(self.min_score),
            "use_ppr": bool(self.use_ppr),
            "apply_freshness_decay": bool(self.enable_volatile_decay),
            "filter_superseded": bool(self.enable_supersedes_filter),
            "include_jit_hints": bool(self.enable_jit_hints),
        }


BUILTIN_ENGINE_PROFILES: Dict[str, EngineProfile] = {
    "naive_rag": EngineProfile(
        name="naive_rag",
        mode="naive_rag",
        enable_conflict_retrieval=False,
        enable_supersedes_filter=False,
        enable_volatile_decay=False,
        enable_jit_hints=False,
        enable_quarantine=False,
        enable_anti_echo=False,
        enable_verified_at_auto_refresh=False,
        use_ppr=False,
    ),
    "v2_no_gov": EngineProfile(
        name="v2_no_gov",
        mode="dreamwiki",
        enable_conflict_retrieval=False,
        enable_supersedes_filter=False,
        enable_volatile_decay=False,
        enable_jit_hints=False,
        enable_quarantine=False,
        enable_anti_echo=False,
        enable_verified_at_auto_refresh=False,
        use_ppr=True,
    ),
    "v3_full": EngineProfile(
        name="v3_full",
        mode="dreamwiki",
        enable_conflict_retrieval=True,
        enable_supersedes_filter=True,
        enable_volatile_decay=True,
        enable_jit_hints=True,
        enable_quarantine=True,
        enable_anti_echo=True,
        enable_verified_at_auto_refresh=True,
        use_ppr=True,
    ),
}


@dataclass
class ModelSlotConfig:
    """Configuration for one model slot; stores only env var references, never raw keys."""

    provider: str = "mock"
    model: str = "mock-eval-v1"
    api_base: str = ""
    api_key_env: str = ""
    api_proxy: str = ""
    api_proxy_env: str = ""
    reasoning_effort: str = ""
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout: float = 120.0
    docker_image: str = ""
    docker_cmd: str = ""

    def __post_init__(self) -> None:
        self.provider = str(self.provider or "mock").strip().lower()
        if self.provider not in VALID_MODEL_PROVIDERS:
            raise ValueError(
                f"Invalid ModelSlotConfig provider {self.provider!r}; expected one of {VALID_MODEL_PROVIDERS}"
            )
        self.model = str(self.model or "mock-eval-v1").strip() or "mock-eval-v1"
        self.api_base = str(self.api_base or "").strip().rstrip("/")
        self.api_key_env = _validate_env_var_spec(str(self.api_key_env or ""), field_name="api_key_env")
        self.api_proxy = str(self.api_proxy or "").strip()
        self.api_proxy_env = _validate_env_var_spec(str(self.api_proxy_env or ""), field_name="api_proxy_env")
        self.reasoning_effort = str(self.reasoning_effort or "").strip()
        self.temperature = max(0.0, float(self.temperature))
        self.max_tokens = max(1, int(self.max_tokens))
        self.timeout = max(1.0, float(self.timeout))
        self.docker_image = str(self.docker_image or "").strip()
        self.docker_cmd = str(self.docker_cmd or "").strip()

    def resolve_api_key(self) -> str:
        """Read API key from os.environ strictly at call time without caching it."""
        if not self.api_key_env:
            return ""
        candidates = [p.strip() for p in re.split(r"[|,/]", self.api_key_env) if p.strip()]
        expanded: list[str] = []
        for env_name in candidates:
            if env_name not in expanded:
                expanded.append(env_name)
            for fallback in _ENV_KEY_FALLBACKS.get(env_name, ()):
                if fallback not in expanded:
                    expanded.append(fallback)
        for env_name in expanded:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return ""

    def resolve_api_proxy(self) -> str:
        """Return explicit api_proxy or read proxy URL from api_proxy_env at call time without caching."""
        if self.api_proxy:
            return self.api_proxy
        if not self.api_proxy_env:
            return ""
        candidates = [p.strip() for p in re.split(r"[|,/]", self.api_proxy_env) if p.strip()]
        for env_name in candidates:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return ""

    def to_safe_dict(self) -> Dict[str, Any]:
        """Serialize slot metadata safely without ever exposing raw API keys or proxy creds."""
        resolved_proxy = self.resolve_api_proxy()
        return {
            "provider": self.provider,
            "model": self.model,
            "api_base": self.api_base,
            "api_key_env": self.api_key_env,
            "api_key_configured": bool(self.resolve_api_key()),
            "api_proxy": _sanitize_proxy_url(self.api_proxy),
            "api_proxy_env": self.api_proxy_env,
            "api_proxy_configured": bool(resolved_proxy),
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "docker_image": self.docker_image,
            "docker_cmd": self.docker_cmd,
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        defaults: Optional[Dict[str, Any]] = None,
    ) -> "ModelSlotConfig":
        """Build a ModelSlotConfig from a dictionary while rejecting raw secret fields."""
        if not isinstance(data, dict):
            raise ValueError("ModelSlotConfig entry must be a mapping/dictionary.")
        if data.get("api_key"):
            raise ValueError(
                "Raw 'api_key' is forbidden in ModelSlotConfig; specify 'api_key_env' instead."
            )
        known_names = {f.name for f in fields(cls)}
        merged: Dict[str, Any] = {}
        if isinstance(defaults, dict):
            for k, v in defaults.items():
                if k in known_names and v is not None:
                    merged[k] = v
        for k, v in data.items():
            if k in known_names and v is not None:
                merged[k] = v
        return cls(**merged)


@dataclass
class ModelProfile:
    """Four-slot orthogonal model routing profile for Dream, Consumer, and optional Judge."""

    name: str
    dream_triage: ModelSlotConfig
    dream_consolidate: ModelSlotConfig
    consumer: ModelSlotConfig
    judge: Optional[ModelSlotConfig] = None

    def to_safe_dict(self) -> Dict[str, Any]:
        """Serialize all model slots safely with zero raw secret exposure."""
        return {
            "name": self.name,
            "dream_triage": self.dream_triage.to_safe_dict(),
            "dream_consolidate": self.dream_consolidate.to_safe_dict(),
            "consumer": self.consumer.to_safe_dict(),
            "judge": self.judge.to_safe_dict() if self.judge is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelProfile":
        """Build a ModelProfile from a dictionary (supports optional 'extends' & shared defaults)."""
        if not isinstance(data, dict):
            raise ValueError("ModelProfile configuration must be a mapping/dictionary.")
        if data.get("api_key"):
            raise ValueError(
                "Raw 'api_key' is forbidden in ModelProfile; specify 'api_key_env' instead."
            )

        base_profile: Optional[ModelProfile] = None
        extends = str(data.get("extends") or "").strip()
        if extends:
            if extends not in BUILTIN_MODEL_PROFILES:
                raise ValueError(f"Unknown base ModelProfile in 'extends': {extends!r}")
            base_profile = _clone_model_profile(BUILTIN_MODEL_PROFILES[extends])

        shared_keys = (
            "provider",
            "api_base",
            "api_key_env",
            "api_proxy",
            "api_proxy_env",
            "reasoning_effort",
            "temperature",
            "max_tokens",
            "timeout",
            "docker_image",
            "docker_cmd",
        )
        shared_defaults = {k: data[k] for k in shared_keys if k in data and data[k] is not None}

        slots_source = data.get("slots") if isinstance(data.get("slots"), dict) else data

        def _parse_slot(
            slot_name: str,
            fallback: Optional[ModelSlotConfig],
            required: bool,
        ) -> Optional[ModelSlotConfig]:
            raw_slot = slots_source.get(slot_name)
            if raw_slot is None:
                if fallback is not None:
                    return _clone_slot(fallback)
                if required:
                    raise ValueError(f"ModelProfile is missing required slot '{slot_name}'.")
                return None
            if isinstance(raw_slot, ModelSlotConfig):
                return _clone_slot(raw_slot)
            if not isinstance(raw_slot, dict):
                raise ValueError(f"ModelProfile slot '{slot_name}' must be a mapping/dictionary.")
            base_slot_defaults: Dict[str, Any] = {}
            if fallback is not None:
                base_slot_defaults = asdict(fallback)
            base_slot_defaults.update(shared_defaults)
            return ModelSlotConfig.from_dict(raw_slot, defaults=base_slot_defaults)

        name = str(data.get("name") or (base_profile.name if base_profile else "custom")).strip() or "custom"
        dream_triage = _parse_slot(
            "dream_triage",
            base_profile.dream_triage if base_profile else None,
            required=True,
        )
        dream_consolidate = _parse_slot(
            "dream_consolidate",
            base_profile.dream_consolidate if base_profile else None,
            required=True,
        )
        consumer = _parse_slot(
            "consumer",
            base_profile.consumer if base_profile else None,
            required=True,
        )
        judge = _parse_slot(
            "judge",
            base_profile.judge if base_profile else None,
            required=False,
        )
        assert dream_triage is not None and dream_consolidate is not None and consumer is not None
        return cls(
            name=name,
            dream_triage=dream_triage,
            dream_consolidate=dream_consolidate,
            consumer=consumer,
            judge=judge,
        )


def _clone_slot(slot: ModelSlotConfig) -> ModelSlotConfig:
    return ModelSlotConfig(**asdict(slot))


def _clone_model_profile(profile: ModelProfile) -> ModelProfile:
    return ModelProfile(
        name=profile.name,
        dream_triage=_clone_slot(profile.dream_triage),
        dream_consolidate=_clone_slot(profile.dream_consolidate),
        consumer=_clone_slot(profile.consumer),
        judge=_clone_slot(profile.judge) if profile.judge is not None else None,
    )


BUILTIN_MODEL_PROFILES: Dict[str, ModelProfile] = {
    "offline_mock": ModelProfile(
        name="offline_mock",
        dream_triage=ModelSlotConfig(
            provider="mock",
            model="mock-triage-v1",
            temperature=0.0,
            max_tokens=4096,
        ),
        dream_consolidate=ModelSlotConfig(
            provider="mock",
            model="mock-consolidate-v1",
            temperature=0.0,
            max_tokens=8192,
        ),
        consumer=ModelSlotConfig(
            provider="mock",
            model="mock-consumer-v1",
            temperature=0.0,
            max_tokens=2048,
        ),
        judge=ModelSlotConfig(
            provider="mock",
            model="mock-judge-v1",
            temperature=0.0,
            max_tokens=1024,
        ),
    ),
    "gemini_ultra_credit": ModelProfile(
        name="gemini_ultra_credit",
        dream_triage=ModelSlotConfig(
            provider="openai_compat",
            model="gemini-2.5-flash",
            api_base="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key_env="GEMINI_API_KEY",
            temperature=0.0,
            max_tokens=4096,
        ),
        dream_consolidate=ModelSlotConfig(
            provider="openai_compat",
            model="gemini-2.5-pro",
            api_base="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key_env="GEMINI_API_KEY",
            temperature=0.1,
            max_tokens=8192,
        ),
        consumer=ModelSlotConfig(
            provider="openai_compat",
            model="gemini-2.5-flash",
            api_base="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key_env="GEMINI_API_KEY",
            temperature=0.0,
            max_tokens=2048,
        ),
        judge=None,
    ),
    "deepseek_flash": ModelProfile(
        name="deepseek_flash",
        dream_triage=ModelSlotConfig(
            provider="openai_compat",
            model="deepseek-chat",
            api_base="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY",
            temperature=0.0,
            max_tokens=4096,
        ),
        dream_consolidate=ModelSlotConfig(
            provider="openai_compat",
            model="deepseek-chat",
            api_base="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY",
            temperature=0.1,
            max_tokens=8192,
        ),
        consumer=ModelSlotConfig(
            provider="openai_compat",
            model="deepseek-chat",
            api_base="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY",
            temperature=0.0,
            max_tokens=2048,
        ),
        judge=None,
    ),
    "qwen4_max": ModelProfile(
        name="qwen4_max",
        dream_triage=ModelSlotConfig(
            provider="openai_compat",
            model="qwen-plus",
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key_env="QWEN_API_KEY",
            temperature=0.0,
            max_tokens=4096,
        ),
        dream_consolidate=ModelSlotConfig(
            provider="openai_compat",
            model="qwen-max",
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key_env="QWEN_API_KEY",
            temperature=0.1,
            max_tokens=8192,
        ),
        consumer=ModelSlotConfig(
            provider="openai_compat",
            model="qwen-plus",
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key_env="QWEN_API_KEY",
            temperature=0.0,
            max_tokens=2048,
        ),
        judge=None,
    ),
    "gpt_consumer_judge": ModelProfile(
        name="gpt_consumer_judge",
        dream_triage=ModelSlotConfig(
            provider="openai_compat",
            model="gpt-4.1-mini",
            api_base="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            temperature=0.0,
            max_tokens=4096,
        ),
        dream_consolidate=ModelSlotConfig(
            provider="openai_compat",
            model="gpt-4.1",
            api_base="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            temperature=0.1,
            max_tokens=8192,
        ),
        consumer=ModelSlotConfig(
            provider="openai_compat",
            model="gpt-4.1-mini",
            api_base="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            temperature=0.0,
            max_tokens=2048,
        ),
        judge=ModelSlotConfig(
            provider="openai_compat",
            model="gpt-4.1",
            api_base="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            temperature=0.0,
            max_tokens=1024,
        ),
    ),
    "gemini4_low_effort": ModelProfile(
        name="gemini4_low_effort",
        dream_triage=ModelSlotConfig(
            provider="openai_compat",
            model="gemini-4-hydrogen",
            api_base="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key_env="EVAL_GOOGLE_KEY|GEMINI_API_KEY",
            temperature=0.0,
            max_tokens=4096,
        ),
        dream_consolidate=ModelSlotConfig(
            provider="openai_compat",
            model="gemini-4-neon",
            api_base="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key_env="EVAL_GOOGLE_KEY|GEMINI_API_KEY",
            reasoning_effort="low",
            temperature=0.1,
            max_tokens=8192,
        ),
        consumer=ModelSlotConfig(
            provider="openai_compat",
            model="gemini-4-hydrogen",
            api_base="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key_env="EVAL_GOOGLE_KEY|GEMINI_API_KEY",
            temperature=0.0,
            max_tokens=2048,
        ),
        judge=None,
    ),
    "claude55_oaipro": ModelProfile(
        name="claude55_oaipro",
        dream_triage=ModelSlotConfig(
            provider="openai_compat",
            model="claude-haiku-5-5",
            api_base="https://api.oaipro.com/v1",
            api_key_env="EVAL_OAIPRO_KEY|OAIPRO_API_KEY",
            api_proxy_env="EVAL_OAIPRO_PROXY|HTTPS_PROXY|HTTP_PROXY",
            temperature=0.0,
            max_tokens=4096,
        ),
        dream_consolidate=ModelSlotConfig(
            provider="openai_compat",
            model="claude-sonnet-5-5",
            api_base="https://api.oaipro.com/v1",
            api_key_env="EVAL_OAIPRO_KEY|OAIPRO_API_KEY",
            api_proxy_env="EVAL_OAIPRO_PROXY|HTTPS_PROXY|HTTP_PROXY",
            temperature=0.1,
            max_tokens=8192,
        ),
        consumer=ModelSlotConfig(
            provider="openai_compat",
            model="claude-sonnet-5-5",
            api_base="https://api.oaipro.com/v1",
            api_key_env="EVAL_OAIPRO_KEY|OAIPRO_API_KEY",
            api_proxy_env="EVAL_OAIPRO_PROXY|HTTPS_PROXY|HTTP_PROXY",
            temperature=0.0,
            max_tokens=2048,
        ),
        judge=None,
    ),
    "deepseek_v41_flash": ModelProfile(
        name="deepseek_v41_flash",
        dream_triage=ModelSlotConfig(
            provider="openai_compat",
            model="deepseek-v4.1-flash",
            api_base="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY|EVAL_DEEPSEEK_KEY",
            reasoning_effort="low",
            temperature=0.0,
            max_tokens=4096,
        ),
        dream_consolidate=ModelSlotConfig(
            provider="openai_compat",
            model="deepseek-v4.1-flash",
            api_base="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY|EVAL_DEEPSEEK_KEY",
            reasoning_effort="low",
            temperature=0.1,
            max_tokens=8192,
        ),
        consumer=ModelSlotConfig(
            provider="openai_compat",
            model="deepseek-v4.1-flash",
            api_base="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY|EVAL_DEEPSEEK_KEY",
            reasoning_effort="low",
            temperature=0.0,
            max_tokens=2048,
        ),
        judge=None,
    ),
}


def _load_structured_file(path: Path) -> Dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
    else:
        parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Profile file '{path}' must contain a top-level mapping/object.")
    return parsed


def load_engine_profile(name_or_path: str) -> EngineProfile:
    """Load a built-in EngineProfile by name or parse a YAML/JSON config file."""
    key = str(name_or_path or "").strip()
    if not key:
        raise ValueError("Engine profile name or path must be non-empty.")
    if key in BUILTIN_ENGINE_PROFILES:
        return EngineProfile(**BUILTIN_ENGINE_PROFILES[key].to_dict())
    path = Path(key)
    if path.is_file():
        data = _load_structured_file(path)
        data.setdefault("name", path.stem)
        return EngineProfile.from_dict(data)
    raise ValueError(
        f"Unknown engine profile {key!r}. Available built-ins: {sorted(BUILTIN_ENGINE_PROFILES.keys())}, "
        "or supply a valid YAML/JSON file path."
    )


def load_model_profile(name_or_path: str) -> ModelProfile:
    """Load a built-in ModelProfile by name or parse a YAML/JSON config file."""
    key = str(name_or_path or "").strip()
    if not key:
        raise ValueError("Model profile name or path must be non-empty.")
    if key in BUILTIN_MODEL_PROFILES:
        return _clone_model_profile(BUILTIN_MODEL_PROFILES[key])
    path = Path(key)
    if path.is_file():
        data = _load_structured_file(path)
        data.setdefault("name", path.stem)
        return ModelProfile.from_dict(data)
    raise ValueError(
        f"Unknown model profile {key!r}. Available built-ins: {sorted(BUILTIN_MODEL_PROFILES.keys())}, "
        "or supply a valid YAML/JSON file path."
    )


__all__ = [
    "BUILTIN_ENGINE_PROFILES",
    "BUILTIN_MODEL_PROFILES",
    "EngineProfile",
    "ModelProfile",
    "ModelSlotConfig",
    "VALID_ENGINE_MODES",
    "VALID_MODEL_PROVIDERS",
    "load_engine_profile",
    "load_model_profile",
]
