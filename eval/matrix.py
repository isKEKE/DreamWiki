"""Five-family evaluation matrix orchestrator, shared budget circuit-breaker, and VERIFIED baseline exporter."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import yaml

from .auditor import audit_run
from .budget import (
    BudgetExceededError,
    BudgetTracker,
    estimate_call_cost_usd,
    infer_account_key,
    normalize_pricing_tier,
)
from .datasets.longmemeval import (
    DEFAULT_CACHE_DIR,
    LONGMEMEVAL_QUESTION_TYPES,
    build_synthetic_longmemeval_sample,
    convert_slice_to_scenarios,
    load_longmemeval_dataset,
)
from .profiles import (
    EngineProfile,
    ModelProfile,
    ModelSlotConfig,
    load_engine_profile,
    load_model_profile,
)
from .runner import DEFAULT_SCENARIOS_DIR, EvalRunner, load_scenarios
from .trace import detect_unredacted_secrets, sanitize_payload

MATRIX_SCHEMA_VERSION = "1.0.0"

VALID_SUITES: Tuple[str, ...] = ("l2", "longmemeval")
VALID_JOB_KINDS: Tuple[str, ...] = ("run", "replay")

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")

# Conservative deterministic pre-flight token estimates used by MatrixRunner.dry_run().
# Gemini slots include hidden thinking tokens (total_tokens > prompt_tokens + completion_tokens)
# so pre-flight cost estimates reflect real billed output under eval/budget.py.
_DRY_RUN_TOKENS: Dict[str, Dict[str, int]] = {
    "l2_dream_triage": {
        "prompt": 1400,
        "completion": 180,
        "gemini_thinking": 180,
    },
    "l2_dream_consolidate": {
        "prompt": 2800,
        "completion": 750,
        "gemini_thinking": 550,
    },
    "l2_consumer": {
        "prompt": 1100,
        "completion": 220,
        "gemini_thinking": 180,
    },
    "lme_dream_triage": {
        "prompt": 9500,
        "completion": 450,
        "gemini_thinking": 400,
    },
    "lme_dream_consolidate": {
        "prompt": 11500,
        "completion": 1600,
        "gemini_thinking": 1400,
    },
    "lme_consumer": {
        "prompt": 2200,
        "completion": 300,
        "gemini_thinking": 250,
    },
    "judge": {
        "prompt": 1600,
        "completion": 180,
        "gemini_thinking": 150,
    },
}

_SLOT_KNOWN_FIELDS = frozenset(
    {
        "provider",
        "model",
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
    }
)


def _safe_slug(raw: str) -> str:
    return _SAFE_SLUG_RE.sub("-", str(raw or "").strip().lower()).strip("-")


def _default_matrix_id(matrix_name: str) -> str:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = _safe_slug(matrix_name) or "matrix"
    return f"matrix_{ts}_{slug}_{uuid.uuid4().hex[:6]}"


def _validate_env_spec(raw: Any, field_name: str) -> str:
    spec = str(raw or "").strip()
    if not spec:
        return ""
    parts = [p.strip() for p in re.split(r"[|,/]", spec) if p.strip()]
    for part in parts:
        if not _ENV_NAME_RE.match(part):
            raise ValueError(
                f"{field_name} must contain only environment variable name(s), never raw values: {raw!r}"
            )
    return spec


def _read_first_env(spec: str) -> str:
    clean = str(spec or "").strip()
    if not clean:
        return ""
    for name in (p.strip() for p in re.split(r"[|,/]", clean) if p.strip()):
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return ""


def _reject_raw_api_keys(obj: Any, context: str = "matrix") -> None:
    """Recursively reject any raw 'api_key' field inside matrix specs."""
    if isinstance(obj, dict):
        if obj.get("api_key"):
            raise ValueError(
                f"Raw 'api_key' is strictly forbidden in {context}; specify 'api_key_env' instead."
            )
        for k, v in obj.items():
            _reject_raw_api_keys(v, context=f"{context}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _reject_raw_api_keys(item, context=f"{context}[{idx}]")


def _compute_file_sha256_streaming(path: Path) -> str:
    """Compute SHA-256 of a potentially large dataset file in 1 MiB chunks."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _rmtree_force(path: Path) -> None:
    """Remove a directory tree safely on Windows (including read-only .git objects)."""
    if not path.exists():
        return

    def _on_error(func: Any, target_path: str, _exc_info: Any) -> None:
        try:
            os.chmod(target_path, stat.S_IWRITE | stat.S_IREAD)
            func(target_path)
        except Exception:
            pass

    shutil.rmtree(path, onerror=_on_error)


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


def _resolve_slot_dict(
    slot_data: Dict[str, Any],
    *,
    base_slot: Optional[ModelSlotConfig] = None,
    shared_defaults: Optional[Dict[str, Any]] = None,
    shared_env_overrides: Optional[Dict[str, str]] = None,
    context: str = "slot",
) -> Tuple[ModelSlotConfig, str]:
    """Resolve one ModelSlotConfig applying base defaults, shared overrides, and runtime env hooks."""
    _reject_raw_api_keys(slot_data, context=context)

    merged: Dict[str, Any] = {}
    if base_slot is not None:
        merged.update(asdict(base_slot))
    if isinstance(shared_defaults, dict):
        for k, v in shared_defaults.items():
            if k in _SLOT_KNOWN_FIELDS and v is not None:
                merged[k] = v
    for k, v in slot_data.items():
        if k in _SLOT_KNOWN_FIELDS and v is not None:
            merged[k] = v

    env_specs: Dict[str, str] = {}
    if isinstance(shared_env_overrides, dict):
        env_specs.update(shared_env_overrides)
    for env_field in ("api_base_env", "model_env", "api_key_env_override_env", "reasoning_effort_env"):
        if env_field in slot_data and slot_data[env_field] is not None:
            env_specs[env_field] = _validate_env_spec(slot_data[env_field], f"{context}.{env_field}")

    api_base_override = _read_first_env(env_specs.get("api_base_env", ""))
    if api_base_override:
        merged["api_base"] = api_base_override.rstrip("/")

    model_override = _read_first_env(env_specs.get("model_env", ""))
    if model_override:
        merged["model"] = model_override

    api_key_env_override = _read_first_env(env_specs.get("api_key_env_override_env", ""))
    if api_key_env_override:
        merged["api_key_env"] = _validate_env_spec(
            api_key_env_override, f"{context}.api_key_env_override_env"
        )

    reasoning_override = _read_first_env(env_specs.get("reasoning_effort_env", ""))
    if reasoning_override:
        merged["reasoning_effort"] = reasoning_override

    explicit_account = str(slot_data.get("account_key") or "").strip().lower()
    return ModelSlotConfig.from_dict(merged), explicit_account


def _resolve_engine_spec(
    engine_spec: Union[str, Dict[str, Any], EngineProfile],
    *,
    engine_overrides: Optional[Dict[str, Any]] = None,
    dream_batch_char_budget: Optional[int] = None,
) -> EngineProfile:
    """Resolve an EngineProfile from a built-in name, file path, or inline dict with overrides."""
    if isinstance(engine_spec, EngineProfile):
        base_dict = engine_spec.to_dict()
    elif isinstance(engine_spec, str):
        base_dict = load_engine_profile(engine_spec).to_dict()
    elif isinstance(engine_spec, dict):
        base_dict = EngineProfile.from_dict(engine_spec).to_dict()
    else:
        raise ValueError(f"Unsupported engine specification type: {type(engine_spec).__name__}")

    if isinstance(engine_overrides, dict):
        for k, v in engine_overrides.items():
            if v is not None:
                base_dict[k] = v

    if dream_batch_char_budget is not None:
        base_dict["dream_batch_char_budget"] = int(dream_batch_char_budget)

    return EngineProfile.from_dict(base_dict)


def _resolve_model_spec(
    model_spec: Union[str, Dict[str, Any], ModelProfile],
    *,
    model_overrides: Optional[Dict[str, Any]] = None,
    judge_override: Optional[Dict[str, Any]] = None,
    use_judge: bool = False,
    offline_mock: bool = False,
    job_id: str = "",
) -> Tuple[ModelProfile, str]:
    """Resolve a ModelProfile with runtime env overrides and optional unified judge slot."""
    if offline_mock:
        mock_prof = load_model_profile("offline_mock")
        if job_id:
            mock_prof = ModelProfile(
                name=f"offline_mock_{_safe_slug(job_id)}",
                dream_triage=_clone_slot(mock_prof.dream_triage),
                dream_consolidate=_clone_slot(mock_prof.dream_consolidate),
                consumer=_clone_slot(mock_prof.consumer),
                judge=_clone_slot(mock_prof.judge) if mock_prof.judge is not None else None,
            )
        return mock_prof, "mock"

    base_profile: Optional[ModelProfile] = None
    spec_dict: Dict[str, Any] = {}

    if isinstance(model_spec, ModelProfile):
        base_profile = _clone_model_profile(model_spec)
    elif isinstance(model_spec, str):
        base_profile = load_model_profile(model_spec)
    elif isinstance(model_spec, dict):
        _reject_raw_api_keys(model_spec, context=f"job[{job_id}].model")
        spec_dict = dict(model_spec)
        extends = str(spec_dict.get("extends") or "").strip()
        if extends:
            base_profile = load_model_profile(extends)
    else:
        raise ValueError(f"Unsupported model specification type: {type(model_spec).__name__}")

    if isinstance(model_overrides, dict) and model_overrides:
        _reject_raw_api_keys(model_overrides, context=f"job[{job_id}].model_overrides")
        merged_spec = dict(spec_dict)
        for k, v in model_overrides.items():
            if k in ("dream_triage", "dream_consolidate", "consumer", "judge") and isinstance(v, dict):
                prev = merged_spec.get(k)
                merged_spec[k] = {**(prev if isinstance(prev, dict) else {}), **v}
            elif v is not None:
                merged_spec[k] = v
        spec_dict = merged_spec

    shared_defaults: Dict[str, Any] = {
        k: spec_dict[k] for k in _SLOT_KNOWN_FIELDS if k in spec_dict and spec_dict[k] is not None
    }
    shared_env_overrides: Dict[str, str] = {}
    for env_field in ("api_base_env", "model_env", "api_key_env_override_env", "reasoning_effort_env"):
        if env_field in spec_dict and spec_dict[env_field] is not None:
            shared_env_overrides[env_field] = _validate_env_spec(
                spec_dict[env_field], f"job[{job_id}].model.{env_field}"
            )

    slots_source = spec_dict.get("slots") if isinstance(spec_dict.get("slots"), dict) else spec_dict

    def _build_slot(slot_name: str, required: bool) -> Tuple[Optional[ModelSlotConfig], str]:
        fallback = getattr(base_profile, slot_name) if base_profile is not None else None
        raw_slot = slots_source.get(slot_name)
        if raw_slot is None:
            if fallback is None:
                if required:
                    raise ValueError(
                        f"Job '{job_id}' model configuration is missing required slot '{slot_name}'."
                    )
                return None, ""
            if slot_name == "judge":
                # Do not blindly apply shared model overrides onto an inherited judge slot unless explicit
                return _clone_slot(fallback), ""
            return _resolve_slot_dict(
                {},
                base_slot=fallback,
                shared_defaults=shared_defaults,
                shared_env_overrides=shared_env_overrides,
                context=f"job[{job_id}].model.{slot_name}",
            )
        if isinstance(raw_slot, ModelSlotConfig):
            return _clone_slot(raw_slot), ""
        if not isinstance(raw_slot, dict):
            raise ValueError(f"Job '{job_id}' model slot '{slot_name}' must be a mapping.")
        return _resolve_slot_dict(
            raw_slot,
            base_slot=fallback,
            shared_defaults=shared_defaults if slot_name != "judge" else None,
            shared_env_overrides=shared_env_overrides if slot_name != "judge" else None,
            context=f"job[{job_id}].model.{slot_name}",
        )

    dream_triage, _ = _build_slot("dream_triage", required=True)
    dream_consolidate, _ = _build_slot("dream_consolidate", required=True)
    consumer, _ = _build_slot("consumer", required=True)
    judge, judge_acct = _build_slot("judge", required=False)

    if use_judge and isinstance(judge_override, dict) and judge_override:
        judge, judge_acct = _resolve_slot_dict(
            judge_override,
            base_slot=None,
            shared_defaults=None,
            shared_env_overrides=None,
            context=f"job[{job_id}].judge_override",
        )

    prof_name = (
        str(spec_dict.get("name") or (base_profile.name if base_profile else "") or f"custom_{job_id}").strip()
        or "custom"
    )
    assert dream_triage is not None and dream_consolidate is not None and consumer is not None
    profile = ModelProfile(
        name=prof_name,
        dream_triage=dream_triage,
        dream_consolidate=dream_consolidate,
        consumer=consumer,
        judge=judge,
    )
    effective_judge_acct = (
        infer_account_key(profile.judge.model, judge_acct) if profile.judge is not None else ""
    )
    return profile, effective_judge_acct


@dataclass
class MatrixJobSpec:
    """Declarative specification for a single job in an evaluation matrix."""

    id: str
    suite: str
    kind: str = "run"
    engine: Union[str, Dict[str, Any]] = "v3_full"
    model: Union[str, Dict[str, Any]] = "offline_mock"
    family: str = ""
    account_key: str = ""
    source_job: Optional[str] = None
    source_run_dir: Optional[str] = None
    scenarios: Optional[List[str]] = None
    use_judge: bool = False
    judge_override: Optional[Dict[str, Any]] = None
    engine_overrides: Dict[str, Any] = field(default_factory=dict)
    model_overrides: Dict[str, Any] = field(default_factory=dict)
    dream_batch_char_budget: Optional[int] = None
    description: str = ""
    enabled: bool = True

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip()
        if not self.id:
            raise ValueError("MatrixJobSpec.id must be a non-empty string.")
        self.suite = str(self.suite or "").strip().lower()
        if self.suite not in VALID_SUITES:
            raise ValueError(
                f"Job '{self.id}' has invalid suite {self.suite!r}; expected one of {VALID_SUITES}."
            )
        self.kind = str(self.kind or "run").strip().lower()
        if self.kind not in VALID_JOB_KINDS:
            raise ValueError(
                f"Job '{self.id}' has invalid kind {self.kind!r}; expected one of {VALID_JOB_KINDS}."
            )
        self.family = str(self.family or "").strip().lower()
        self.account_key = str(self.account_key or "").strip().lower()
        self.source_job = str(self.source_job).strip() if self.source_job else None
        self.source_run_dir = str(self.source_run_dir).strip() if self.source_run_dir else None
        self.use_judge = bool(self.use_judge)
        self.enabled = bool(self.enabled)
        self.description = str(self.description or "").strip()
        if self.scenarios is not None:
            self.scenarios = [str(s).strip() for s in self.scenarios if str(s).strip()] or None
        if self.dream_batch_char_budget is not None:
            self.dream_batch_char_budget = max(2000, int(self.dream_batch_char_budget))
        if not isinstance(self.engine_overrides, dict):
            self.engine_overrides = {}
        if not isinstance(self.model_overrides, dict):
            self.model_overrides = {}
        if self.judge_override is not None and not isinstance(self.judge_override, dict):
            raise ValueError(f"Job '{self.id}' judge_override must be a mapping.")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MatrixJobSpec":
        if not isinstance(data, dict):
            raise ValueError("Each job entry in a matrix spec must be a mapping.")
        _reject_raw_api_keys(data, context=f"job[{data.get('id', '?')}]")
        return cls(
            id=str(data.get("id") or ""),
            suite=str(data.get("suite") or ""),
            kind=str(data.get("kind") or "run"),
            engine=data.get("engine", "v3_full"),
            model=data.get("model", "offline_mock"),
            family=str(data.get("family") or ""),
            account_key=str(data.get("account_key") or ""),
            source_job=data.get("source_job"),
            source_run_dir=data.get("source_run_dir"),
            scenarios=data.get("scenarios"),
            use_judge=bool(data.get("use_judge", False)),
            judge_override=data.get("judge_override"),
            engine_overrides=dict(data.get("engine_overrides") or {}),
            model_overrides=dict(data.get("model_overrides") or {}),
            dream_batch_char_budget=data.get("dream_batch_char_budget"),
            description=str(data.get("description") or ""),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class MatrixSpec:
    """Declarative multi-family evaluation matrix with global and per-account budget guards."""

    name: str
    jobs: List[MatrixJobSpec]
    pricing_tier: str = "off_peak"
    max_total_budget_usd: float = 6.00
    per_account_limits_usd: Dict[str, float] = field(default_factory=dict)
    longmemeval: Dict[str, Any] = field(default_factory=dict)
    judge_override: Optional[Dict[str, Any]] = None
    description: str = ""
    source_path: Optional[str] = None

    def __post_init__(self) -> None:
        self.name = str(self.name or "custom_matrix").strip() or "custom_matrix"
        self.description = str(self.description or "").strip()
        self.pricing_tier = normalize_pricing_tier(self.pricing_tier)
        self.max_total_budget_usd = max(0.0, float(self.max_total_budget_usd))

        normalized_limits: Dict[str, float] = {}
        for k, v in (self.per_account_limits_usd or {}).items():
            acct = str(k or "").strip().lower()
            if acct and v is not None:
                normalized_limits[acct] = max(0.0, float(v))
        self.per_account_limits_usd = normalized_limits

        lme = dict(self.longmemeval or {})
        self.longmemeval = {
            "limit": max(1, int(lme.get("limit", 30))),
            "seed": int(lme.get("seed", 42)),
            "batch_char_budget": max(2000, int(lme.get("batch_char_budget", 38000))),
            "max_batches": max(1, int(lme.get("max_batches", 12))),
            "cache_dir": str(lme["cache_dir"]).strip() if lme.get("cache_dir") else None,
            "filename": str(lme.get("filename") or "longmemeval_s_cleaned.json").strip(),
            "include_abstention": bool(lme.get("include_abstention", True)),
            "scope": str(lme.get("scope") or "global").strip() or "global",
            "synthetic": bool(lme.get("synthetic", False)),
            "sessions_per_question": max(1, int(lme.get("sessions_per_question", 40))),
        }

        if self.judge_override is not None:
            if not isinstance(self.judge_override, dict):
                raise ValueError("MatrixSpec.judge_override must be a mapping when provided.")
            _reject_raw_api_keys(self.judge_override, context="matrix.judge_override")

        if not isinstance(self.jobs, list) or not self.jobs:
            raise ValueError("MatrixSpec.jobs must be a non-empty list of jobs.")

        normalized_jobs: List[MatrixJobSpec] = []
        seen_ids: set[str] = set()
        for raw_job in self.jobs:
            job = raw_job if isinstance(raw_job, MatrixJobSpec) else MatrixJobSpec.from_dict(raw_job)
            if job.id in seen_ids:
                raise ValueError(f"Duplicate job id in matrix spec: {job.id!r}")
            seen_ids.add(job.id)
            normalized_jobs.append(job)
        self.jobs = normalized_jobs

        self.validate_safety_invariants()

    def resolve_job_profiles(
        self,
        job: MatrixJobSpec,
        *,
        offline_mock: bool = False,
    ) -> Tuple[EngineProfile, ModelProfile, str]:
        """Resolve (EngineProfile, ModelProfile, judge_account_key) for a job."""
        eng = _resolve_engine_spec(
            job.engine,
            engine_overrides=job.engine_overrides,
            dream_batch_char_budget=job.dream_batch_char_budget,
        )
        effective_judge_override = (
            job.judge_override if job.judge_override is not None else self.judge_override
        )
        mod, judge_acct = _resolve_model_spec(
            job.model,
            model_overrides=job.model_overrides,
            judge_override=effective_judge_override,
            use_judge=job.use_judge,
            offline_mock=offline_mock,
            job_id=job.id,
        )
        return eng, mod, judge_acct

    def validate_safety_invariants(self) -> None:
        """Enforce hard safety & DAG invariants (including Gemini $40 credit protection)."""
        seen_before: set[str] = set()
        all_ids = {j.id for j in self.jobs}

        for job in self.jobs:
            eng, mod, _ = self.resolve_job_profiles(job, offline_mock=False)

            # Invariant 1: NEVER allow Gemini write-side consolidation on LongMemEval-S
            if job.suite == "longmemeval" and job.kind == "run" and eng.mode != "naive_rag":
                triage_acct = infer_account_key(mod.dream_triage.model)
                consolidate_acct = infer_account_key(mod.dream_consolidate.model)
                consumer_acct = infer_account_key(mod.consumer.model)
                raw_model_str = job.model.lower() if isinstance(job.model, str) else ""
                profile_name_lower = mod.name.lower()

                targets_gemini = (
                    job.account_key == "gemini"
                    or job.family == "gemini"
                    or triage_acct == "gemini"
                    or consolidate_acct == "gemini"
                    or consumer_acct == "gemini"
                    or "gemini" in raw_model_str
                    or "gemini" in profile_name_lower
                )
                if targets_gemini:
                    raise ValueError(
                        f"Gemini $40 monthly credit protection violation: LongMemEval-S write-side job "
                        f"'{job.id}' (suite='longmemeval', kind='run', engine='{eng.name}') MUST NOT target "
                        f"Gemini (models: triage='{mod.dream_triage.model}', "
                        f"consolidate='{mod.dream_consolidate.model}', consumer='{mod.consumer.model}'). "
                        "Use DeepSeek/Qwen for write-side consolidation and kind='replay' (Frozen Brain Replay) "
                        "for Gemini evaluation."
                    )

            # Invariant 2: Replay jobs must specify a valid upstream source_job or source_run_dir
            if job.kind == "replay":
                if not job.source_job and not job.source_run_dir:
                    raise ValueError(
                        f"Replay job '{job.id}' must specify 'source_job' or 'source_run_dir'."
                    )
                if job.source_job:
                    if job.source_job == job.id:
                        raise ValueError(f"Replay job '{job.id}' cannot reference itself as source_job.")
                    if job.source_job not in all_ids:
                        raise ValueError(
                            f"Replay job '{job.id}' references unknown source_job {job.source_job!r}."
                        )
                    if job.source_job not in seen_before:
                        raise ValueError(
                            f"Replay job '{job.id}' references source_job {job.source_job!r} which appears "
                            "later in the matrix job list; order upstream write-side jobs before replays."
                        )

            seen_before.add(job.id)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, source_path: Optional[str] = None) -> "MatrixSpec":
        if not isinstance(data, dict):
            raise ValueError("Matrix specification must be a top-level mapping/object.")
        _reject_raw_api_keys(data, context="matrix")
        raw_jobs = data.get("jobs")
        if not isinstance(raw_jobs, list) or not raw_jobs:
            raise ValueError("Matrix specification must contain a non-empty 'jobs' list.")
        jobs = [MatrixJobSpec.from_dict(item) for item in raw_jobs]
        return cls(
            name=str(data.get("name") or "custom_matrix"),
            description=str(data.get("description") or ""),
            pricing_tier=str(data.get("pricing_tier") or "off_peak"),
            max_total_budget_usd=float(data.get("max_total_budget_usd", 6.00)),
            per_account_limits_usd=dict(data.get("per_account_limits_usd") or {}),
            longmemeval=dict(data.get("longmemeval") or {}),
            judge_override=data.get("judge_override"),
            jobs=jobs,
            source_path=source_path,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MatrixSpec":
        target = Path(path).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Matrix specification file not found: {target}")
        raw_text = target.read_text(encoding="utf-8")
        if target.suffix.lower() == ".json":
            parsed = json.loads(raw_text)
        else:
            parsed = yaml.safe_load(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Matrix file '{target}' must contain a top-level mapping/object.")
        parsed.setdefault("name", target.stem)
        return cls.from_dict(parsed, source_path=str(target))


def load_matrix_spec(path: Union[str, Path]) -> MatrixSpec:
    """Convenience loader for YAML/JSON MatrixSpec files."""
    return MatrixSpec.load(path)


def _synthetic_usage_for_stage(stage_key: str, model: str, count: int) -> Dict[str, int]:
    if count <= 0:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    tpl = _DRY_RUN_TOKENS[stage_key]
    pt = int(tpl["prompt"]) * count
    ct = int(tpl["completion"]) * count
    is_gemini = "gemini" in str(model or "").lower()
    thinking = int(tpl["gemini_thinking"]) * count if is_gemini else 0
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": pt + ct + thinking,
    }


def _count_l2_steps(scenario_names: Optional[List[str]]) -> Tuple[int, int, int]:
    """Count exact (triage_steps, consolidate_steps, probe_steps) from built-in L2 scenario YAMLs."""
    try:
        scenarios = load_scenarios(scenario_paths=scenario_names, scenarios_dir=DEFAULT_SCENARIOS_DIR)
        triage_calls = 0
        consolidate_calls = 0
        probes = 0
        for sc in scenarios:
            for step in sc.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                act = str(step.get("action") or "").strip().lower()
                if act == "dream":
                    triage_calls += 1
                    mock_plan = step.get("mock_plan")
                    triage_plan = mock_plan.get("triage") if isinstance(mock_plan, dict) else None
                    if not (isinstance(triage_plan, dict) and triage_plan.get("worth_recording") is False):
                        consolidate_calls += 1
                elif act == "probe":
                    probes += 1
        if triage_calls > 0 or probes > 0:
            return triage_calls, consolidate_calls, probes
    except Exception:
        pass
    return 23, 18, 9


def _resolve_runner_budget_account_key(
    job: MatrixJobSpec,
    model_profile: ModelProfile,
    judge_acct: str,
) -> str:
    """Determine budget_account_key passed to EvalRunner without mis-attributing cross-account judges."""
    if job.use_judge and model_profile.judge is not None:
        eff_judge_acct = judge_acct or infer_account_key(model_profile.judge.model)
        if job.account_key and eff_judge_acct and eff_judge_acct != job.account_key:
            # Let EvalRunner attribute each slot via infer_account_key(slot.model) so judge bills to its own account
            return ""
    return job.account_key


def _replay_report_cost_into_tracker(
    tracker: BudgetTracker,
    report: Dict[str, Any],
    job_id: str,
) -> float:
    """Replay historical verified job cost from report.json into the shared BudgetTracker."""
    cost_obj = (report.get("totals") or {}).get("cost_usd") or {}
    by_model = cost_obj.get("by_model") if isinstance(cost_obj, dict) else None
    added = 0.0
    if isinstance(by_model, dict) and by_model:
        for model_name, bucket in sorted(by_model.items()):
            if not isinstance(bucket, dict):
                continue
            pt = max(0, int(bucket.get("prompt_tokens") or 0))
            ct = max(0, int(bucket.get("completion_tokens") or 0))
            billable_out = max(ct, int(bucket.get("billable_output_tokens") or ct))
            tt = max(int(bucket.get("total_tokens") or 0), pt + billable_out)
            if pt == 0 and ct == 0 and tt == 0:
                continue
            acct = infer_account_key(model_name)
            res = tracker.record_call(
                model=model_name,
                usage={
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": tt,
                },
                stage=f"resumed:{job_id}",
                account_key=acct,
            )
            added += float(res.get("cost_usd") or 0.0)
    return round(added, 6)


def _build_lme_dataset_manifest(
    scenarios: List[Dict[str, Any]],
    *,
    source_path: Optional[Path],
    repo_root: Path,
    limit: int,
    seed: int,
    batch_char_budget: int,
    max_batches: int,
) -> Dict[str, str]:
    """Build a compact, audit-stable dataset_manifest without re-hashing a 270MB file per question."""
    manifest: Dict[str, str] = {
        "longmemeval://slice_params": json.dumps(
            {
                "limit": int(limit),
                "seed": int(seed),
                "batch_char_budget": int(batch_char_budget),
                "max_batches": int(max_batches),
                "scenario_count": len(scenarios),
            },
            sort_keys=True,
        )
    }
    if source_path is not None and source_path.is_file():
        try:
            rel_key = source_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_key = source_path.name
        manifest[rel_key] = _compute_file_sha256_streaming(source_path)

    for sc in scenarios:
        sid = str(sc.get("id") or "")
        sha = str(sc.get("_sha256") or "")
        if sid and sha:
            manifest[f"longmemeval://{sid}"] = sha
    return dict(sorted(manifest.items()))


def _extract_lme_slice_metadata(scenarios: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Extract pure non-sensitive categorical metadata (no prompts/questions/answers) per LME scenario."""
    meta_map: Dict[str, Dict[str, Any]] = {}
    for sc in scenarios:
        sid = str(sc.get("id") or "").strip()
        if not sid:
            continue
        meta = sc.get("metadata") if isinstance(sc.get("metadata"), dict) else {}
        meta_map[sid] = {
            "question_type": str(meta.get("question_type") or sc.get("category") or "unknown"),
            "is_abstention": bool(meta.get("is_abstention", False)),
            "raw_session_count": int(meta.get("raw_session_count") or 0),
            "packed_batch_count": int(meta.get("packed_batch_count") or 0),
        }
    return meta_map


def render_dry_run_markdown(plan: Dict[str, Any]) -> str:
    """Render deterministic pre-flight dry-run plan and budget verification table as Markdown."""
    safety = plan.get("safety_checks") or {}
    lines: List[str] = [
        f"# DreamWiki Evaluation Matrix Dry-Run — `{plan.get('matrix_name', 'matrix')}`",
        "",
        f"- **Pricing Tier**: `{plan.get('pricing_tier', 'off_peak')}`",
        f"- **LongMemEval-S Slice Limit**: `{plan.get('longmemeval_limit', 30)}`",
        f"- **Estimated Total Cost**: `${float(plan.get('estimated_total_usd', 0.0)):.4f}` "
        f"(hard cap: `${float(plan.get('max_total_budget_usd', 0.0)):.2f}`)",
        f"- **Gemini Write-Side Protection**: `{'PASS' if safety.get('gemini_lme_write_blocked') else 'FAIL'}`",
        f"- **Budget Pre-Flight Status**: `{'PASS' if safety.get('within_budget') else 'OVER_BUDGET'}`",
        "",
        "## Per-Account Pre-Flight Budget Estimate",
        "",
        "| Account | Estimated USD | Hard Limit USD | Headroom USD | Status |",
        "|---|---:|---:|---:|---|",
    ]

    est_by_acct = plan.get("estimated_by_account") or {}
    for acct in sorted(est_by_acct.keys()):
        row = est_by_acct[acct]
        est_usd = float(row.get("estimated_usd", 0.0))
        lim = row.get("limit_usd")
        if lim is not None:
            lim_str = f"${float(lim):.2f}"
            headroom_str = f"${float(lim) - est_usd:.4f}"
        else:
            lim_str = "uncapped"
            headroom_str = "-"
        status = "OK" if row.get("within_limit", True) else "EXCEEDS_CAP"
        lines.append(f"| `{acct}` | `${est_usd:.4f}` | {lim_str} | {headroom_str} | `{status}` |")

    lines.extend(
        [
            "",
            "## Scheduled Jobs",
            "",
            "| # | Job ID | Suite | Kind | Engine | Consumer Model | Judge | Est. Dreams | Est. Probes | Est. USD |",
            "|---:|---|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for idx, j in enumerate(plan.get("jobs") or [], start=1):
        judge_label = f"`{j['judge_model']}`" if j.get("use_judge") and j.get("judge_model") else "-"
        lines.append(
            f"| {idx} | `{j['job_id']}` | `{j['suite']}` | `{j['kind']}` | `{j['engine']}` | "
            f"`{j['consumer_model']}` | {judge_label} | {j.get('estimated_dream_calls', 0)} | "
            f"{j.get('estimated_consumer_calls', 0)} | `${float(j.get('estimated_usd', 0.0)):.4f}` |"
        )

    violations = safety.get("budget_violations") or []
    if violations:
        lines.extend(["", "## Budget Violations", ""])
        for v in violations:
            lines.append(f"- {v}")

    lines.append("")
    return "\n".join(lines)


def render_matrix_summary_markdown(matrix_report: Dict[str, Any]) -> str:
    """Render an operator-friendly Markdown summary for a completed matrix run."""
    budget = matrix_report.get("budget_summary") or {}
    lines: List[str] = [
        f"# DreamWiki Evaluation Matrix Run — `{matrix_report.get('matrix_id', 'matrix')}`",
        "",
        f"- **Matrix Spec**: `{matrix_report.get('matrix_name', '')}`",
        f"- **Pricing Tier**: `{matrix_report.get('pricing_tier', 'off_peak')}`",
        f"- **Total Spend**: `${float(budget.get('total_usd', 0.0)):.4f}` "
        f"(cap: `${float(matrix_report.get('max_total_budget_usd', 0.0)):.2f}`)",
        f"- **Budget Halted**: `{bool(matrix_report.get('budget_halted', False))}`"
        + (f" ({matrix_report.get('budget_halt_reason')})" if matrix_report.get("budget_halt_reason") else ""),
        f"- **Verified Jobs**: `{matrix_report.get('verified_job_count', 0)}/{matrix_report.get('selected_job_count', 0)}`",
        "",
        "## Job Results",
        "",
        "| Job ID | Suite | Kind | Engine | Status | Audit | Pass Rate | Dreams | Cost USD |",
        "|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for j in matrix_report.get("jobs") or []:
        pr = j.get("overall_pass_rate")
        pr_str = f"{float(pr) * 100:.1f}%" if pr is not None else "N/A"
        lines.append(
            f"| `{j.get('job_id', '')}` | `{j.get('suite', '')}` | `{j.get('kind', '')}` | "
            f"`{j.get('engine_profile', '')}` | `{j.get('status', '')}` | `{j.get('audit_verdict', '')}` | "
            f"{pr_str} | {int(j.get('dream_count') or 0)} | `${float(j.get('cost_usd') or 0.0):.4f}` |"
        )

    baseline = matrix_report.get("exported_baseline")
    if isinstance(baseline, dict) and baseline.get("written_files"):
        wf = baseline["written_files"]
        lines.extend(
            [
                "",
                "## Exported VERIFIED Baseline",
                "",
                f"- Markdown: `{wf.get('markdown', '')}`",
                f"- JSON: `{wf.get('json', '')}`",
            ]
        )

    lines.append("")
    return "\n".join(lines)


class MatrixRunner:
    """Executes declarative multi-family evaluation matrices under one shared BudgetTracker."""

    def __init__(
        self,
        spec: MatrixSpec,
        *,
        repo_root: Optional[Path] = None,
    ) -> None:
        self.spec = spec
        self.repo_root = (
            Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
        )

    def _select_jobs(self, only_jobs: Optional[Sequence[str]] = None) -> List[MatrixJobSpec]:
        enabled_jobs = [j for j in self.spec.jobs if j.enabled]
        if not only_jobs:
            return enabled_jobs
        requested: List[str] = []
        for raw in only_jobs:
            for part in str(raw or "").split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in requested:
                    requested.append(cleaned)
        if not requested:
            return enabled_jobs

        by_id = {j.id: j for j in self.spec.jobs}
        unknown = [jid for jid in requested if jid not in by_id]
        if unknown:
            raise ValueError(
                f"Unknown job ID(s) in only_jobs: {unknown}. Available: {[j.id for j in self.spec.jobs]}"
            )
        req_set = set(requested)
        return [j for j in self.spec.jobs if j.id in req_set]

    def dry_run(
        self,
        *,
        limit: Optional[int] = None,
        max_total_budget_usd: Optional[float] = None,
        pricing_tier: Optional[str] = None,
        only_jobs: Optional[Sequence[str]] = None,
        offline_mock: bool = False,
    ) -> Dict[str, Any]:
        """Compute deterministic pre-flight USD cost estimates and verify all budget/safety caps."""
        self.spec.validate_safety_invariants()

        eff_tier = normalize_pricing_tier(pricing_tier or self.spec.pricing_tier)
        eff_max_total = (
            max(0.0, float(max_total_budget_usd))
            if max_total_budget_usd is not None
            else float(self.spec.max_total_budget_usd)
        )
        eff_limit = (
            max(1, int(limit)) if limit is not None else int(self.spec.longmemeval.get("limit", 30))
        )
        lme_batch_budget = int(self.spec.longmemeval.get("batch_char_budget", 38000))
        lme_max_batches = int(self.spec.longmemeval.get("max_batches", 12))
        # Estimate ~10 batches/question at 38K char budget (capped by max_batches)
        est_batches_per_q = min(lme_max_batches, max(1, round(380000.0 / float(max(2000, lme_batch_budget)))))

        selected_jobs = self._select_jobs(only_jobs)
        per_acct_totals: Dict[str, Dict[str, Any]] = {}
        for acct, lim in self.spec.per_account_limits_usd.items():
            per_acct_totals[acct] = {
                "estimated_usd": 0.0,
                "limit_usd": round(float(lim), 6),
                "within_limit": True,
                "jobs": [],
            }

        job_estimates: List[Dict[str, Any]] = []
        total_est = 0.0

        for job in selected_jobs:
            eng, mod, judge_acct = self.spec.resolve_job_profiles(job, offline_mock=offline_mock)
            job_acct_costs: Dict[str, float] = {}

            def _add_call_est(stage_key: str, model_name: str, n_calls: int, explicit_acct: str = "") -> float:
                if n_calls <= 0:
                    return 0.0
                usage = _synthetic_usage_for_stage(stage_key, model_name, n_calls)
                est = estimate_call_cost_usd(model_name, usage, pricing_tier=eff_tier)
                usd = float(est["cost_usd"])
                acct = infer_account_key(model_name, explicit_acct)
                job_acct_costs[acct] = round(job_acct_costs.get(acct, 0.0) + usd, 6)
                return usd

            if job.suite == "l2":
                n_triage, n_consolidate, n_probes = _count_l2_steps(job.scenarios)
                if job.kind == "replay" or eng.mode == "naive_rag":
                    n_triage = 0
                    n_consolidate = 0
                n_dreams = n_triage
                n_judges = n_probes if (job.use_judge and mod.judge is not None) else 0
                if n_triage > 0:
                    _add_call_est("l2_dream_triage", mod.dream_triage.model, n_triage)
                if n_consolidate > 0:
                    _add_call_est("l2_dream_consolidate", mod.dream_consolidate.model, n_consolidate)
                _add_call_est("l2_consumer", mod.consumer.model, n_probes)
                if n_judges > 0 and mod.judge is not None:
                    _add_call_est("judge", mod.judge.model, n_judges, explicit_acct=judge_acct)
            else:
                n_probes = eff_limit
                if job.kind == "replay" or eng.mode == "naive_rag":
                    n_dreams = 0
                else:
                    n_dreams = eff_limit * est_batches_per_q
                n_judges = n_probes if (job.use_judge and mod.judge is not None) else 0
                if n_dreams > 0:
                    _add_call_est("lme_dream_triage", mod.dream_triage.model, n_dreams)
                    _add_call_est("lme_dream_consolidate", mod.dream_consolidate.model, n_dreams)
                _add_call_est("lme_consumer", mod.consumer.model, n_probes)
                if n_judges > 0 and mod.judge is not None:
                    _add_call_est("judge", mod.judge.model, n_judges, explicit_acct=judge_acct)

            job_total = round(sum(job_acct_costs.values()), 6)
            total_est += job_total

            for acct, usd in job_acct_costs.items():
                entry = per_acct_totals.setdefault(
                    acct,
                    {
                        "estimated_usd": 0.0,
                        "limit_usd": (
                            round(float(self.spec.per_account_limits_usd[acct]), 6)
                            if acct in self.spec.per_account_limits_usd
                            else None
                        ),
                        "within_limit": True,
                        "jobs": [],
                    },
                )
                entry["estimated_usd"] = round(float(entry["estimated_usd"]) + usd, 6)
                if job.id not in entry["jobs"]:
                    entry["jobs"].append(job.id)

            safe_mod = mod.to_safe_dict()
            api_keys_configured: Dict[str, bool] = {
                "dream_triage": bool((safe_mod.get("dream_triage") or {}).get("api_key_configured")),
                "dream_consolidate": bool((safe_mod.get("dream_consolidate") or {}).get("api_key_configured")),
                "consumer": bool((safe_mod.get("consumer") or {}).get("api_key_configured")),
            }
            if safe_mod.get("judge") is not None:
                api_keys_configured["judge"] = bool((safe_mod.get("judge") or {}).get("api_key_configured"))

            job_estimates.append(
                {
                    "job_id": job.id,
                    "suite": job.suite,
                    "kind": job.kind,
                    "family": job.family or infer_account_key(mod.consumer.model, job.account_key),
                    "engine": eng.name,
                    "engine_mode": eng.mode,
                    "dream_batch_char_budget": eng.dream_batch_char_budget,
                    "model_profile": mod.name,
                    "dream_triage_model": mod.dream_triage.model,
                    "dream_consolidate_model": mod.dream_consolidate.model,
                    "consumer_model": mod.consumer.model,
                    "judge_model": mod.judge.model if (job.use_judge and mod.judge is not None) else None,
                    "source_job": job.source_job,
                    "use_judge": job.use_judge,
                    "estimated_dream_calls": n_dreams,
                    "estimated_consumer_calls": n_probes,
                    "estimated_judge_calls": n_judges,
                    "estimated_usd": job_total,
                    "estimated_by_account": dict(sorted(job_acct_costs.items())),
                    "api_keys_configured": api_keys_configured,
                }
            )

        total_est = round(total_est, 6)
        violations: List[str] = []
        within_total = total_est <= eff_max_total + 1e-9
        if not within_total:
            violations.append(
                f"Estimated total ${total_est:.4f} exceeds max_total_budget_usd=${eff_max_total:.2f}."
            )

        within_accounts = True
        for acct, entry in sorted(per_acct_totals.items()):
            lim = entry.get("limit_usd")
            if lim is not None:
                ok = float(entry["estimated_usd"]) <= float(lim) + 1e-9
                entry["within_limit"] = ok
                if not ok:
                    within_accounts = False
                    violations.append(
                        f"Account '{acct}' estimated ${float(entry['estimated_usd']):.4f} "
                        f"exceeds per-account limit ${float(lim):.2f}."
                    )

        plan: Dict[str, Any] = {
            "schema_version": MATRIX_SCHEMA_VERSION,
            "matrix_name": self.spec.name,
            "pricing_tier": eff_tier,
            "offline_mock": bool(offline_mock),
            "longmemeval_limit": eff_limit,
            "longmemeval_batch_char_budget": lme_batch_budget,
            "longmemeval_max_batches": lme_max_batches,
            "max_total_budget_usd": round(eff_max_total, 6),
            "per_account_limits_usd": {
                k: round(float(v), 6) for k, v in sorted(self.spec.per_account_limits_usd.items())
            },
            "estimated_total_usd": total_est,
            "estimated_by_account": dict(sorted(per_acct_totals.items())),
            "jobs": job_estimates,
            "safety_checks": {
                "gemini_lme_write_blocked": True,
                "within_total_budget": within_total,
                "within_account_budgets": within_accounts,
                "within_budget": bool(within_total and within_accounts),
                "budget_violations": violations,
            },
        }
        plan["markdown"] = render_dry_run_markdown(plan)
        return plan

    def _try_load_resumed_verified_job(
        self,
        job_dir: Path,
    ) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
        """Load (manifest, report, audit_report) if job_dir already completed with VERIFIED verdict."""
        audit_path = job_dir / "audit_report.json"
        report_path = job_dir / "report.json"
        manifest_path = job_dir / "manifest.json"
        if not (audit_path.is_file() and report_path.is_file() and manifest_path.is_file()):
            return None
        try:
            audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not (isinstance(audit_data, dict) and isinstance(report_data, dict) and isinstance(manifest_data, dict)):
            return None
        if str(audit_data.get("verdict") or "").strip().upper() != "VERIFIED":
            return None
        if bool(manifest_data.get("budget_halted", False)):
            return None
        return manifest_data, report_data, audit_data

    def run(
        self,
        *,
        runs_dir: Optional[Union[str, Path]] = None,
        matrix_id: Optional[str] = None,
        limit: Optional[int] = None,
        seed: Optional[int] = None,
        max_total_budget_usd: Optional[float] = None,
        pricing_tier: Optional[str] = None,
        offline_mock: bool = False,
        use_real_embeddings: bool = False,
        only_jobs: Optional[Sequence[str]] = None,
        resume: bool = False,
        download_dataset: bool = False,
        proxy: Optional[str] = None,
        export_baseline: Optional[Union[str, Path]] = None,
        strict_verified: bool = False,
        synthetic_longmemeval: Optional[bool] = None,
        models_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Execute matrix jobs sequentially under one shared BudgetTracker and audit every bundle."""
        self.spec.validate_safety_invariants()

        selected_jobs = self._select_jobs(only_jobs)
        eff_tier = normalize_pricing_tier(pricing_tier or self.spec.pricing_tier)
        eff_max_total = (
            max(0.0, float(max_total_budget_usd))
            if max_total_budget_usd is not None
            else float(self.spec.max_total_budget_usd)
        )
        eff_limit = (
            max(1, int(limit)) if limit is not None else int(self.spec.longmemeval.get("limit", 30))
        )
        eff_seed = int(seed) if seed is not None else int(self.spec.longmemeval.get("seed", 42))
        lme_batch_budget = int(self.spec.longmemeval.get("batch_char_budget", 38000))
        lme_max_batches = int(self.spec.longmemeval.get("max_batches", 12))
        lme_include_abs = bool(self.spec.longmemeval.get("include_abstention", True))
        lme_scope = str(self.spec.longmemeval.get("scope", "global"))
        lme_sessions_per_q = int(self.spec.longmemeval.get("sessions_per_question", 40))

        runs_root = (
            Path(runs_dir).resolve() if runs_dir is not None else (self.repo_root / "eval" / "runs")
        )
        resolved_matrix_id = str(matrix_id or "").strip() or _default_matrix_id(self.spec.name)
        matrix_run_dir = (runs_root / resolved_matrix_id).resolve()
        jobs_root = matrix_run_dir / "jobs"
        jobs_root.mkdir(parents=True, exist_ok=True)

        shared_tracker = BudgetTracker(
            max_budget_usd=eff_max_total,
            pricing_tier=eff_tier,
            per_account_limits=dict(self.spec.per_account_limits_usd),
        )

        # Prepare LongMemEval-S slice once if any selected job needs it
        needs_lme = any(j.suite == "longmemeval" for j in selected_jobs)
        lme_scenarios: Optional[List[Dict[str, Any]]] = None
        lme_dataset_manifest: Optional[Dict[str, str]] = None
        lme_slice_metadata: Dict[str, Dict[str, Any]] = {}
        lme_source_kind = "none"

        if needs_lme:
            use_synthetic = (
                bool(synthetic_longmemeval)
                if synthetic_longmemeval is not None
                else bool(offline_mock or self.spec.longmemeval.get("synthetic", False))
            )
            if use_synthetic:
                raw_records = build_synthetic_longmemeval_sample(
                    num_questions=max(eff_limit, 30),
                    sessions_per_question=lme_sessions_per_q,
                    seed=eff_seed,
                )
                lme_source_path: Optional[Path] = None
                lme_source_kind = "synthetic"
            else:
                raw_cache = self.spec.longmemeval.get("cache_dir")
                if raw_cache:
                    cache_p = Path(str(raw_cache))
                    cache_dir = cache_p if cache_p.is_absolute() else (self.repo_root / cache_p)
                else:
                    cache_dir = DEFAULT_CACHE_DIR
                raw_records, lme_source_path = load_longmemeval_dataset(
                    cache_dir=cache_dir,
                    filename=str(self.spec.longmemeval.get("filename") or "longmemeval_s_cleaned.json"),
                    download=bool(download_dataset),
                    proxy=proxy,
                )
                lme_source_kind = "dataset_file"

            lme_scenarios = convert_slice_to_scenarios(
                raw_records,
                limit=eff_limit,
                seed=eff_seed,
                batch_char_budget=lme_batch_budget,
                max_batches=lme_max_batches,
                include_abstention=lme_include_abs,
                scope=lme_scope,
                source_path=lme_source_path,
            )
            lme_dataset_manifest = _build_lme_dataset_manifest(
                lme_scenarios,
                source_path=lme_source_path,
                repo_root=self.repo_root,
                limit=eff_limit,
                seed=eff_seed,
                batch_char_budget=lme_batch_budget,
                max_batches=lme_max_batches,
            )
            lme_slice_metadata = _extract_lme_slice_metadata(lme_scenarios)

        eval_runner = EvalRunner(
            repo_root=self.repo_root,
            runs_dir=jobs_root,
            use_real_embeddings=bool(use_real_embeddings),
            models_dir=Path(models_dir).resolve() if models_dir is not None else None,
        )

        completed_job_dirs: Dict[str, Path] = {}
        job_records: List[Dict[str, Any]] = []
        matrix_budget_halted = False
        matrix_budget_halt_reason = ""

        for job in selected_jobs:
            eng_prof, mod_prof, judge_acct = self.spec.resolve_job_profiles(
                job, offline_mock=offline_mock
            )
            job_dir = (jobs_root / job.id).resolve()
            family_label = job.family or infer_account_key(mod_prof.consumer.model, job.account_key)

            # 1. Resume check: skip already-completed VERIFIED jobs and restore their cost
            if resume:
                resumed = self._try_load_resumed_verified_job(job_dir)
                if resumed is not None:
                    r_manifest, r_report, r_audit = resumed
                    resumed_cost = _replay_report_cost_into_tracker(shared_tracker, r_report, job.id)
                    completed_job_dirs[job.id] = job_dir
                    totals = r_report.get("totals") or {}
                    metrics = r_report.get("metrics") or {}
                    job_records.append(
                        {
                            "job_id": job.id,
                            "run_id": str(r_manifest.get("run_id") or job.id),
                            "run_dir": str(job_dir),
                            "suite": job.suite,
                            "kind": job.kind,
                            "family": family_label,
                            "source_job": job.source_job,
                            "engine_profile": eng_prof.name,
                            "engine_mode": eng_prof.mode,
                            "model_profile": mod_prof.name,
                            "status": "resumed_verified",
                            "resumed": True,
                            "budget_halted": False,
                            "budget_halt_reason": "",
                            "audit_verdict": "VERIFIED",
                            "audit_findings": int((r_audit.get("summary") or {}).get("total_findings", 0)),
                            "trace_sha256": str(r_report.get("trace_sha256") or ""),
                            "dataset_manifest_sha256": str(
                                (r_report.get("manifest_summary") or {}).get("dataset_manifest_sha256") or ""
                            ),
                            "probe_count": int(totals.get("probe_count") or 0),
                            "passed_count": int(totals.get("passed_count") or 0),
                            "failed_count": int(totals.get("failed_count") or 0),
                            "overall_pass_rate": (metrics.get("overall_pass_rate") or {}).get("value"),
                            "dream_count": int(totals.get("dream_count") or 0),
                            "cost_usd": resumed_cost,
                            "error": "",
                        }
                    )
                    continue

            # 2. Check shared budget circuit-breaker before launching next job
            if not matrix_budget_halted:
                if shared_tracker.halted:
                    matrix_budget_halted = True
                    matrix_budget_halt_reason = shared_tracker.halt_reason
                else:
                    try:
                        shared_tracker.check_budget()
                    except BudgetExceededError as exc:
                        matrix_budget_halted = True
                        matrix_budget_halt_reason = str(exc)

            if matrix_budget_halted:
                job_records.append(
                    {
                        "job_id": job.id,
                        "run_id": job.id,
                        "run_dir": str(job_dir),
                        "suite": job.suite,
                        "kind": job.kind,
                        "family": family_label,
                        "source_job": job.source_job,
                        "engine_profile": eng_prof.name,
                        "engine_mode": eng_prof.mode,
                        "model_profile": mod_prof.name,
                        "status": "skipped_budget_halted",
                        "resumed": False,
                        "budget_halted": True,
                        "budget_halt_reason": matrix_budget_halt_reason,
                        "audit_verdict": "SKIPPED",
                        "audit_findings": 0,
                        "trace_sha256": "",
                        "dataset_manifest_sha256": "",
                        "probe_count": 0,
                        "passed_count": 0,
                        "failed_count": 0,
                        "overall_pass_rate": None,
                        "dream_count": 0,
                        "cost_usd": 0.0,
                        "error": "",
                    }
                )
                continue

            # 3. Resolve upstream source_run_dir for replay jobs
            source_run_dir: Optional[Path] = None
            if job.kind == "replay":
                if job.source_job:
                    if job.source_job in completed_job_dirs:
                        source_run_dir = completed_job_dirs[job.source_job]
                    else:
                        cand_dir = (jobs_root / job.source_job).resolve()
                        if (cand_dir / "manifest.json").is_file() and (cand_dir / "trace.jsonl").is_file():
                            source_run_dir = cand_dir
                elif job.source_run_dir:
                    cand_dir = Path(job.source_run_dir)
                    if not cand_dir.is_absolute():
                        cand_dir = (self.repo_root / cand_dir).resolve()
                    if (cand_dir / "manifest.json").is_file() and (cand_dir / "trace.jsonl").is_file():
                        source_run_dir = cand_dir

                if source_run_dir is None:
                    job_records.append(
                        {
                            "job_id": job.id,
                            "run_id": job.id,
                            "run_dir": str(job_dir),
                            "suite": job.suite,
                            "kind": job.kind,
                            "family": family_label,
                            "source_job": job.source_job,
                            "engine_profile": eng_prof.name,
                            "engine_mode": eng_prof.mode,
                            "model_profile": mod_prof.name,
                            "status": "skipped_missing_source",
                            "resumed": False,
                            "budget_halted": False,
                            "budget_halt_reason": "",
                            "audit_verdict": "SKIPPED",
                            "audit_findings": 0,
                            "trace_sha256": "",
                            "dataset_manifest_sha256": "",
                            "probe_count": 0,
                            "passed_count": 0,
                            "failed_count": 0,
                            "overall_pass_rate": None,
                            "dream_count": 0,
                            "cost_usd": 0.0,
                            "error": f"Upstream source_job '{job.source_job or job.source_run_dir}' not available.",
                        }
                    )
                    continue

            # Clean stale incomplete job_dir before executing so CausalTraceWriter starts fresh
            if job_dir.exists():
                _rmtree_force(job_dir)

            runner_acct_key = _resolve_runner_budget_account_key(job, mod_prof, judge_acct)

            try:
                if job.kind == "replay":
                    assert source_run_dir is not None
                    run_res = eval_runner.replay(
                        source_run_dir=source_run_dir,
                        engine_profile=eng_prof,
                        model_profile=mod_prof,
                        run_id=job.id,
                        use_judge=bool(job.use_judge),
                        scenarios_override=lme_scenarios if job.suite == "longmemeval" else None,
                        pricing_tier=eff_tier,
                        budget_tracker=shared_tracker,
                        budget_account_key=runner_acct_key,
                        dataset_manifest_override=lme_dataset_manifest if job.suite == "longmemeval" else None,
                    )
                else:
                    if job.suite == "longmemeval":
                        assert lme_scenarios is not None
                        run_res = eval_runner.run(
                            engine_profile=eng_prof,
                            model_profile=mod_prof,
                            run_id=job.id,
                            use_judge=bool(job.use_judge),
                            scenarios_override=lme_scenarios,
                            pricing_tier=eff_tier,
                            budget_tracker=shared_tracker,
                            budget_account_key=runner_acct_key,
                            dataset_manifest_override=lme_dataset_manifest,
                            max_workers=1 if offline_mock else 8,
                        )
                    else:
                        run_res = eval_runner.run(
                            engine_profile=eng_prof,
                            model_profile=mod_prof,
                            scenario_paths=job.scenarios,
                            run_id=job.id,
                            use_judge=bool(job.use_judge),
                            pricing_tier=eff_tier,
                            budget_tracker=shared_tracker,
                            budget_account_key=runner_acct_key,
                            max_workers=1 if offline_mock else 3,
                        )

                actual_run_dir = Path(str(run_res["run_dir"])).resolve()
                audit_res = audit_run(actual_run_dir, write_files=True)
                audit_verdict = str(audit_res.get("verdict") or "INVALID").upper()
                job_halted = bool(run_res.get("budget_halted", False))
                job_halt_reason = str(run_res.get("budget_halt_reason") or "")

                if job_halted or shared_tracker.halted:
                    matrix_budget_halted = True
                    matrix_budget_halt_reason = (
                        job_halt_reason or shared_tracker.halt_reason or "Budget limit reached."
                    )

                if not job_halted:
                    completed_job_dirs[job.id] = actual_run_dir

                report_data = run_res.get("report") if isinstance(run_res.get("report"), dict) else {}
                totals = report_data.get("totals") or {}
                metrics = report_data.get("metrics") or {}
                cost_obj = totals.get("cost_usd") if isinstance(totals.get("cost_usd"), dict) else {}

                job_records.append(
                    {
                        "job_id": job.id,
                        "run_id": str(run_res.get("run_id") or job.id),
                        "run_dir": str(actual_run_dir),
                        "suite": job.suite,
                        "kind": job.kind,
                        "family": family_label,
                        "source_job": job.source_job,
                        "engine_profile": eng_prof.name,
                        "engine_mode": eng_prof.mode,
                        "model_profile": mod_prof.name,
                        "status": "budget_halted" if job_halted else "completed",
                        "resumed": False,
                        "budget_halted": job_halted,
                        "budget_halt_reason": job_halt_reason,
                        "audit_verdict": audit_verdict,
                        "audit_findings": int((audit_res.get("summary") or {}).get("total_findings", 0)),
                        "trace_sha256": str(report_data.get("trace_sha256") or ""),
                        "dataset_manifest_sha256": str(
                            (report_data.get("manifest_summary") or {}).get("dataset_manifest_sha256") or ""
                        ),
                        "probe_count": int(totals.get("probe_count") or 0),
                        "passed_count": int(totals.get("passed_count") or 0),
                        "failed_count": int(totals.get("failed_count") or 0),
                        "overall_pass_rate": (metrics.get("overall_pass_rate") or {}).get("value"),
                        "dream_count": int(totals.get("dream_count") or 0),
                        "cost_usd": round(float(cost_obj.get("total_usd") or 0.0), 6),
                        "error": "",
                    }
                )
            except Exception as exc:
                safe_err = str(sanitize_payload(f"{type(exc).__name__}: {exc}"))
                job_records.append(
                    {
                        "job_id": job.id,
                        "run_id": job.id,
                        "run_dir": str(job_dir),
                        "suite": job.suite,
                        "kind": job.kind,
                        "family": family_label,
                        "source_job": job.source_job,
                        "engine_profile": eng_prof.name,
                        "engine_mode": eng_prof.mode,
                        "model_profile": mod_prof.name,
                        "status": "error",
                        "resumed": False,
                        "budget_halted": False,
                        "budget_halt_reason": "",
                        "audit_verdict": "ERROR",
                        "audit_findings": 0,
                        "trace_sha256": "",
                        "dataset_manifest_sha256": "",
                        "probe_count": 0,
                        "passed_count": 0,
                        "failed_count": 0,
                        "overall_pass_rate": None,
                        "dream_count": 0,
                        "cost_usd": 0.0,
                        "error": safe_err,
                    }
                )

        budget_snapshot = shared_tracker.summary()
        verified_count = sum(1 for r in job_records if r.get("audit_verdict") == "VERIFIED")
        all_verified = bool(job_records) and verified_count == len(job_records) and not matrix_budget_halted

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        matrix_manifest: Dict[str, Any] = sanitize_payload(
            {
                "schema_version": MATRIX_SCHEMA_VERSION,
                "matrix_id": resolved_matrix_id,
                "matrix_name": self.spec.name,
                "description": self.spec.description,
                "created_at": now_iso,
                "matrix_run_dir": str(matrix_run_dir),
                "spec_path": self.spec.source_path,
                "pricing_tier": eff_tier,
                "max_total_budget_usd": round(eff_max_total, 6),
                "per_account_limits_usd": {
                    k: round(float(v), 6) for k, v in sorted(self.spec.per_account_limits_usd.items())
                },
                "offline_mock": bool(offline_mock),
                "use_real_embeddings": bool(use_real_embeddings),
                "resume": bool(resume),
                "longmemeval": {
                    "limit": eff_limit,
                    "seed": eff_seed,
                    "batch_char_budget": lme_batch_budget,
                    "max_batches": lme_max_batches,
                    "source_kind": lme_source_kind,
                },
                "longmemeval_slice_metadata": lme_slice_metadata,
                "selected_job_ids": [j.id for j in selected_jobs],
                "jobs": [
                    {
                        "job_id": r["job_id"],
                        "run_id": r["run_id"],
                        "run_dir": r["run_dir"],
                        "suite": r["suite"],
                        "kind": r["kind"],
                        "family": r["family"],
                        "source_job": r["source_job"],
                        "status": r["status"],
                        "audit_verdict": r["audit_verdict"],
                    }
                    for r in job_records
                ],
            }
        )
        (matrix_run_dir / "matrix_manifest.json").write_text(
            json.dumps(matrix_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        matrix_report: Dict[str, Any] = sanitize_payload(
            {
                "schema_version": MATRIX_SCHEMA_VERSION,
                "matrix_id": resolved_matrix_id,
                "matrix_name": self.spec.name,
                "generated_at": now_iso,
                "matrix_run_dir": str(matrix_run_dir),
                "pricing_tier": eff_tier,
                "max_total_budget_usd": round(eff_max_total, 6),
                "per_account_limits_usd": {
                    k: round(float(v), 6) for k, v in sorted(self.spec.per_account_limits_usd.items())
                },
                "offline_mock": bool(offline_mock),
                "budget_halted": matrix_budget_halted,
                "budget_halt_reason": matrix_budget_halt_reason,
                "budget_summary": budget_snapshot,
                "selected_job_count": len(job_records),
                "verified_job_count": verified_count,
                "all_jobs_verified": all_verified,
                "longmemeval": {
                    "limit": eff_limit,
                    "seed": eff_seed,
                    "batch_char_budget": lme_batch_budget,
                    "max_batches": lme_max_batches,
                    "source_kind": lme_source_kind,
                },
                "longmemeval_slice_metadata": lme_slice_metadata,
                "jobs": job_records,
            }
        )

        (matrix_run_dir / "matrix_report.json").write_text(
            json.dumps(matrix_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        exported_baseline: Optional[Dict[str, Any]] = None
        if export_baseline is not None:
            exported_baseline = summarize_verified_matrix(
                matrix_report,
                out_prefix=export_baseline,
                strict_all_verified=bool(strict_verified),
            )
            matrix_report["exported_baseline"] = {
                "all_jobs_verified": exported_baseline["all_jobs_verified"],
                "verified_job_count": exported_baseline["verified_job_count"],
                "excluded_unverified_count": exported_baseline["excluded_unverified_count"],
                "written_files": exported_baseline.get("written_files") or {},
            }
            (matrix_run_dir / "matrix_report.json").write_text(
                json.dumps(matrix_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        matrix_report["markdown"] = render_matrix_summary_markdown(matrix_report)
        if exported_baseline is not None:
            matrix_report["verified_summary"] = exported_baseline
        return matrix_report


def _load_lme_metadata_from_run(
    job_run_dir: Path,
    manifest: Dict[str, Any],
    fallback_slice_meta: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Resolve scenario_id -> {question_type, is_abstention} from matrix metadata or run runtime snapshot."""
    merged: Dict[str, Dict[str, Any]] = dict(fallback_slice_meta or {})
    candidates: List[Path] = [job_run_dir / "_runtime" / "scenarios_override.json"]
    src_run_dir_raw = manifest.get("source_run_dir")
    if src_run_dir_raw:
        candidates.append(Path(str(src_run_dir_raw)) / "_runtime" / "scenarios_override.json")

    for snap_path in candidates:
        if not snap_path.is_file():
            continue
        try:
            loaded = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(loaded, list):
            continue
        for sc in loaded:
            if not isinstance(sc, dict):
                continue
            sid = str(sc.get("id") or "").strip()
            if not sid:
                continue
            meta = sc.get("metadata") if isinstance(sc.get("metadata"), dict) else {}
            qtype = str(meta.get("question_type") or sc.get("category") or "").strip()
            is_abs = bool(meta.get("is_abstention", False))
            if not qtype:
                for step in sc.get("steps") or []:
                    if isinstance(step, dict) and step.get("action") == "probe":
                        ac = ((step.get("expected") or {}).get("answer_checks")) or {}
                        if isinstance(ac, dict):
                            qtype = str(ac.get("question_type") or "").strip()
                            is_abs = bool(ac.get("is_abstention", is_abs))
                            break
            merged[sid] = {
                "question_type": qtype or "unknown",
                "is_abstention": is_abs,
                "raw_session_count": int(meta.get("raw_session_count") or 0),
                "packed_batch_count": int(meta.get("packed_batch_count") or 0),
            }
        break
    return merged


def _compact_metrics(raw_metrics: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for key in sorted(raw_metrics.keys()):
        m = raw_metrics.get(key)
        if not isinstance(m, dict):
            continue
        out[key] = {
            "value": m.get("value"),
            "numerator": int(m.get("numerator") or 0),
            "denominator": int(m.get("denominator") or 0),
        }
    return out


def _compact_failure_buckets(raw_buckets: Dict[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for key in sorted(raw_buckets.keys()):
        val = raw_buckets.get(key)
        if isinstance(val, dict):
            out[key] = int(val.get("count") or 0)
        elif isinstance(val, int):
            out[key] = val
    return out


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.1f}%"


def render_verified_baseline_markdown(summary: Dict[str, Any]) -> str:
    """Render pure-aggregated VERIFIED baseline summary into sanitized Markdown."""
    limits = summary.get("budget_limits") or {}
    cost_sum = summary.get("cost_summary") or {}
    lines: List[str] = [
        f"# DreamWiki Verified Evaluation Baseline — `{summary.get('matrix_name', 'matrix')}`",
        "",
        "> Strictly aggregated from `VERIFIED` four-layer reverse-audited run bundles only. "
        "Contains zero prompts, zero raw LLM responses, zero host paths, and zero credentials.",
        "",
        "## Overview",
        "",
        f"- **Schema Version**: `{summary.get('schema_version', MATRIX_SCHEMA_VERSION)}`",
        f"- **Matrix ID**: `{summary.get('matrix_id', '')}`",
        f"- **Code Commit**: `{summary.get('code_commit_sha', 'unknown')}`",
        f"- **Pricing Tier**: `{summary.get('pricing_tier', 'off_peak')}`",
        f"- **Verified Jobs**: `{summary.get('verified_job_count', 0)}` / `{summary.get('total_jobs_in_matrix', 0)}` "
        f"(excluded unverified: `{summary.get('excluded_unverified_count', 0)}`)",
        f"- **Verified Total Spend**: `${float(cost_sum.get('total_usd', 0.0)):.4f}` "
        f"(hard total cap: `${float(limits.get('max_total_budget_usd', 0.0)):.2f}`)",
        "",
    ]

    l2_rows = summary.get("l2_summary") or []
    if l2_rows:
        lines.extend(
            [
                "## L2 7-Scenario Suite (VERIFIED Only)",
                "",
                "| Job ID | Family | Engine | Consumer Model | Pass Rate | Whitebox | Consumer | Dreams | Latency (ms) | Cost USD | Audit |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for r in l2_rows:
            models = r.get("models") or {}
            lat = r.get("latency_ms") or {}
            lines.append(
                f"| `{r['job_id']}` | `{r['family']}` | `{r['engine_profile']}` | "
                f"`{models.get('consumer', '')}` | {_fmt_pct(r.get('overall_pass_rate'))} "
                f"({r.get('passed_count', 0)}/{r.get('probe_count', 0)}) | "
                f"{_fmt_pct(r.get('whitebox_pass_rate'))} | {_fmt_pct(r.get('consumer_pass_rate'))} | "
                f"{int(r.get('dream_count') or 0)} | {float(lat.get('total_ms') or 0.0):.1f} | "
                f"`${float(r.get('cost_usd') or 0.0):.4f}` | `{r.get('audit_verdict', 'VERIFIED')}` |"
            )
        lines.append("")

    lme_rows = summary.get("longmemeval_summary") or []
    if lme_rows:
        lines.extend(
            [
                "## LongMemEval-S Benchmark (VERIFIED Only)",
                "",
                "| Job ID | Kind | Family | Engine | Consumer Model | Judge Model | Accuracy | Abstention | Dreams | Latency (ms) | Cost USD | Audit |",
                "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for r in lme_rows:
            models = r.get("models") or {}
            lat = r.get("latency_ms") or {}
            abs_info = r.get("abstention") or {}
            abs_str = (
                f"{_fmt_pct(abs_info.get('accuracy'))} ({abs_info.get('passed', 0)}/{abs_info.get('total', 0)})"
                if int(abs_info.get("total") or 0) > 0
                else "N/A"
            )
            lines.append(
                f"| `{r['job_id']}` | `{r['kind']}` | `{r['family']}` | `{r['engine_profile']}` | "
                f"`{models.get('consumer', '')}` | `{models.get('judge') or '-'}` | "
                f"{_fmt_pct(r.get('overall_pass_rate'))} ({r.get('passed_count', 0)}/{r.get('probe_count', 0)}) | "
                f"{abs_str} | {int(r.get('dream_count') or 0)} | {float(lat.get('total_ms') or 0.0):.1f} | "
                f"`${float(r.get('cost_usd') or 0.0):.4f}` | `{r.get('audit_verdict', 'VERIFIED')}` |"
            )
        lines.append("")

        # Question-type breakdown matrix
        all_qtypes: List[str] = list(LONGMEMEVAL_QUESTION_TYPES)
        for r in lme_rows:
            for qt in sorted((r.get("by_question_type") or {}).keys()):
                if qt not in all_qtypes:
                    all_qtypes.append(qt)

        present_qtypes = [
            qt
            for qt in all_qtypes
            if any(int(((r.get("by_question_type") or {}).get(qt) or {}).get("total") or 0) > 0 for r in lme_rows)
        ]
        if present_qtypes:
            header_cols = " | ".join(present_qtypes)
            sep_cols = " | ".join("---:" for _ in present_qtypes)
            lines.extend(
                [
                    "### LongMemEval-S Accuracy by Question Type",
                    "",
                    f"| Job ID | {header_cols} |",
                    f"|---|{sep_cols}|",
                ]
            )
            for r in lme_rows:
                bqt = r.get("by_question_type") or {}
                cells: List[str] = []
                for qt in present_qtypes:
                    cell = bqt.get(qt) or {}
                    tot = int(cell.get("total") or 0)
                    if tot > 0:
                        cells.append(f"{_fmt_pct(cell.get('accuracy'))} ({int(cell.get('passed') or 0)}/{tot})")
                    else:
                        cells.append("-")
                lines.append(f"| `{r['job_id']}` | {' | '.join(cells)} |")
            lines.append("")

    # Cost ledger by account & model
    by_acct = cost_sum.get("by_account") or {}
    if by_acct:
        lines.extend(
            [
                "## Verified Spend by Account",
                "",
                "| Account | Spend USD | Cap USD | Status | Calls | Prompt Tokens | Completion Tokens | Thinking Tokens | Total Tokens |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for acct in sorted(by_acct.keys()):
            a = by_acct[acct]
            lim = a.get("limit_usd")
            lim_str = f"`${float(lim):.2f}`" if lim is not None else "uncapped"
            status_str = "OK" if a.get("within_limit", True) else "EXCEEDS_CAP"
            lines.append(
                f"| `{acct}` | `${float(a.get('cost_usd') or 0.0):.4f}` | {lim_str} | `{status_str}` | "
                f"{int(a.get('calls') or 0)} | {int(a.get('prompt_tokens') or 0)} | "
                f"{int(a.get('completion_tokens') or 0)} | {int(a.get('thinking_tokens') or 0)} | "
                f"{int(a.get('total_tokens') or 0)} |"
            )
        lines.append("")

    by_model = cost_sum.get("by_model") or {}
    if by_model:
        lines.extend(
            [
                "## Verified Spend by Model",
                "",
                "| Model | Account | Spend USD | Calls | Prompt Tokens | Completion Tokens | Thinking Tokens | Total Tokens |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model_name in sorted(by_model.keys()):
            m = by_model[model_name]
            lines.append(
                f"| `{model_name}` | `{m.get('account_key', '')}` | `${float(m.get('cost_usd') or 0.0):.4f}` | "
                f"{int(m.get('calls') or 0)} | {int(m.get('prompt_tokens') or 0)} | "
                f"{int(m.get('completion_tokens') or 0)} | {int(m.get('thinking_tokens') or 0)} | "
                f"{int(m.get('total_tokens') or 0)} |"
            )
        lines.append("")

    excluded = summary.get("excluded_unverified_jobs") or []
    if excluded:
        lines.extend(
            [
                "## Excluded Unverified Jobs",
                "",
                "| Job ID | Suite | Kind | Verdict | Reason |",
                "|---|---|---|---|---|",
            ]
        )
        for ex in excluded:
            reason_clean = str(ex.get("reason") or "").replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| `{ex.get('job_id', '')}` | `{ex.get('suite', '')}` | `{ex.get('kind', '')}` | "
                f"`{ex.get('verdict', 'UNVERIFIED')}` | {reason_clean} |"
            )
        lines.append("")

    fps = summary.get("audit_fingerprints") or []
    if fps:
        lines.extend(
            [
                "## Audit Fingerprints (VERIFIED)",
                "",
                "| Job ID | Run ID | Verdict | Trace SHA-256 | Dataset Manifest SHA-256 |",
                "|---|---|---|---|---|",
            ]
        )
        for fp in fps:
            lines.append(
                f"| `{fp.get('job_id', '')}` | `{fp.get('run_id', '')}` | `{fp.get('verdict', 'VERIFIED')}` | "
                f"`{str(fp.get('trace_sha256') or '')[:16]}` | "
                f"`{str(fp.get('dataset_manifest_sha256') or '')[:16]}` |"
            )
        lines.append("")

    return "\n".join(lines)


def _normalize_baseline_prefix(out_prefix: Union[str, Path]) -> Tuple[Path, Path]:
    raw = str(out_prefix)
    if raw.lower().endswith(".json"):
        stem = raw[:-5]
    elif raw.lower().endswith(".md"):
        stem = raw[:-3]
    else:
        stem = raw
    return Path(f"{stem}.md"), Path(f"{stem}.json")


def summarize_verified_matrix(
    matrix_result_or_dir: Union[Dict[str, Any], str, Path],
    *,
    out_prefix: Optional[Union[str, Path]] = None,
    strict_all_verified: bool = False,
) -> Dict[str, Any]:
    """Build a pure-aggregated, secret-checked baseline summary strictly from VERIFIED audit reports."""
    matrix_dir: Optional[Path] = None
    matrix_data: Dict[str, Any] = {}

    if isinstance(matrix_result_or_dir, (str, Path)):
        matrix_dir = Path(matrix_result_or_dir).resolve()
        if not matrix_dir.is_dir():
            raise FileNotFoundError(f"Matrix directory not found: {matrix_dir}")
        for fname in ("matrix_report.json", "matrix_manifest.json"):
            cand = matrix_dir / fname
            if cand.is_file():
                matrix_data = json.loads(cand.read_text(encoding="utf-8"))
                break
        if not matrix_data:
            # Discover job bundles directly under jobs/ or matrix_dir
            jobs_parent = matrix_dir / "jobs" if (matrix_dir / "jobs").is_dir() else matrix_dir
            discovered: List[Dict[str, Any]] = []
            for child in sorted(jobs_parent.iterdir()):
                if child.is_dir() and (child / "manifest.json").is_file():
                    discovered.append({"job_id": child.name, "run_dir": str(child)})
            matrix_data = {
                "matrix_id": matrix_dir.name,
                "matrix_name": matrix_dir.name,
                "jobs": discovered,
            }
    elif isinstance(matrix_result_or_dir, dict):
        matrix_data = dict(matrix_result_or_dir)
        if matrix_data.get("matrix_run_dir"):
            cand_dir = Path(str(matrix_data["matrix_run_dir"]))
            if cand_dir.is_dir():
                matrix_dir = cand_dir.resolve()
    else:
        raise TypeError(
            f"matrix_result_or_dir must be a dict, str, or Path; got {type(matrix_result_or_dir).__name__}"
        )

    raw_jobs = matrix_data.get("jobs")
    if not isinstance(raw_jobs, list):
        raise ValueError("Matrix data is missing a valid 'jobs' list.")

    slice_metadata: Dict[str, Dict[str, Any]] = (
        dict(matrix_data.get("longmemeval_slice_metadata") or {})
        if isinstance(matrix_data.get("longmemeval_slice_metadata"), dict)
        else {}
    )
    per_account_limits: Dict[str, float] = {
        str(k).strip().lower(): round(float(v), 6)
        for k, v in (matrix_data.get("per_account_limits_usd") or {}).items()
        if str(k).strip() and v is not None
    }
    max_total_budget_usd = matrix_data.get("max_total_budget_usd")
    max_total_cap = round(float(max_total_budget_usd), 6) if max_total_budget_usd is not None else None

    verified_jobs: List[Dict[str, Any]] = []
    excluded_unverified_jobs: List[Dict[str, Any]] = []
    agg_cost_by_model: Dict[str, Dict[str, Any]] = {}
    agg_cost_by_account: Dict[str, Dict[str, Any]] = {}
    code_commits: List[str] = []

    def _add_cost_bucket(target: Dict[str, Dict[str, Any]], key: str, src: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> None:
        entry = target.setdefault(
            key,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "billable_output_tokens": 0,
                "thinking_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                **(extra or {}),
            },
        )
        entry["calls"] += int(src.get("calls") or 0)
        entry["prompt_tokens"] += int(src.get("prompt_tokens") or 0)
        entry["completion_tokens"] += int(src.get("completion_tokens") or 0)
        entry["billable_output_tokens"] += int(src.get("billable_output_tokens") or 0)
        entry["thinking_tokens"] += int(src.get("thinking_tokens") or 0)
        entry["total_tokens"] += int(src.get("total_tokens") or 0)
        entry["cost_usd"] = round(float(entry["cost_usd"]) + float(src.get("cost_usd") or 0.0), 6)

    for entry in raw_jobs:
        if not isinstance(entry, dict):
            continue
        job_id = str(entry.get("job_id") or entry.get("run_id") or "unknown").strip() or "unknown"
        suite = str(entry.get("suite") or "").strip().lower()
        kind = str(entry.get("kind") or "").strip().lower()
        family = str(entry.get("family") or "").strip().lower()
        source_job = entry.get("source_job")

        # Resolve job bundle directory on disk
        job_run_dir: Optional[Path] = None
        if entry.get("run_dir"):
            cand = Path(str(entry["run_dir"]))
            if not cand.is_absolute() and matrix_dir is not None:
                cand = (matrix_dir / cand).resolve()
            job_run_dir = cand
        elif matrix_dir is not None:
            cand = matrix_dir / "jobs" / job_id
            if cand.is_dir():
                job_run_dir = cand.resolve()

        if job_run_dir is None or not job_run_dir.is_dir():
            excluded_unverified_jobs.append(
                {
                    "job_id": job_id,
                    "suite": suite or "unknown",
                    "kind": kind or "unknown",
                    "verdict": str(entry.get("audit_verdict") or "MISSING_RUN_DIR"),
                    "reason": "Job run directory does not exist on disk.",
                }
            )
            continue

        # Strictly re-read audit_report.json directly from disk (never trust cached status)
        audit_path = job_run_dir / "audit_report.json"
        if not audit_path.is_file():
            excluded_unverified_jobs.append(
                {
                    "job_id": job_id,
                    "suite": suite or "unknown",
                    "kind": kind or "unknown",
                    "verdict": "MISSING_AUDIT",
                    "reason": "audit_report.json is missing from job bundle.",
                }
            )
            continue

        try:
            audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception as exc:
            excluded_unverified_jobs.append(
                {
                    "job_id": job_id,
                    "suite": suite or "unknown",
                    "kind": kind or "unknown",
                    "verdict": "CORRUPT_AUDIT",
                    "reason": f"Failed to parse audit_report.json: {type(exc).__name__}",
                }
            )
            continue

        verdict = str(audit_data.get("verdict") or "INVALID").strip().upper()
        if verdict != "VERIFIED":
            audit_summary = audit_data.get("summary") if isinstance(audit_data.get("summary"), dict) else {}
            excluded_unverified_jobs.append(
                {
                    "job_id": job_id,
                    "suite": suite or "unknown",
                    "kind": kind or "unknown",
                    "verdict": verdict,
                    "reason": (
                        f"Audit verdict is {verdict} "
                        f"(invalid={audit_summary.get('invalid_count', 0)}, "
                        f"contested={audit_summary.get('contested_count', 0)})."
                    ),
                }
            )
            continue

        # Load report.json and manifest.json from disk for verified aggregation
        report_path = job_run_dir / "report.json"
        manifest_path = job_run_dir / "manifest.json"
        if not (report_path.is_file() and manifest_path.is_file()):
            excluded_unverified_jobs.append(
                {
                    "job_id": job_id,
                    "suite": suite or "unknown",
                    "kind": kind or "unknown",
                    "verdict": "INCOMPLETE_BUNDLE",
                    "reason": "report.json or manifest.json is missing from job bundle.",
                }
            )
            continue

        try:
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            excluded_unverified_jobs.append(
                {
                    "job_id": job_id,
                    "suite": suite or "unknown",
                    "kind": kind or "unknown",
                    "verdict": "CORRUPT_BUNDLE",
                    "reason": f"Failed to parse report.json/manifest.json: {type(exc).__name__}",
                }
            )
            continue

        ms = report_data.get("manifest_summary") if isinstance(report_data.get("manifest_summary"), dict) else {}
        totals = report_data.get("totals") if isinstance(report_data.get("totals"), dict) else {}
        metrics_raw = report_data.get("metrics") if isinstance(report_data.get("metrics"), dict) else {}
        buckets_raw = report_data.get("failure_buckets") if isinstance(report_data.get("failure_buckets"), dict) else {}
        mod_prof = manifest_data.get("model_profile") if isinstance(manifest_data.get("model_profile"), dict) else {}
        eng_prof = manifest_data.get("engine_profile") if isinstance(manifest_data.get("engine_profile"), dict) else {}

        eff_kind = kind or str(ms.get("mode") or manifest_data.get("mode") or "run").lower()
        probes = report_data.get("probes") if isinstance(report_data.get("probes"), list) else []

        # Infer suite if not explicitly supplied in matrix_data
        eff_suite = suite
        if not eff_suite:
            if any(str(p.get("scenario_id") or "").startswith("lme_") for p in probes if isinstance(p, dict)):
                eff_suite = "longmemeval"
            else:
                eff_suite = "l2"

        models_summary = {
            "dream_triage": str((mod_prof.get("dream_triage") or {}).get("model") or ""),
            "dream_consolidate": str((mod_prof.get("dream_consolidate") or {}).get("model") or ""),
            "consumer": str((mod_prof.get("consumer") or {}).get("model") or ""),
            "judge": str((mod_prof.get("judge") or {}).get("model") or "") if mod_prof.get("judge") else None,
        }
        eff_family = family or infer_account_key(models_summary["consumer"])

        commit_sha = str(ms.get("code_commit_sha") or manifest_data.get("code_commit_sha") or "")
        if commit_sha and commit_sha not in code_commits:
            code_commits.append(commit_sha)

        # Aggregate per-model and per-account costs strictly from report.json cost_usd
        cost_obj = totals.get("cost_usd") if isinstance(totals.get("cost_usd"), dict) else {}
        raw_by_model = cost_obj.get("by_model") if isinstance(cost_obj.get("by_model"), dict) else {}
        job_cost_by_model: Dict[str, Dict[str, Any]] = {}
        job_cost_by_account: Dict[str, Dict[str, Any]] = {}

        for m_name, m_bucket in sorted(raw_by_model.items()):
            if not isinstance(m_bucket, dict):
                continue
            acct = infer_account_key(m_name)
            compact_m = {
                "account_key": acct,
                "calls": int(m_bucket.get("calls") or 0),
                "prompt_tokens": int(m_bucket.get("prompt_tokens") or 0),
                "completion_tokens": int(m_bucket.get("completion_tokens") or 0),
                "billable_output_tokens": int(m_bucket.get("billable_output_tokens") or 0),
                "thinking_tokens": int(m_bucket.get("thinking_tokens") or 0),
                "total_tokens": int(m_bucket.get("total_tokens") or 0),
                "cost_usd": round(float(m_bucket.get("cost_usd") or 0.0), 6),
            }
            job_cost_by_model[m_name] = compact_m
            _add_cost_bucket(job_cost_by_account, acct, compact_m)
            _add_cost_bucket(agg_cost_by_model, m_name, compact_m, extra={"account_key": acct})
            _add_cost_bucket(agg_cost_by_account, acct, compact_m)

        lat_raw = totals.get("latency_ms") if isinstance(totals.get("latency_ms"), dict) else {}
        tok_raw = totals.get("tokens") if isinstance(totals.get("tokens"), dict) else {}

        by_qtype: Dict[str, Dict[str, Any]] = {}
        abstention_stats: Dict[str, Any] = {"passed": 0, "total": 0, "accuracy": None}
        if eff_suite == "longmemeval":
            lme_meta = _load_lme_metadata_from_run(job_run_dir, manifest_data, slice_metadata)
            qtype_counts: Dict[str, List[int]] = {}
            abs_pass = 0
            abs_tot = 0
            for pr in probes:
                if not isinstance(pr, dict):
                    continue
                sid = str(pr.get("scenario_id") or "")
                passed = bool(pr.get("passed", False))
                sc_meta = lme_meta.get(sid) or {}
                qtype = str(sc_meta.get("question_type") or "unknown")
                is_abs = bool(sc_meta.get("is_abstention", sid.lower().endswith("_abs")))
                pair = qtype_counts.setdefault(qtype, [0, 0])
                pair[1] += 1
                if passed:
                    pair[0] += 1
                if is_abs:
                    abs_tot += 1
                    if passed:
                        abs_pass += 1
            for qt in sorted(qtype_counts.keys()):
                p_cnt, t_cnt = qtype_counts[qt]
                by_qtype[qt] = {
                    "passed": p_cnt,
                    "total": t_cnt,
                    "accuracy": round(p_cnt / float(t_cnt), 4) if t_cnt > 0 else None,
                }
            abstention_stats = {
                "passed": abs_pass,
                "total": abs_tot,
                "accuracy": round(abs_pass / float(abs_tot), 4) if abs_tot > 0 else None,
            }

        job_summary: Dict[str, Any] = {
            "job_id": job_id,
            "run_id": str(report_data.get("run_id") or manifest_data.get("run_id") or job_id),
            "suite": eff_suite,
            "kind": eff_kind,
            "family": eff_family,
            "source_job": str(source_job) if source_job else None,
            "engine_profile": str(ms.get("engine_profile_name") or eng_prof.get("name") or "unknown"),
            "engine_mode": str(ms.get("engine_mode") or eng_prof.get("mode") or "unknown"),
            "model_profile": str(ms.get("model_profile_name") or mod_prof.get("name") or "unknown"),
            "models": models_summary,
            "audit_verdict": "VERIFIED",
            "audit_findings": int((audit_data.get("summary") or {}).get("total_findings", 0)),
            "budget_halted": bool(ms.get("budget_halted", manifest_data.get("budget_halted", False))),
            "trace_sha256": str(report_data.get("trace_sha256") or ""),
            "dataset_manifest_sha256": str(ms.get("dataset_manifest_sha256") or ""),
            "code_commit_sha": commit_sha or "unknown",
            "probe_count": int(totals.get("probe_count") or 0),
            "passed_count": int(totals.get("passed_count") or 0),
            "failed_count": int(totals.get("failed_count") or 0),
            "overall_pass_rate": (metrics_raw.get("overall_pass_rate") or {}).get("value"),
            "whitebox_pass_rate": (metrics_raw.get("whitebox_pass_rate") or {}).get("value"),
            "consumer_pass_rate": (metrics_raw.get("consumer_pass_rate") or {}).get("value"),
            "metrics": _compact_metrics(metrics_raw),
            "failure_buckets": _compact_failure_buckets(buckets_raw),
            "dream_count": int(totals.get("dream_count") or 0),
            "recall_count": int(totals.get("recall_count") or 0),
            "consumer_count": int(totals.get("consumer_count") or 0),
            "latency_ms": {
                "dream_total_ms": round(float(lat_raw.get("dream_total_ms") or 0.0), 2),
                "dream_avg_ms": round(float(lat_raw.get("dream_avg_ms") or 0.0), 2),
                "recall_total_ms": round(float(lat_raw.get("recall_total_ms") or 0.0), 2),
                "recall_avg_ms": round(float(lat_raw.get("recall_avg_ms") or 0.0), 2),
                "consumer_total_ms": round(float(lat_raw.get("consumer_total_ms") or 0.0), 2),
                "consumer_avg_ms": round(float(lat_raw.get("consumer_avg_ms") or 0.0), 2),
                "total_ms": round(float(lat_raw.get("total_ms") or 0.0), 2),
            },
            "tokens": {
                "prompt_tokens": int(tok_raw.get("prompt_tokens") or 0),
                "completion_tokens": int(tok_raw.get("completion_tokens") or 0),
                "total_tokens": int(tok_raw.get("total_tokens") or 0),
                "dream_total_tokens": int(tok_raw.get("dream_total_tokens") or 0),
                "consumer_total_tokens": int(tok_raw.get("consumer_total_tokens") or 0),
                "judge_total_tokens": int(tok_raw.get("judge_total_tokens") or 0),
            },
            "cost_usd": round(float(cost_obj.get("total_usd") or 0.0), 6),
            "cost_by_model": job_cost_by_model,
            "cost_by_account": job_cost_by_account,
        }
        if eff_suite == "longmemeval":
            job_summary["by_question_type"] = by_qtype
            job_summary["abstention"] = abstention_stats

        verified_jobs.append(job_summary)

    if strict_all_verified and excluded_unverified_jobs:
        bad_desc = ", ".join(
            f"{e['job_id']}={e['verdict']}" for e in excluded_unverified_jobs
        )
        raise ValueError(
            f"strict_all_verified=True rejected matrix baseline export due to "
            f"{len(excluded_unverified_jobs)} unverified job(s): {bad_desc}"
        )

    total_verified_usd = round(sum(float(j["cost_usd"]) for j in verified_jobs), 6)
    for acct, a_entry in sorted(agg_cost_by_account.items()):
        lim = per_account_limits.get(acct)
        a_entry["limit_usd"] = lim
        a_entry["within_limit"] = (
            bool(float(a_entry["cost_usd"]) <= float(lim) + 1e-9) if lim is not None else True
        )

    l2_rows = [j for j in verified_jobs if j["suite"] == "l2"]
    lme_rows = [j for j in verified_jobs if j["suite"] == "longmemeval"]
    lme_by_qtype = {j["job_id"]: j.get("by_question_type") or {} for j in lme_rows}

    audit_fingerprints = [
        {
            "job_id": j["job_id"],
            "run_id": j["run_id"],
            "verdict": j["audit_verdict"],
            "trace_sha256": j["trace_sha256"],
            "dataset_manifest_sha256": j["dataset_manifest_sha256"],
            "code_commit_sha": j["code_commit_sha"],
        }
        for j in verified_jobs
    ]

    summary_payload: Dict[str, Any] = {
        "schema_version": MATRIX_SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "matrix_name": str(matrix_data.get("matrix_name") or "matrix"),
        "matrix_id": str(matrix_data.get("matrix_id") or ""),
        "pricing_tier": normalize_pricing_tier(matrix_data.get("pricing_tier") or "off_peak"),
        "budget_limits": {
            "max_total_budget_usd": max_total_cap,
            "per_account_limits_usd": per_account_limits,
        },
        "code_commit_sha": code_commits[0] if len(code_commits) == 1 else (",".join(code_commits) or "unknown"),
        "all_jobs_verified": bool(len(excluded_unverified_jobs) == 0 and len(verified_jobs) > 0),
        "total_jobs_in_matrix": len(verified_jobs) + len(excluded_unverified_jobs),
        "verified_job_count": len(verified_jobs),
        "excluded_unverified_count": len(excluded_unverified_jobs),
        "excluded_unverified_jobs": excluded_unverified_jobs,
        "verified_jobs": verified_jobs,
        "l2_summary": l2_rows,
        "longmemeval_summary": lme_rows,
        "longmemeval_by_question_type": lme_by_qtype,
        "cost_summary": {
            "total_usd": total_verified_usd,
            "within_total_limit": (
                bool(total_verified_usd <= float(max_total_cap) + 1e-9) if max_total_cap is not None else True
            ),
            "by_account": dict(sorted(agg_cost_by_account.items())),
            "by_model": dict(sorted(agg_cost_by_model.items())),
        },
        "audit_fingerprints": audit_fingerprints,
    }

    rendered_md = render_verified_baseline_markdown(summary_payload)
    rendered_json = json.dumps(summary_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"

    # Fail-closed secret scan on BOTH rendered JSON and Markdown before writing anything
    json_leaks = detect_unredacted_secrets(rendered_json)
    md_leaks = detect_unredacted_secrets(rendered_md)
    all_leaks = sorted(set(json_leaks) | set(md_leaks))
    if all_leaks:
        raise ValueError(
            f"Refusing to export baseline summary: unredacted secret pattern(s) detected: {', '.join(all_leaks)}"
        )

    result = dict(summary_payload)
    result["markdown"] = rendered_md

    if out_prefix is not None:
        md_path, json_path = _normalize_baseline_prefix(out_prefix)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(rendered_md, encoding="utf-8", newline="\n")
        json_path.write_text(rendered_json, encoding="utf-8", newline="\n")
        result["written_files"] = {
            "markdown": str(md_path),
            "json": str(json_path),
        }

    return result


__all__ = [
    "MATRIX_SCHEMA_VERSION",
    "MatrixJobSpec",
    "MatrixRunner",
    "MatrixSpec",
    "VALID_JOB_KINDS",
    "VALID_SUITES",
    "load_matrix_spec",
    "render_dry_run_markdown",
    "render_matrix_summary_markdown",
    "render_verified_baseline_markdown",
    "summarize_verified_matrix",
]
