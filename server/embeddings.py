"""Unified pluggable embedding providers with multi-endpoint single-space failover.

Supports:
1. OpenAICompatFailoverProvider: ordered multi-endpoint `/v1/embeddings` client
   with fast connect timeout (default 300ms), per-endpoint cooldown circuit-breaker
   (default 30s), automatic recovery back to primary GPU when online, and `trust_env=False`
   to avoid proxy hijacking of LAN/Tailscale hosts.
2. FastEmbedLocalProvider: zero-dependency local ONNX fallback for single-container
   open-source deployments when `EMBED_ENDPOINTS` is not configured.
3. Asymmetric query/document instruction prefixes and model-family cosine calibration
   profiles (eliminating hardcoded MiniLM magic constants across model upgrades).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np

DEFAULT_QWEN3_QUERY_INSTRUCTION = (
    "Given a user query, retrieve relevant personal memory notes or past conversation snippets"
)

DEFAULT_PARITY_PROBES: Tuple[str, ...] = (
    "为什么当初弃用 ElevenLabs 改成本地 IndexTTS 2.5 走 Vesta 单卡租约？",
    "DreamWiki v4.0 dual-tier sovereign memory: L1 governed cards + L3 lossless raw cold tier",
    "Windows 4060 Ti 16GB 常驻 Qwen3-Embedding-0.6B-Q8_0 与 NAS i3-9100T AVX2 兜底切换",
    "SQLite FTS5 BM25 signed rank normalization and Personalized PageRank multi-hop diffusion",
    "防投毒 Quarantine 隔离区、volatile 半衰期衰减与 JIT 核验提示怎么协同工作？",
    "How to configure Tailscale private DNS and HTTPS ingress without exposing ports publicly?",
)


@dataclass(frozen=True)
class EmbedModelProfile:
    """Model-family asymmetric prompt formatting and cosine similarity calibration."""

    family: str
    query_prefix: str
    doc_prefix: str
    cosine_floor: float
    cosine_ceil: float
    max_doc_chars: int

    def format_query(self, text: str) -> str:
        clean = str(text or "").strip()
        if not self.query_prefix:
            return clean
        return f"{self.query_prefix}{clean}"

    def format_document(self, text: str) -> str:
        clean = str(text or "").strip()
        if self.max_doc_chars > 0 and len(clean) > self.max_doc_chars:
            clean = clean[: self.max_doc_chars]
        if not self.doc_prefix:
            return clean
        return f"{self.doc_prefix}{clean}"

    def calibrate_cosine(self, v_raw: float) -> float:
        span = max(1e-6, self.cosine_ceil - self.cosine_floor)
        return max(0.0, min(1.0, (float(v_raw) - self.cosine_floor) / span))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family": self.family,
            "has_query_prefix": bool(self.query_prefix),
            "has_doc_prefix": bool(self.doc_prefix),
            "cosine_floor": self.cosine_floor,
            "cosine_ceil": self.cosine_ceil,
            "max_doc_chars": self.max_doc_chars,
        }


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(str(raw).strip())
    except Exception:
        return None


def resolve_model_profile(
    model_name: str,
    *,
    query_instruction: Optional[str] = None,
    cosine_floor: Optional[float] = None,
    cosine_ceil: Optional[float] = None,
) -> EmbedModelProfile:
    """Infer asymmetric prefixing and cosine calibration band from model identifier."""
    low = str(model_name or "").strip().lower()
    env_inst = os.environ.get("EMBED_QUERY_INSTRUCTION", "").strip()
    eff_inst = (query_instruction if query_instruction is not None else env_inst).strip()

    if "qwen" in low and "embed" in low:
        inst = eff_inst or DEFAULT_QWEN3_QUERY_INSTRUCTION
        base = EmbedModelProfile(
            family="qwen3",
            query_prefix=f"Instruct: {inst}\nQuery: ",
            doc_prefix="",
            cosine_floor=0.42,
            cosine_ceil=0.84,
            max_doc_chars=4000,
        )
    elif "e5" in low and ("multilingual" in low or "/e5-" in low or low.startswith("e5-")):
        base = EmbedModelProfile(
            family="e5",
            query_prefix="query: ",
            doc_prefix="passage: ",
            cosine_floor=0.70,
            cosine_ceil=0.92,
            max_doc_chars=1800,
        )
    elif "bge" in low:
        base = EmbedModelProfile(
            family="bge",
            query_prefix="",
            doc_prefix="",
            cosine_floor=0.45,
            cosine_ceil=0.85,
            max_doc_chars=3600,
        )
    elif "minilm" in low:
        base = EmbedModelProfile(
            family="minilm",
            query_prefix="",
            doc_prefix="",
            cosine_floor=0.30,
            cosine_ceil=0.75,
            max_doc_chars=1000,
        )
    else:
        custom_prefix = f"Instruct: {eff_inst}\nQuery: " if eff_inst else ""
        base = EmbedModelProfile(
            family="generic",
            query_prefix=custom_prefix,
            doc_prefix="",
            cosine_floor=0.30,
            cosine_ceil=0.75,
            max_doc_chars=1600,
        )

    eff_floor = (
        cosine_floor
        if cosine_floor is not None
        else _parse_optional_float(os.environ.get("EMBED_COSINE_FLOOR"))
    )
    eff_ceil = (
        cosine_ceil
        if cosine_ceil is not None
        else _parse_optional_float(os.environ.get("EMBED_COSINE_CEIL"))
    )
    final_floor = base.cosine_floor if eff_floor is None else float(eff_floor)
    final_ceil = base.cosine_ceil if eff_ceil is None else float(eff_ceil)
    if final_ceil <= final_floor + 0.02:
        final_ceil = final_floor + 0.20

    return EmbedModelProfile(
        family=base.family,
        query_prefix=base.query_prefix,
        doc_prefix=base.doc_prefix,
        cosine_floor=round(final_floor, 4),
        cosine_ceil=round(final_ceil, 4),
        max_doc_chars=base.max_doc_chars,
    )


def _l2_normalize(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _normalize_embeddings_url(raw_endpoint: str) -> str:
    ep = str(raw_endpoint or "").strip().rstrip("/")
    if not ep:
        return ""
    if ep.endswith("/embeddings"):
        return ep
    if ep.endswith("/v1"):
        return f"{ep}/embeddings"
    return f"{ep}/v1/embeddings"


def _sanitize_endpoint(raw_endpoint: str) -> str:
    """Strip any embedded credentials from endpoint URLs before logging/status exposure."""
    ep = str(raw_endpoint or "").strip()
    if not ep:
        return ""
    try:
        parsed = urlsplit(ep)
        if parsed.username is not None or parsed.password is not None:
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = f"[REDACTED]@{host}"
            if parsed.port is not None:
                netloc = f"{netloc}:{parsed.port}"
            return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    except Exception:
        return "[REDACTED_ENDPOINT]"
    return ep


class EmbeddingProvider:
    """Base contract for DreamWiki embedding backends."""

    provider_kind: str = "base"

    def __init__(self, model_name: str, profile: Optional[EmbedModelProfile] = None) -> None:
        self.model_name = str(model_name or "").strip() or "unknown-embed-model"
        self.profile = profile or resolve_model_profile(self.model_name)

    def is_ready(self) -> bool:
        return False

    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def embed_queries(self, texts: Sequence[str]) -> List[np.ndarray]:
        items = list(texts)
        if not items:
            return []
        return [self.embed_query(t) for t in items]

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        raise NotImplementedError

    def embed(self, texts: Iterable[str]) -> Iterator[np.ndarray]:
        """Backward-compatible iterator contract matching fastembed.TextEmbedding."""
        items = list(texts)
        if not items:
            return iter(())
        return iter(self.embed_documents(items))

    def status(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_kind,
            "model": self.model_name,
            "ready": self.is_ready(),
            "profile": self.profile.to_dict(),
        }


class FastEmbedLocalProvider(EmbeddingProvider):
    """Zero-dependency local CPU ONNX embedding provider using fastembed."""

    provider_kind: str = "fastembed"

    def __init__(
        self,
        model_name: str,
        models_dir: Path,
        *,
        profile: Optional[EmbedModelProfile] = None,
        preloaded_embedder: Any = None,
    ) -> None:
        super().__init__(model_name=model_name, profile=profile)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._embedder = preloaded_embedder
        self.embed_status = "ready" if preloaded_embedder is not None else "initializing"
        self.embed_error = ""

    def load_sync(self) -> None:
        with self._lock:
            if self._embedder is not None:
                self.embed_status = "ready"
                self.embed_error = ""
                return
            self.embed_status = "loading"
        try:
            if not os.environ.get("HF_ENDPOINT", "").strip():
                os.environ["HF_ENDPOINT"] = "https://huggingface.co"
            from fastembed import TextEmbedding

            model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.models_dir),
            )
            list(model.embed(["warmup"]))
            with self._lock:
                self._embedder = model
                self.embed_status = "ready"
                self.embed_error = ""
        except Exception as exc:
            with self._lock:
                self.embed_status = "degraded_fts_only"
                self.embed_error = str(exc)

    def is_ready(self) -> bool:
        with self._lock:
            return self._embedder is not None

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            emb = self._embedder
        if emb is None:
            raise RuntimeError("FastEmbedLocalProvider is not loaded")
        formatted = self.profile.format_query(text)
        raw = next(emb.embed([formatted]))
        return _l2_normalize(raw)

    def embed_queries(self, texts: Sequence[str]) -> List[np.ndarray]:
        items = list(texts)
        if not items:
            return []
        with self._lock:
            emb = self._embedder
        if emb is None:
            raise RuntimeError("FastEmbedLocalProvider is not loaded")
        formatted = [self.profile.format_query(t) for t in items]
        return [_l2_normalize(v) for v in emb.embed(formatted)]

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        items = list(texts)
        if not items:
            return []
        with self._lock:
            emb = self._embedder
        if emb is None:
            raise RuntimeError("FastEmbedLocalProvider is not loaded")
        formatted = [self.profile.format_document(t) for t in items]
        return [_l2_normalize(v) for v in emb.embed(formatted)]

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "provider": self.provider_kind,
                "model": self.model_name,
                "ready": self._embedder is not None,
                "embed_status": self.embed_status,
                "embed_error": self.embed_error,
                "active_endpoint": "local://fastembed",
                "endpoints": [],
                "profile": self.profile.to_dict(),
            }


class OpenAICompatFailoverProvider(EmbeddingProvider):
    """Ordered multi-endpoint OpenAI `/v1/embeddings` provider for single-space GPU/CPU failover."""

    provider_kind: str = "openai_compat_failover"

    def __init__(
        self,
        endpoints: Sequence[str],
        model_name: str,
        *,
        api_key: str = "",
        connect_timeout_ms: float = 300.0,
        read_timeout_s: float = 15.0,
        cooldown_s: float = 30.0,
        batch_size: int = 16,
        profile: Optional[EmbedModelProfile] = None,
        transport: Optional[httpx.BaseTransport] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        super().__init__(model_name=model_name, profile=profile)
        cleaned: List[str] = []
        for raw in endpoints:
            norm = _normalize_embeddings_url(raw)
            if norm and norm not in cleaned:
                cleaned.append(norm)
        if not cleaned:
            raise ValueError("OpenAICompatFailoverProvider requires at least one valid endpoint URL.")

        self.endpoints: List[str] = cleaned
        self._api_key = str(api_key or "").strip()
        self.connect_timeout_ms = max(20.0, float(connect_timeout_ms))
        self.read_timeout_s = max(0.5, float(read_timeout_s))
        self.cooldown_s = max(1.0, float(cooldown_s))
        self.batch_size = max(1, int(batch_size))
        self._transport = transport
        self._clock: Callable[[], float] = clock or time.monotonic

        self._lock = threading.RLock()
        self._endpoint_state: Dict[str, Dict[str, Any]] = {
            ep: {
                "url": _sanitize_endpoint(ep),
                "state": "up",
                "cooldown_until": 0.0,
                "last_error": "",
                "last_latency_ms": None,
                "success_count": 0,
                "failure_count": 0,
            }
            for ep in self.endpoints
        }
        self._active_endpoint: str = _sanitize_endpoint(self.endpoints[0])
        self.embed_status: str = "ready"
        self.embed_error: str = ""
        self._last_dim: Optional[int] = None

    def is_ready(self) -> bool:
        return bool(self.endpoints)

    def _ordered_candidates(self, now: float) -> List[str]:
        with self._lock:
            ready: List[str] = []
            cooling: List[str] = []
            for ep in self.endpoints:
                st = self._endpoint_state[ep]
                if now >= float(st["cooldown_until"]):
                    ready.append(ep)
                else:
                    cooling.append(ep)
        # Always attempt non-cooling endpoints in priority order first; if every endpoint is
        # cooling, still probe them in priority order so recovery never deadlocks.
        return ready if ready else list(self.endpoints)

    def _post_batch(self, endpoint: str, inputs: List[str]) -> Tuple[List[np.ndarray], float]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "input": inputs,
            "encoding_format": "float",
        }
        timeout = httpx.Timeout(
            connect=self.connect_timeout_ms / 1000.0,
            read=self.read_timeout_s,
            write=5.0,
            pool=2.0,
        )
        t0 = self._clock()
        client_kwargs: Dict[str, Any] = {"timeout": timeout, "trust_env": False}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        with httpx.Client(**client_kwargs) as client:
            resp = client.post(endpoint, headers=headers, json=payload)
            if resp.status_code >= 400:
                body_preview = (resp.text or "")[:200]
                raise RuntimeError(f"HTTP {resp.status_code} from {_sanitize_endpoint(endpoint)}: {body_preview}")
            data = resp.json()
        elapsed_ms = round(max(0.0, (self._clock() - t0) * 1000.0), 2)

        raw_items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(raw_items, list) or len(raw_items) != len(inputs):
            raise RuntimeError(
                f"Malformed embeddings payload from {_sanitize_endpoint(endpoint)}: "
                f"expected {len(inputs)} vectors"
            )
        # Honor OpenAI `index` ordering when present
        indexed = sorted(
            enumerate(raw_items),
            key=lambda pair: int(pair[1].get("index", pair[0])) if isinstance(pair[1], dict) else pair[0],
        )
        vectors: List[np.ndarray] = []
        for _, item in indexed:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise RuntimeError(f"Missing embedding array from {_sanitize_endpoint(endpoint)}")
            vec = _l2_normalize(item["embedding"])
            if vec.ndim != 1 or vec.size == 0:
                raise RuntimeError(f"Empty embedding vector from {_sanitize_endpoint(endpoint)}")
            vectors.append(vec)
        return vectors, elapsed_ms

    def _embed_raw_batch(self, inputs: List[str]) -> List[np.ndarray]:
        if not inputs:
            return []
        now = self._clock()
        candidates = self._ordered_candidates(now)
        errors: List[str] = []

        for ep in candidates:
            try:
                vecs, elapsed_ms = self._post_batch(ep, inputs)
                with self._lock:
                    st = self._endpoint_state[ep]
                    st["state"] = "up"
                    st["cooldown_until"] = 0.0
                    st["last_error"] = ""
                    st["last_latency_ms"] = elapsed_ms
                    st["success_count"] = int(st["success_count"]) + 1
                    self._active_endpoint = _sanitize_endpoint(ep)
                    self.embed_status = "ready"
                    self.embed_error = ""
                    if vecs:
                        self._last_dim = int(vecs[0].shape[0])
                return vecs
            except Exception as exc:
                err_msg = str(exc)
                errors.append(f"{_sanitize_endpoint(ep)}: {err_msg}")
                fail_now = self._clock()
                with self._lock:
                    st = self._endpoint_state[ep]
                    st["state"] = "cooldown"
                    st["cooldown_until"] = fail_now + self.cooldown_s
                    st["last_error"] = err_msg[:240]
                    st["failure_count"] = int(st["failure_count"]) + 1

        joined = " | ".join(errors)
        with self._lock:
            self.embed_status = "degraded_fts_only"
            self.embed_error = joined[:400]
        raise RuntimeError(f"All embedding endpoints failed: {joined}")

    def embed_query(self, text: str) -> np.ndarray:
        formatted = self.profile.format_query(text)
        return self._embed_raw_batch([formatted])[0]

    def embed_queries(self, texts: Sequence[str]) -> List[np.ndarray]:
        items = [self.profile.format_query(t) for t in texts]
        if not items:
            return []
        out: List[np.ndarray] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            out.extend(self._embed_raw_batch(batch))
        return out

    def embed_documents(self, texts: Sequence[str]) -> List[np.ndarray]:
        items = [self.profile.format_document(t) for t in texts]
        if not items:
            return []
        out: List[np.ndarray] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            out.extend(self._embed_raw_batch(batch))
        return out

    def probe_health(self) -> Dict[str, Any]:
        """Lightweight single-token warmup/probe without throwing on partial failover."""
        try:
            vec = self.embed_query("healthcheck")
            return {"ok": True, "dim": int(vec.shape[0]), **self.status()}
        except Exception as exc:
            return {"ok": False, "error": str(exc), **self.status()}

    def status(self) -> Dict[str, Any]:
        now = self._clock()
        with self._lock:
            ep_list: List[Dict[str, Any]] = []
            for ep in self.endpoints:
                st = self._endpoint_state[ep]
                rem = max(0.0, float(st["cooldown_until"]) - now)
                ep_list.append(
                    {
                        "url": st["url"],
                        "state": "cooldown" if rem > 0.0 else "up",
                        "cooldown_remaining_s": round(rem, 1),
                        "last_latency_ms": st["last_latency_ms"],
                        "success_count": st["success_count"],
                        "failure_count": st["failure_count"],
                        "last_error": st["last_error"],
                    }
                )
            return {
                "provider": self.provider_kind,
                "model": self.model_name,
                "ready": self.embed_status == "ready",
                "embed_status": self.embed_status,
                "embed_error": self.embed_error,
                "active_endpoint": self._active_endpoint,
                "dim": self._last_dim,
                "connect_timeout_ms": self.connect_timeout_ms,
                "cooldown_s": self.cooldown_s,
                "endpoints": ep_list,
                "profile": self.profile.to_dict(),
            }


def build_embedding_provider(
    model_name: str,
    models_dir: Path,
    *,
    endpoints: Optional[Sequence[str]] = None,
    api_key: Optional[str] = None,
    connect_timeout_ms: Optional[float] = None,
    read_timeout_s: Optional[float] = None,
    cooldown_s: Optional[float] = None,
    transport: Optional[httpx.BaseTransport] = None,
    clock: Optional[Callable[[], float]] = None,
) -> EmbeddingProvider:
    """Build either OpenAICompatFailoverProvider (when EMBED_ENDPOINTS set) or FastEmbedLocalProvider."""
    resolved_endpoints: List[str] = []
    if endpoints is not None:
        resolved_endpoints = [str(e).strip() for e in endpoints if str(e).strip()]
    else:
        raw_env = os.environ.get("EMBED_ENDPOINTS", "").strip()
        if not raw_env:
            raw_env = os.environ.get("EMBED_API_BASE", "").strip()
        if raw_env:
            resolved_endpoints = [part.strip() for part in raw_env.split(",") if part.strip()]

    profile = resolve_model_profile(model_name)
    if resolved_endpoints:
        eff_key = (api_key if api_key is not None else os.environ.get("EMBED_API_KEY", "")).strip()
        eff_conn = (
            connect_timeout_ms
            if connect_timeout_ms is not None
            else (_parse_optional_float(os.environ.get("EMBED_CONNECT_TIMEOUT_MS")) or 300.0)
        )
        eff_read = (
            read_timeout_s
            if read_timeout_s is not None
            else (_parse_optional_float(os.environ.get("EMBED_READ_TIMEOUT_S")) or 15.0)
        )
        eff_cool = (
            cooldown_s
            if cooldown_s is not None
            else (_parse_optional_float(os.environ.get("EMBED_COOLDOWN_S")) or 30.0)
        )
        return OpenAICompatFailoverProvider(
            endpoints=resolved_endpoints,
            model_name=model_name,
            api_key=eff_key,
            connect_timeout_ms=eff_conn,
            read_timeout_s=eff_read,
            cooldown_s=eff_cool,
            profile=profile,
            transport=transport,
            clock=clock,
        )

    return FastEmbedLocalProvider(
        model_name=model_name,
        models_dir=models_dir,
        profile=profile,
    )


def verify_endpoint_parity(
    primary_url: str,
    fallback_url: str,
    model_name: str,
    *,
    probes: Optional[Sequence[str]] = None,
    min_cosine: float = 0.999,
    api_key: str = "",
    timeout_s: float = 30.0,
    transport_primary: Optional[httpx.BaseTransport] = None,
    transport_fallback: Optional[httpx.BaseTransport] = None,
) -> Dict[str, Any]:
    """Verify two endpoints (e.g. Win GPU vs NAS CPU) produce vectors in the exact same space."""
    probe_list = list(probes) if probes else list(DEFAULT_PARITY_PROBES)
    profile = resolve_model_profile(model_name)

    p_prov = OpenAICompatFailoverProvider(
        endpoints=[primary_url],
        model_name=model_name,
        api_key=api_key,
        connect_timeout_ms=min(5000.0, timeout_s * 1000.0),
        read_timeout_s=timeout_s,
        profile=profile,
        transport=transport_primary,
    )
    f_prov = OpenAICompatFailoverProvider(
        endpoints=[fallback_url],
        model_name=model_name,
        api_key=api_key,
        connect_timeout_ms=min(5000.0, timeout_s * 1000.0),
        read_timeout_s=timeout_s,
        profile=profile,
        transport=transport_fallback,
    )

    t0 = time.perf_counter()
    p_docs = p_prov.embed_documents(probe_list)
    p_doc_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    f_docs = f_prov.embed_documents(probe_list)
    f_doc_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    p_q = p_prov.embed_query(probe_list[0])
    f_q = f_prov.embed_query(probe_list[0])

    dim_primary = int(p_docs[0].shape[0]) if p_docs else 0
    dim_fallback = int(f_docs[0].shape[0]) if f_docs else 0
    dim_match = dim_primary > 0 and dim_primary == dim_fallback

    results: List[Dict[str, Any]] = []
    cosines: List[float] = []
    for idx, text in enumerate(probe_list):
        cos = float(np.dot(p_docs[idx], f_docs[idx])) if dim_match else 0.0
        cosines.append(cos)
        results.append(
            {
                "kind": "document",
                "index": idx,
                "cosine": round(cos, 6),
                "passed": bool(dim_match and cos >= min_cosine),
                "preview": text[:64],
            }
        )

    q_cos = float(np.dot(p_q, f_q)) if dim_match else 0.0
    cosines.append(q_cos)
    results.append(
        {
            "kind": "query",
            "index": 0,
            "cosine": round(q_cos, 6),
            "passed": bool(dim_match and q_cos >= min_cosine),
            "preview": probe_list[0][:64],
        }
    )

    min_obs = min(cosines) if cosines else 0.0
    mean_obs = float(sum(cosines) / len(cosines)) if cosines else 0.0
    all_ok = bool(dim_match and min_obs >= min_cosine)
    return {
        "ok": all_ok,
        "model": model_name,
        "primary_endpoint": _sanitize_endpoint(primary_url),
        "fallback_endpoint": _sanitize_endpoint(fallback_url),
        "dim_primary": dim_primary,
        "dim_fallback": dim_fallback,
        "dim_match": dim_match,
        "threshold": float(min_cosine),
        "min_cosine": round(min_obs, 6),
        "mean_cosine": round(mean_obs, 6),
        "primary_batch_ms": p_doc_ms,
        "fallback_batch_ms": f_doc_ms,
        "results": results,
    }


__all__ = [
    "DEFAULT_PARITY_PROBES",
    "DEFAULT_QWEN3_QUERY_INSTRUCTION",
    "EmbedModelProfile",
    "EmbeddingProvider",
    "FastEmbedLocalProvider",
    "OpenAICompatFailoverProvider",
    "build_embedding_provider",
    "resolve_model_profile",
    "verify_endpoint_parity",
]
