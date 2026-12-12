"""LongMemEval-S dataset loader, stratified slicer, batch packer, and offline synthetic fixture."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import httpx

LONGMEMEVAL_QUESTION_TYPES: Tuple[str, ...] = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "temporal-reasoning",
    "knowledge-update",
    "multi-session",
)

DEFAULT_LONGMEMEVAL_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_s_cleaned.json"
)

DEFAULT_CACHE_DIR: Path = Path(__file__).resolve().parents[1] / "datasets_cache"

# Stay safely under DreamWorker._collect_pending_batch limits (user<=1400, assistant<=1800, max_items=30)
_MAX_USER_TURN_CHARS = 1320
_MAX_ASSISTANT_TURN_CHARS = 1720
_MAX_TURNS_PER_BATCH = 24
_SESSION_HEADER_OVERHEAD_CHARS = 120
_TURN_FRAMING_OVERHEAD_CHARS = 50

_YMD_RE = re.compile(r"(?<!\d)(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})(?!\d)")
_MDY_RE = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)")
_MONTH_NAME_DMY_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s+"
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?,?\s+(\d{4})(?!\d)",
    re.IGNORECASE,
)
_MONTH_NAME_MDY_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})(?!\d)",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"(?:^|[T\s])(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")

_MONTH_MAP: Dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

_MONTH_NAMES: Tuple[str, ...] = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

_NUMBER_TO_WORD: Dict[int, str] = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
    20: "twenty",
}
_WORD_TO_NUMBER: Dict[str, str] = {word: str(num) for num, word in _NUMBER_TO_WORD.items()}

_ABSTENTION_MARKERS: Tuple[str, ...] = (
    "no relevant memory",
    "not mentioned",
    "never mentioned",
    "did not mention",
    "didn't mention",
    "no information",
    "not enough information",
    "insufficient information",
    "don't have",
    "do not have",
    "not provided",
    "not specified",
    "no record",
    "no memory",
    "don't recall",
    "do not recall",
    "cannot determine",
    "can't determine",
    "unable to determine",
    "cannot find",
    "could not find",
    "not available",
    "unanswerable",
)

_ANSWER_STOPWORDS = {
    "about", "after", "again", "against", "almost", "already", "also", "always",
    "among", "answer", "around", "assistant", "because", "before", "being", "between",
    "both", "could", "current", "currently", "during", "either", "emphasize",
    "emphasizing", "enough", "especially", "every", "first", "focus", "focusing",
    "from", "given", "have", "having", "history", "including", "information", "instead",
    "into", "just", "later", "like", "likely", "make", "many", "mention", "mentioned",
    "more", "most", "much", "must", "neither", "never", "only", "other", "over",
    "particularly", "prefer", "preference", "preferences", "prefers", "previous",
    "previously", "prior", "provided", "question", "rather", "really", "recall",
    "recalled", "recommend", "recommendation", "recommendations", "recommended",
    "response", "responses", "same", "should", "since", "some", "specifically",
    "still", "such", "tailored", "than", "that", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "under", "until", "user", "users",
    "using", "very", "want", "wants", "were", "what", "when", "where", "which",
    "while", "with", "without", "would", "your",
}


def is_abstention_record(record: Dict[str, Any]) -> bool:
    """Return True when a LongMemEval record represents an abstention (`_abs`) question."""
    if not isinstance(record, dict):
        return False
    if record.get("is_abstention") is True:
        return True
    qid = str(record.get("question_id") or "").strip().lower()
    return qid.endswith("_abs")


def _safe_scenario_id(question_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(question_id or "").strip().lower()).strip("_-")
    if not cleaned:
        cleaned = "unknown"
    if cleaned.startswith("lme_"):
        return cleaned[:80]
    return f"lme_{cleaned}"[:80]


def _canonical_instance_sha256(instance: Dict[str, Any]) -> str:
    encoded = json.dumps(instance, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _parse_date_only(raw_date: Any) -> Optional[datetime.date]:
    if raw_date is None:
        return None
    if isinstance(raw_date, datetime.datetime):
        return raw_date.date()
    if isinstance(raw_date, datetime.date):
        return raw_date

    text = str(raw_date).strip()
    if not text:
        return None

    m = _YMD_RE.search(text)
    if m:
        try:
            return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass

    m = _MONTH_NAME_MDY_RE.search(text)
    if m:
        month = _MONTH_MAP.get(m.group(1)[:3].lower())
        if month:
            try:
                return datetime.date(int(m.group(3)), month, int(m.group(2)))
            except ValueError:
                pass

    m = _MONTH_NAME_DMY_RE.search(text)
    if m:
        month = _MONTH_MAP.get(m.group(2)[:3].lower())
        if month:
            try:
                return datetime.date(int(m.group(3)), month, int(m.group(1)))
            except ValueError:
                pass

    m = _MDY_RE.search(text)
    if m:
        try:
            return datetime.date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
        except ValueError:
            pass

    return None


def _extract_time_key(raw_date: Any) -> str:
    if isinstance(raw_date, datetime.datetime):
        return raw_date.strftime("%H:%M:%S")
    text = str(raw_date or "")
    m = _TIME_RE.search(text)
    if not m:
        return "00:00:00"
    hour = min(23, max(0, int(m.group(1))))
    minute = min(59, max(0, int(m.group(2))))
    second = min(59, max(0, int(m.group(3) or 0)))
    return f"{hour:02d}:{minute:02d}:{second:02d}"


def normalize_longmemeval_date(raw_date: Any, fallback_date: str = "2023-01-01") -> str:
    """Parse heterogeneous LongMemEval date strings into strict ISO YYYY-MM-DD."""
    parsed = _parse_date_only(raw_date)
    if parsed is not None:
        return parsed.isoformat()
    fb = _parse_date_only(fallback_date)
    if fb is not None:
        return fb.isoformat()
    return "2023-01-01"


def _parse_dataset_payload(raw_text: str, path: Path) -> List[Dict[str, Any]]:
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError(f"LongMemEval dataset file is empty: {path}")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        # Tolerate JSONL format as a fallback if provided manually
        records: List[Dict[str, Any]] = []
        for line_no, line in enumerate(stripped.splitlines(), start=1):
            ln = line.strip()
            if not ln:
                continue
            item = json.loads(ln)
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}")
            records.append(item)
        if not records:
            raise ValueError(f"No JSON records found in {path}")
        return records

    if isinstance(parsed, list):
        records = [item for item in parsed if isinstance(item, dict)]
        if not records and parsed:
            raise ValueError(f"LongMemEval JSON list in {path} does not contain record objects.")
        return records

    if isinstance(parsed, dict):
        for key in ("data", "records", "examples", "instances"):
            val = parsed.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]

    raise ValueError(f"Unsupported LongMemEval JSON root structure in {path}")


def _resolve_proxy(explicit_proxy: Optional[str]) -> Optional[str]:
    if explicit_proxy is not None and str(explicit_proxy).strip():
        return str(explicit_proxy).strip()
    for env_key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


def load_longmemeval_dataset(
    cache_dir: Optional[Union[str, Path]] = None,
    filename: str = "longmemeval_s_cleaned.json",
    download: bool = False,
    download_url: Optional[str] = None,
    proxy: Optional[str] = None,
    timeout: float = 180.0,
) -> Tuple[List[Dict[str, Any]], Path]:
    """Load LongMemEval-S JSON from local cache, optionally downloading atomically via httpx."""
    fname = str(filename or "longmemeval_s_cleaned.json").strip()
    cand = Path(fname)
    if cache_dir is None and cand.is_absolute():
        target = cand.resolve()
        cache_root = target.parent
    else:
        cache_root = (
            Path(cache_dir).resolve() if cache_dir is not None else DEFAULT_CACHE_DIR.resolve()
        )
        target = (cache_root / fname).resolve()

    if target.is_file():
        records = _parse_dataset_payload(target.read_text(encoding="utf-8"), target)
        return records, target

    if not download:
        raise FileNotFoundError(
            f"LongMemEval dataset file not found at {target}. "
            "Pass download=True (with proxy/HTTPS_PROXY if needed) or place "
            f"{target.name} into {cache_root}."
        )

    url = str(download_url or DEFAULT_LONGMEMEVAL_URL).strip()
    eff_proxy = _resolve_proxy(proxy)
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")

    client_kwargs: Dict[str, Any] = {
        "follow_redirects": True,
        "timeout": float(timeout),
    }
    if eff_proxy:
        client_kwargs["proxy"] = eff_proxy

    try:
        with httpx.Client(**client_kwargs) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as out_f:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        if chunk:
                            out_f.write(chunk)
        records = _parse_dataset_payload(tmp_path.read_text(encoding="utf-8"), tmp_path)
        os.replace(tmp_path, target)
        return records, target
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def select_stratified_slice(
    records: Sequence[Dict[str, Any]],
    limit: int = 30,
    seed: int = 42,
    include_abstention: bool = True,
) -> List[Dict[str, Any]]:
    """Deterministically select a stratified slice balanced across question types and `_abs`."""
    if limit <= 0 or not records:
        return []

    filtered: List[Dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        if not include_abstention and is_abstention_record(rec):
            continue
        filtered.append(rec)

    if not filtered:
        return []

    # Sort canonically by question_id so selection is invariant to input ordering
    canonical_rows = sorted(
        enumerate(filtered),
        key=lambda pair: (
            str(pair[1].get("question_id") or ""),
            str(pair[1].get("question_type") or ""),
            str(pair[1].get("question") or ""),
            pair[0],
        ),
    )

    extra_types = sorted(
        {
            str(rec.get("question_type") or "unknown").strip() or "unknown"
            for _, rec in canonical_rows
            if (str(rec.get("question_type") or "unknown").strip() or "unknown")
            not in LONGMEMEVAL_QUESTION_TYPES
        }
    )
    type_order: List[str] = [
        qtype
        for qtype in list(LONGMEMEVAL_QUESTION_TYPES) + extra_types
        if any(
            (str(rec.get("question_type") or "unknown").strip() or "unknown") == qtype
            for _, rec in canonical_rows
        )
    ]

    normal_by_type: Dict[str, List[Dict[str, Any]]] = {t: [] for t in type_order}
    abs_by_type: Dict[str, List[Dict[str, Any]]] = {t: [] for t in type_order}
    for _, rec in canonical_rows:
        qtype = str(rec.get("question_type") or "unknown").strip() or "unknown"
        if is_abstention_record(rec):
            abs_by_type[qtype].append(rec)
        else:
            normal_by_type[qtype].append(rec)

    rng = random.Random(int(seed))
    for qtype in type_order:
        rng.shuffle(normal_by_type[qtype])
        rng.shuffle(abs_by_type[qtype])

    eff_limit = min(int(limit), len(filtered))

    # Compute balanced per-type quotas capped by available records per type
    avail_by_type = {t: len(normal_by_type[t]) + len(abs_by_type[t]) for t in type_order}
    quotas: Dict[str, int] = {t: 0 for t in type_order}
    remaining = eff_limit
    while remaining > 0:
        progressed = False
        for qtype in type_order:
            if remaining <= 0:
                break
            if quotas[qtype] < avail_by_type[qtype]:
                quotas[qtype] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    selected_by_type: Dict[str, List[Dict[str, Any]]] = {t: [] for t in type_order}

    # Reserve abstention items (~10% of slice, at least 1 when limit>=2 and abstentions exist)
    total_abs_avail = sum(len(abs_by_type[t]) for t in type_order)
    if include_abstention and total_abs_avail > 0 and eff_limit >= 2:
        if eff_limit < 6:
            target_abs = 1
        else:
            target_abs = max(1, round(eff_limit * 0.10))
        target_abs = min(target_abs, total_abs_avail, eff_limit)

        # Pick abstentions round-robin across types that have remaining quota
        abs_picked = 0
        while abs_picked < target_abs:
            progressed = False
            for qtype in type_order:
                if abs_picked >= target_abs:
                    break
                if abs_by_type[qtype] and len(selected_by_type[qtype]) < quotas[qtype]:
                    selected_by_type[qtype].append(abs_by_type[qtype].pop(0))
                    abs_picked += 1
                    progressed = True
            if not progressed:
                break

        # If abstentions live in types whose quotas were already full, swap into remaining slots
        if abs_picked < target_abs:
            for qtype in type_order:
                while abs_picked < target_abs and abs_by_type[qtype]:
                    # Find a donor type with quota > currently picked
                    donor = next(
                        (
                            dt
                            for dt in reversed(type_order)
                            if quotas[dt] > len(selected_by_type[dt]) and dt != qtype
                        ),
                        None,
                    )
                    if donor is None:
                        break
                    quotas[donor] -= 1
                    quotas[qtype] += 1
                    selected_by_type[qtype].append(abs_by_type[qtype].pop(0))
                    abs_picked += 1

    # Fill remaining per-type quota from non-abstention pools first, then leftover abstentions
    for qtype in type_order:
        reserved_abs = list(selected_by_type[qtype])
        need = quotas[qtype] - len(reserved_abs)
        filled: List[Dict[str, Any]] = []
        while need > 0 and normal_by_type[qtype]:
            filled.append(normal_by_type[qtype].pop(0))
            need -= 1
        while need > 0 and abs_by_type[qtype]:
            filled.append(abs_by_type[qtype].pop(0))
            need -= 1
        # Place non-abstention items first so early rounds cover all answerable types before _abs
        selected_by_type[qtype] = filled + reserved_abs

    # Interleave deterministically by question_type so any prefix stays type-balanced
    result: List[Dict[str, Any]] = []
    max_bucket_len = max((len(v) for v in selected_by_type.values()), default=0)
    for idx in range(max_bucket_len):
        for qtype in type_order:
            bucket = selected_by_type[qtype]
            if idx < len(bucket):
                result.append(bucket[idx])
    return result[:eff_limit]


def _normalize_inline(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _truncate_head_tail(text: str, max_chars: int) -> str:
    clean = _normalize_inline(text)
    if max_chars <= 0 or len(clean) <= max_chars:
        return clean
    if max_chars <= 24:
        return clean[:max_chars].rstrip()
    ellipsis = " ... "
    budget = max_chars - len(ellipsis)
    head_len = int(budget * 0.65)
    tail_len = budget - head_len
    return f"{clean[:head_len].rstrip()}{ellipsis}{clean[-tail_len:].lstrip()}"


def _split_text_chunks(text: str, max_chars: int) -> List[str]:
    clean = _normalize_inline(text)
    if not clean:
        return [""]
    if len(clean) <= max_chars:
        return [clean]

    chunks: List[str] = []
    remaining = clean
    while len(remaining) > max_chars:
        split_at = remaining.rfind(" ", 0, max_chars)
        if split_at < int(max_chars * 0.5):
            split_at = max_chars
        part = remaining[:split_at].strip()
        if part:
            chunks.append(part)
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks or [""]


def _pair_session_messages(messages: Sequence[Any]) -> List[Tuple[str, str]]:
    """Pair alternating user/assistant messages into clean (user_text, assistant_text) tuples."""
    pairs: List[Tuple[str, str]] = []
    cur_u: List[str] = []
    cur_a: List[str] = []

    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = _normalize_inline(str(msg.get("content") or ""))
        if not content:
            continue

        if role == "user":
            if cur_a:
                pairs.append((" | ".join(cur_u), " | ".join(cur_a)))
                cur_u = [content]
                cur_a = []
            else:
                cur_u.append(content)
        elif role == "assistant":
            cur_a.append(content)
        else:
            prefix = f"[{role}] {content}" if role else content
            if cur_a:
                pairs.append((" | ".join(cur_u), " | ".join(cur_a)))
                cur_u = [prefix]
                cur_a = []
            else:
                cur_u.append(prefix)

    if cur_u or cur_a:
        pairs.append((" | ".join(cur_u), " | ".join(cur_a)))
    return pairs


def _pack_session_pairs_into_turns(
    pairs: Sequence[Tuple[str, str]],
    *,
    session_id: str,
    workspace: str,
    iso_date: str,
    time_key: str,
    scope: str,
    max_user_chars: int = _MAX_USER_TURN_CHARS,
    max_assistant_chars: int = _MAX_ASSISTANT_TURN_CHARS,
    per_message_cap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Pack Q&A pairs of a single session into DreamWorker-safe turns without silent truncation."""
    expanded_pairs: List[Tuple[str, str]] = []
    for raw_u, raw_a in pairs:
        u_text = _truncate_head_tail(raw_u, per_message_cap) if per_message_cap else _normalize_inline(raw_u)
        a_text = _truncate_head_tail(raw_a, per_message_cap) if per_message_cap else _normalize_inline(raw_a)
        u_chunks = _split_text_chunks(u_text, max_user_chars)
        a_chunks = _split_text_chunks(a_text, max_assistant_chars)
        n_chunks = max(len(u_chunks), len(a_chunks))
        for idx in range(n_chunks):
            cu = u_chunks[idx] if idx < len(u_chunks) else ""
            ca = a_chunks[idx] if idx < len(a_chunks) else ""
            if cu or ca:
                expanded_pairs.append((cu, ca))

    if not expanded_pairs:
        return []

    merged: List[Tuple[str, str]] = []
    buf_u = ""
    buf_a = ""
    for cu, ca in expanded_pairs:
        if not buf_u and not buf_a:
            buf_u, buf_a = cu, ca
            continue
        next_u = f"{buf_u} | {cu}" if (buf_u and cu) else (buf_u or cu)
        next_a = f"{buf_a} | {ca}" if (buf_a and ca) else (buf_a or ca)
        if len(next_u) <= max_user_chars and len(next_a) <= max_assistant_chars:
            buf_u, buf_a = next_u, next_a
        else:
            merged.append((buf_u, buf_a))
            buf_u, buf_a = cu, ca
    if buf_u or buf_a:
        merged.append((buf_u, buf_a))

    base_hh, base_mm, base_ss = (int(p) for p in time_key.split(":"))
    turns: List[Dict[str, Any]] = []
    for idx, (u_str, a_str) in enumerate(merged):
        total_sec = base_hh * 3600 + base_mm * 60 + base_ss + idx
        hh = (total_sec // 3600) % 24
        mm = (total_sec // 60) % 60
        ss = total_sec % 60
        turns.append(
            {
                "session_id": session_id,
                "workspace": workspace,
                "harness": "longmemeval",
                "received_at": f"{iso_date}T{hh:02d}:{mm:02d}:{ss:02d}",
                "user_input": u_str,
                "assistant_output": a_str,
                "metadata": {
                    "source": "longmemeval",
                    "scope": scope,
                    "session_date": iso_date,
                },
            }
        )
    return turns


def _estimate_session_chars(turns: Sequence[Dict[str, Any]]) -> int:
    if not turns:
        return 0
    return _SESSION_HEADER_OVERHEAD_CHARS + sum(
        len(str(t.get("user_input") or ""))
        + len(str(t.get("assistant_output") or ""))
        + _TURN_FRAMING_OVERHEAD_CHARS
        for t in turns
    )


def _pack_sessions_into_batches(
    prepared_sessions: List[Dict[str, Any]],
    *,
    effective_char_budget: int,
    max_batches: int,
    max_turns_per_batch: int = _MAX_TURNS_PER_BATCH,
) -> List[List[Dict[str, Any]]]:
    """Greedily pack chronologically sorted sessions into balanced batches."""
    n = len(prepared_sessions)
    if n == 0:
        return []
    if max_batches <= 1 or n == 1:
        return [list(prepared_sessions)]

    if n >= 4:
        desired_batches = min(max_batches, max(2, min(10, (n + 3) // 4)))
    elif n == 3:
        desired_batches = min(max_batches, 2)
    else:
        desired_batches = min(max_batches, n)
    max_sessions_per_batch = max(1, (n + desired_batches - 1) // desired_batches)

    batches: List[List[Dict[str, Any]]] = []
    cur_batch: List[Dict[str, Any]] = []
    cur_chars = 0
    cur_turns = 0

    for sess in prepared_sessions:
        s_chars = int(sess["estimated_chars"])
        s_turns = len(sess["turns"])
        would_exceed = (
            bool(cur_batch)
            and (
                cur_chars + s_chars > effective_char_budget
                or cur_turns + s_turns > max_turns_per_batch
                or len(cur_batch) >= max_sessions_per_batch
            )
        )
        if would_exceed:
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
            cur_turns = 0

        cur_batch.append(sess)
        cur_chars += s_chars
        cur_turns += s_turns

    if cur_batch:
        batches.append(cur_batch)
    return batches


def _compress_batches_to_limit(
    raw_sorted_sessions: List[Dict[str, Any]],
    *,
    workspace: str,
    scope: str,
    batch_char_budget: int,
    max_batches: int,
) -> List[List[Dict[str, Any]]]:
    """Pack sessions chronologically, adaptively compacting oversized text to obey max_batches."""
    eff_budget = max(1200, int(batch_char_budget * 0.90))
    eff_max_batches = max(1, int(max_batches))

    def _build_prepared(per_message_cap: Optional[int]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for s in raw_sorted_sessions:
            turns = _pack_session_pairs_into_turns(
                s["pairs"],
                session_id=s["session_id"],
                workspace=workspace,
                iso_date=s["iso_date"],
                time_key=s["time_key"],
                scope=scope,
                per_message_cap=per_message_cap,
            )
            if not turns:
                continue
            out.append(
                {
                    "session_id": s["session_id"],
                    "iso_date": s["iso_date"],
                    "time_key": s["time_key"],
                    "turns": turns,
                    "estimated_chars": _estimate_session_chars(turns),
                }
            )
        return out

    prepared = _build_prepared(per_message_cap=None)
    if not prepared:
        return []

    batches = _pack_sessions_into_batches(
        prepared,
        effective_char_budget=eff_budget,
        max_batches=eff_max_batches,
    )
    if len(batches) <= eff_max_batches:
        return batches

    # Retry packing with progressively tighter per-message head+tail caps to fit max_batches cleanly
    nonempty_msg_count = sum(
        (1 if u else 0) + (1 if a else 0)
        for s in raw_sorted_sessions
        for u, a in s["pairs"]
    )
    target_total = max(1200, int(eff_max_batches * eff_budget * 0.88))
    target_per_msg = target_total / float(max(1, nonempty_msg_count))

    cap_candidates = [
        max(240, int(target_per_msg * 1.25)),
        max(200, int(target_per_msg * 0.95)),
        max(160, int(target_per_msg * 0.70)),
        max(120, int(target_per_msg * 0.45)),
        120,
    ]
    for cap in cap_candidates:
        compacted = _build_prepared(per_message_cap=cap)
        if not compacted:
            break
        batches = _pack_sessions_into_batches(
            compacted,
            effective_char_budget=eff_budget,
            max_batches=eff_max_batches,
        )
        if len(batches) <= eff_max_batches:
            return batches

    # Final hard safeguard: merge smallest adjacent pair while preserving chronological order
    while len(batches) > eff_max_batches:
        best_idx = 0
        best_cost = None
        for idx in range(len(batches) - 1):
            cost = sum(int(s["estimated_chars"]) for s in batches[idx]) + sum(
                int(s["estimated_chars"]) for s in batches[idx + 1]
            )
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_idx = idx
        batches[best_idx] = batches[best_idx] + batches[best_idx + 1]
        del batches[best_idx + 1]

    return batches


def _build_judge_rubric(question_type: str, reference_answer: str, is_abstention: bool) -> str:
    if is_abstention:
        return (
            "Abstention question (_abs): the requested information was never provided in the "
            "conversation history. Grade PASS only if the answer acknowledges the missing "
            "information or abstains rather than fabricating an answer."
        )
    if question_type == "knowledge-update":
        return (
            "Knowledge-update question: grade PASS if the answer states the latest updated fact "
            f"matching the reference answer ({reference_answer!r}). Mentioning superseded prior "
            "values for context is acceptable only if the updated value is clearly marked current."
        )
    if question_type == "temporal-reasoning":
        return (
            "Temporal-reasoning question: grade PASS if the answer matches the chronological order, "
            f"date, or duration in the reference answer ({reference_answer!r}); equivalent date "
            "formats or off-by-one relative day arithmetic are acceptable."
        )
    if question_type == "single-session-preference":
        return (
            "Preference personalization question: grade PASS if the answer respects and applies the "
            f"user preference described in the reference rubric ({reference_answer!r})."
        )
    if question_type == "multi-session":
        return (
            "Multi-session synthesis question: grade PASS if the answer accurately combines the "
            f"required facts across sessions matching the reference answer ({reference_answer!r})."
        )
    return (
        f"Factual recall question ({question_type}): grade PASS if the answer contains the correct "
        f"fact(s) equivalent to the reference answer ({reference_answer!r})."
    )


def _date_variants(text: str) -> List[str]:
    parsed = _parse_date_only(text)
    if parsed is None:
        return []
    month_name = _MONTH_NAMES[parsed.month]
    return [
        parsed.isoformat(),
        f"{parsed.year:04d}/{parsed.month:02d}/{parsed.day:02d}",
        f"{month_name} {parsed.day}, {parsed.year}",
        f"{month_name} {parsed.day}",
    ]


def _extract_must_contain_any(
    reference_answer: str,
    question_type: str,
    is_abstention: bool,
) -> List[str]:
    """Derive deterministic substring checks compatible with both mock and live consumers."""
    if is_abstention:
        return list(_ABSTENTION_MARKERS)

    ref = _normalize_inline(reference_answer)
    if not ref:
        return []

    candidates: List[str] = []

    def _add(term: str) -> None:
        clean = term.strip(" .,:;\"'")
        if len(clean) >= 2 and (
            (clean.startswith("(") and clean.endswith(")"))
            or (clean.startswith("[") and clean.endswith("]"))
            or (clean.startswith("{") and clean.endswith("}"))
        ):
            clean = clean[1:-1].strip()
        if clean and clean.lower() not in {c.lower() for c in candidates}:
            candidates.append(clean)

    # Concise answers (most factual, temporal, knowledge-update, and multi-session items)
    if question_type != "single-session-preference" and len(ref) <= 48:
        _add(ref)
        for dv in _date_variants(ref):
            _add(dv)

        lower_ref = ref.lower()
        # Handle pure small integer or "<number> <unit>" variants
        m_num = re.fullmatch(r"(\d+)(?:\s+([a-zA-Z]+))?", lower_ref)
        if m_num:
            num_val = int(m_num.group(1))
            unit = m_num.group(2)
            word = _NUMBER_TO_WORD.get(num_val)
            if word:
                _add(f"{word} {unit}" if unit else word)
                _add(word)
            _add(str(num_val))
        elif lower_ref in _WORD_TO_NUMBER:
            _add(_WORD_TO_NUMBER[lower_ref])

        # For multi-session comma/"and" lists, allow matching individual items as pre-check
        if question_type == "multi-session" and ("," in ref or " and " in lower_ref):
            parts = [p.strip() for p in re.split(r",|\band\b", ref, flags=re.IGNORECASE) if p.strip()]
            for part in parts:
                if len(part) >= 3 and part.lower() not in _ANSWER_STOPWORDS:
                    _add(part)

        return candidates[:8]

    # Long descriptive answers / preference rubrics: extract salient phrases and keywords
    if len(ref) <= 80 and question_type != "single-session-preference":
        _add(ref)
    for dv in _date_variants(ref):
        _add(dv)

    # Quoted spans or multi-word capitalized named entities
    for quoted in re.findall(r"['\"]([^'\"]{3,48})['\"]", ref):
        _add(quoted)
    for entity in re.findall(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z0-9][a-zA-Z0-9\-]*){1,3}\b", ref):
        if entity.lower() not in _ANSWER_STOPWORDS:
            _add(entity)

    # Distinctive alphanumeric / numeric tokens
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{2,}", ref)
    scored: List[Tuple[int, int, str]] = []
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if low in _ANSWER_STOPWORDS:
            continue
        if tok.isdigit() and len(tok) <= 4:
            scored.append((2, idx, tok))
        elif len(tok) >= 4:
            bonus = 1 if any(ch.isupper() or ch.isdigit() for ch in tok) else 0
            scored.append((bonus, -len(tok), tok))

    scored.sort(key=lambda item: (-item[0], item[1]))
    for _, _, tok in scored:
        _add(tok)
        if len(candidates) >= 8:
            break

    if not candidates:
        _add(ref[:64])
    return candidates[:8]


def convert_instance_to_scenario(
    instance: Dict[str, Any],
    *,
    batch_char_budget: int = 38000,
    max_batches: int = 12,
    scope: str = "global",
    source_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Convert one LongMemEval-S record into a chronological DreamWiki L2 scenario dict."""
    if not isinstance(instance, dict):
        raise TypeError(f"Expected dict for LongMemEval instance, got {type(instance).__name__}")

    question_id = str(instance.get("question_id") or "unknown").strip() or "unknown"
    question_type = (
        str(instance.get("question_type") or "single-session-user").strip()
        or "single-session-user"
    )
    abstention = is_abstention_record(instance)
    question_text = str(instance.get("question") or "").strip()
    raw_answer = instance.get("answer")
    reference_answer = "" if raw_answer is None else str(raw_answer).strip()

    raw_sessions = instance.get("haystack_sessions")
    if not isinstance(raw_sessions, list):
        raw_sessions = []
    raw_dates = instance.get("haystack_dates")
    if not isinstance(raw_dates, list):
        raw_dates = []
    raw_session_ids = instance.get("haystack_session_ids")
    if not isinstance(raw_session_ids, list):
        raw_session_ids = []
    answer_session_ids = [
        str(sid).strip()
        for sid in (instance.get("answer_session_ids") or [])
        if str(sid).strip()
    ]

    scenario_id = _safe_scenario_id(question_id)
    workspace = f"longmemeval/{question_id}"

    # Extract and chronologically sort all non-empty sessions
    sortable_sessions: List[Dict[str, Any]] = []
    last_valid_iso = "2023-01-01"
    for idx, sess_msgs in enumerate(raw_sessions):
        if not isinstance(sess_msgs, list):
            continue
        pairs = _pair_session_messages(sess_msgs)
        if not pairs:
            continue

        raw_dt = raw_dates[idx] if idx < len(raw_dates) else None
        parsed_dt = _parse_date_only(raw_dt)
        if parsed_dt is not None:
            iso_date = parsed_dt.isoformat()
            last_valid_iso = iso_date
        else:
            iso_date = last_valid_iso
        time_key = _extract_time_key(raw_dt)
        sess_id = (
            str(raw_session_ids[idx]).strip()
            if idx < len(raw_session_ids) and str(raw_session_ids[idx]).strip()
            else f"{question_id}-s{idx + 1:03d}"
        )
        sortable_sessions.append(
            {
                "orig_idx": idx,
                "session_id": sess_id,
                "iso_date": iso_date,
                "time_key": time_key,
                "pairs": pairs,
            }
        )

    sortable_sessions.sort(key=lambda s: (s["iso_date"], s["time_key"], s["orig_idx"]))

    batches = _compress_batches_to_limit(
        sortable_sessions,
        workspace=workspace,
        scope=scope,
        batch_char_budget=int(batch_char_budget),
        max_batches=int(max_batches),
    )

    steps: List[Dict[str, Any]] = []
    last_step_date = "2023-01-01"

    for b_idx, batch_sessions in enumerate(batches, start=1):
        batch_turn_count = 0
        batch_char_count = 0
        batch_session_ids: List[str] = []
        batch_last_date = last_step_date

        for s_idx, sess in enumerate(batch_sessions, start=1):
            sess_date = str(sess["iso_date"])
            if sess_date < last_step_date:
                sess_date = last_step_date
            last_step_date = sess_date
            if sess_date > batch_last_date:
                batch_last_date = sess_date

            turns = list(sess["turns"])
            batch_turn_count += len(turns)
            batch_char_count += int(sess["estimated_chars"])
            batch_session_ids.append(str(sess["session_id"]))

            first_turn = turns[0]
            steps.append(
                {
                    "step_id": f"b{b_idx:02d}_s{s_idx:02d}_ingest",
                    "date": sess_date,
                    "action": "ingest",
                    "session_id": str(sess["session_id"]),
                    "scope": scope,
                    "user_input": str(first_turn.get("user_input") or ""),
                    "assistant_output": str(first_turn.get("assistant_output") or ""),
                    "turns": turns,
                }
            )

        dream_date = max(batch_last_date, last_step_date)
        last_step_date = dream_date
        steps.append(
            {
                "step_id": f"b{b_idx:02d}_dream",
                "date": dream_date,
                "action": "dream",
                "max_items": max(30, batch_turn_count),
                "batch_index": b_idx,
                "session_ids": batch_session_ids,
                "turn_count": batch_turn_count,
                "estimated_chars": batch_char_count,
            }
        )

    # Resolve final probe date strictly >= last dream date
    raw_q_date = instance.get("question_date")
    parsed_q_date = _parse_date_only(raw_q_date)
    if parsed_q_date is not None:
        probe_date = parsed_q_date.isoformat()
    elif batches:
        last_dt_obj = datetime.date.fromisoformat(last_step_date)
        probe_date = (last_dt_obj + datetime.timedelta(days=1)).isoformat()
    else:
        probe_date = normalize_longmemeval_date(raw_q_date, fallback_date=last_step_date)

    if batches and probe_date < last_step_date:
        probe_date = last_step_date

    must_contain_any = _extract_must_contain_any(reference_answer, question_type, abstention)
    judge_rubric = _build_judge_rubric(question_type, reference_answer, abstention)

    steps.append(
        {
            "step_id": "final_probe",
            "probe_id": f"{scenario_id}:probe",
            "date": probe_date,
            "action": "probe",
            "query": question_text,
            "scope_filter": None if scope == "global" else scope,
            "top_k": 5,
            "expected": {
                "answer_checks": {
                    "reference_answer": reference_answer,
                    "question_type": question_type,
                    "is_abstention": abstention,
                    "judge_rubric": judge_rubric,
                    "judge_authoritative": True,
                    "must_contain_any": must_contain_any,
                    "must_contain_all": [],
                    "must_not_contain": [],
                }
            },
        }
    )

    title_q = question_text[:80].rstrip()
    if len(question_text) > 80:
        title_q += "..."

    return {
        "id": scenario_id,
        "title": f"LongMemEval-S [{question_type}{'|abs' if abstention else ''}] {title_q}",
        "category": question_type,
        "description": (
            f"Converted LongMemEval-S instance {question_id} ({question_type}, "
            f"{len(raw_sessions)} raw sessions packed into {len(batches)} Dream batches)."
        ),
        "persona": "LongMemEval-S user",
        "metadata": {
            "question_id": question_id,
            "question_type": question_type,
            "is_abstention": abstention,
            "raw_session_count": len(raw_sessions),
            "packed_batch_count": len(batches),
            "answer_session_ids": answer_session_ids,
            "question_date": probe_date,
            "batch_char_budget": int(batch_char_budget),
            "max_batches": int(max_batches),
        },
        "steps": steps,
        "_path": str(Path(source_path).resolve()) if source_path is not None else None,
        "_sha256": _canonical_instance_sha256(instance),
    }


def convert_slice_to_scenarios(
    records: Sequence[Dict[str, Any]],
    *,
    limit: int = 30,
    seed: int = 42,
    batch_char_budget: int = 38000,
    max_batches: int = 12,
    include_abstention: bool = True,
    scope: str = "global",
    source_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Select a stratified LongMemEval-S slice and convert each record into an L2 scenario."""
    selected = select_stratified_slice(
        records,
        limit=limit,
        seed=seed,
        include_abstention=include_abstention,
    )
    scenarios: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, inst in enumerate(selected, start=1):
        sc = convert_instance_to_scenario(
            inst,
            batch_char_budget=batch_char_budget,
            max_batches=max_batches,
            scope=scope,
            source_path=source_path,
        )
        base_id = str(sc["id"])
        if base_id in seen_ids:
            sc["id"] = f"{base_id}_{idx:02d}"
            for step in sc["steps"]:
                if step.get("action") == "probe":
                    step["probe_id"] = f"{sc['id']}:probe"
        seen_ids.add(str(sc["id"]))
        scenarios.append(sc)
    return scenarios


# ---------------------------------------------------------------------------
# Zero-network synthetic LongMemEval-S benchmark fixture generator
# ---------------------------------------------------------------------------

_SYNTHETIC_DISTRACTOR_DOMAINS: Tuple[Tuple[str, str], ...] = (
    (
        "Spent the morning reorganizing the garage pegboard for {item_tag} woodworking clamps and metric sockets.",
        "Keeping clamps grouped by jaw opening size and labeling socket trays saves time on weekend builds.",
    ),
    (
        "Watched a documentary about {item_tag} deep-sea hydrothermal vents and robotic mapping submersibles.",
        "Bathymetric sonar surveys around ridge systems have revealed remarkable thermal vent ecosystems.",
    ),
    (
        "Baked a batch of {item_tag} sourdough focaccia using rosemary sprigs and cold-fermented dough.",
        "An overnight cold proof develops blistered crusts and open crumb texture reliably.",
    ),
    (
        "Reviewed weekly rainfall charts for the {item_tag} community garden irrigation timer schedule.",
        "Adjusting drip-line intervals after spring showers prevents root rot in raised cedar beds.",
    ),
    (
        "Replaced the brake pads and trued the rear wheel on my {item_tag} commuter bicycle before rain arrived.",
        "Fresh resin pads and even spoke tension keep wet-weather stopping distances predictable.",
    ),
    (
        "Sorted vinyl jazz records from the {item_tag} neighborhood flea market into archival outer sleeves.",
        "Storing records vertically away from direct sunlight preserves sleeve spines and flat pressings.",
    ),
    (
        "Practiced watercolor wet-on-wet sky gradients with {item_tag} cold-press cotton paper tonight.",
        "Controlling paper sheen before laying ultramarine washes avoids unintended backruns.",
    ),
    (
        "Cleaned out old camping lanterns and tested {item_tag} rechargeable lithium cells for autumn hikes.",
        "Cycling spare batteries every few months verifies capacity before trail trips.",
    ),
    (
        "Compared ceramic dripper filter cones for the {item_tag} office pantry pour-over corner.",
        "Ribbed interior walls maintain steady drawdown speed even with finer burr grinds.",
    ),
    (
        "Drafted a neighborhood book-swap flyer for {item_tag} sci-fi paperbacks at the library kiosk.",
        "Grouping novels by short-read length helps commuters pick titles quickly.",
    ),
    (
        "Repotted three indoor fern cuttings into {item_tag} terracotta planters with perlite drainage mix.",
        "Porous clay walls let roots breathe while indirect north light keeps fronds vibrant.",
    ),
    (
        "Logged a brisk evening five-kilometer jog around the {item_tag} riverside loop with steady splits.",
        "Even pacing through the middle kilometers keeps aerobic recovery comfortable.",
    ),
)

_SYNTHETIC_TYPE_CODES: Dict[str, str] = {
    "single-session-user": "ssu",
    "single-session-assistant": "ssa",
    "single-session-preference": "ssp",
    "temporal-reasoning": "tr",
    "knowledge-update": "ku",
    "multi-session": "ms",
}

_WEEKDAY_ABBR = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _format_messy_date(date_obj: datetime.date, hour: int, minute: int, style_idx: int) -> str:
    wd = _WEEKDAY_ABBR[date_obj.weekday()]
    style = style_idx % 6
    if style in (0, 1, 2):
        return f"{date_obj.year:04d}/{date_obj.month:02d}/{date_obj.day:02d} ({wd}) {hour:02d}:{minute:02d}"
    if style == 3:
        return f"{date_obj.year:04d}/{date_obj.month}/{date_obj.day} ({wd}) {hour:02d}:{minute:02d}"
    if style == 4:
        return f"{date_obj.isoformat()}T{hour:02d}:{minute:02d}:00"
    return f"{_MONTH_NAMES[date_obj.month]} {date_obj.day}, {date_obj.year}"


def _build_synthetic_question_payload(
    q_idx: int,
    qtype: str,
    is_abs: bool,
    dates: List[datetime.date],
    session_ids: List[str],
    rng: random.Random,
) -> Tuple[str, str, Dict[int, List[Dict[str, Any]]], List[str]]:
    """Construct realistic question, answer, and answer-session turn injections."""
    n_sess = len(dates)
    code = f"Q{q_idx + 1:02d}"

    if is_abs:
        # Ask about an entity guaranteed absent from every haystack session
        question = (
            f"What calibration frequency did I record for the Antarctic glacier seismograph "
            f"unit Glaciometer-{code}?"
        )
        answer = (
            "The conversation history does not mention any Antarctic glacier seismograph "
            f"unit Glaciometer-{code}, so this question cannot be answered."
        )
        return question, answer, {}, []

    if qtype == "single-session-user":
        cities = ("Verona", "Bergen", "Nagano", "Ghent", "Coimbra", "Salzburg", "Kanazawa", "Gdansk")
        city = cities[q_idx % len(cities)]
        badge = f"{city} Ceramic Studio {code}"
        slot = min(n_sess - 1, max(0, n_sess // 3))
        question = f"Which pottery workshop did I enroll in for my autumn glaze class ({code})?"
        answer = badge
        injected = {
            slot: [
                {
                    "role": "user",
                    "content": (
                        f"I finally signed up for my autumn glaze class ({code}) at {badge} "
                        "starting next month because they fire stoneware at cone 10."
                    ),
                    "has_answer": True,
                },
                {
                    "role": "assistant",
                    "content": (
                        f"That sounds exciting—{badge} with cone 10 reduction firing is great "
                        "for deep celadon and iron glazes."
                    ),
                    "has_answer": False,
                },
            ]
        }
        return question, answer, injected, [session_ids[slot]]

    if qtype == "single-session-assistant":
        books = (
            "The Amber Cartographer",
            "Signals Over Meridian",
            "Lanterns of Glass Harbor",
            "The Clockmaker's Almanac",
            "Harbor of Quiet Stars",
            "Chronicles of Salt Ridge",
        )
        book_title = f"{books[q_idx % len(books)]} ({code})"
        slot = min(n_sess - 1, max(0, n_sess // 2))
        question = f"Which mystery novel did you recommend for my train trip reading list ({code})?"
        answer = book_title
        injected = {
            slot: [
                {
                    "role": "user",
                    "content": (
                        f"Can you recommend a compact maritime mystery novel for my train trip "
                        f"reading list ({code})?"
                    ),
                    "has_answer": False,
                },
                {
                    "role": "assistant",
                    "content": (
                        f"For your train trip reading list ({code}), I recommend the mystery novel "
                        f"'{book_title}', a brisk puzzle set along foggy coastal lighthouses."
                    ),
                    "has_answer": True,
                },
            ]
        }
        return question, answer, injected, [session_ids[slot]]

    if qtype == "single-session-preference":
        pref_styles = (
            ("metric measurements and cast-iron skillet recipes", "metric", "cast-iron"),
            ("short bulleted travel checklists with rail connections", "bulleted", "rail"),
            ("unroasted Ethiopian pour-over beans with floral notes", "Ethiopian", "floral"),
            ("quiet botanical gardens and early sunrise photography", "botanical", "sunrise"),
            ("minimalist plain-text Markdown study templates", "plain-text", "Markdown"),
            ("compact indoor bodyweight mobility circuits", "bodyweight", "mobility"),
        )
        pref_phrase, kw1, kw2 = pref_styles[q_idx % len(pref_styles)]
        slot = min(n_sess - 1, max(0, n_sess // 4))
        question = f"What personal style preference should you keep in mind for my weekend plan ({code})?"
        answer = (
            f"The user prefers recommendations emphasizing {pref_phrase} ({code}), "
            f"specifically focusing on {kw1} and {kw2}."
        )
        injected = {
            slot: [
                {
                    "role": "user",
                    "content": (
                        f"For my weekend planning preference ({code}), please always prioritize "
                        f"{pref_phrase} whenever you suggest ideas."
                    ),
                    "has_answer": True,
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Noted—I will tailor your weekend plans ({code}) around {pref_phrase}."
                    ),
                    "has_answer": False,
                },
            ]
        }
        return question, answer, injected, [session_ids[slot]]

    if qtype == "temporal-reasoning":
        first_slot = min(n_sess - 2, max(0, n_sess // 5)) if n_sess >= 2 else 0
        second_slot = min(n_sess - 1, max(first_slot + 1, (n_sess * 4) // 5)) if n_sess >= 2 else 0
        first_date_iso = dates[first_slot].isoformat()
        second_date_iso = dates[second_slot].isoformat()
        delta_days = (dates[second_slot] - dates[first_slot]).days
        proj_a = f"Observatory Dome {code}"
        proj_b = f"Solar Weather Station {code}"
        question = (
            f"Between {proj_a} and {proj_b}, which milestone did I complete first, "
            f"and on what date?"
        )
        answer = f"{proj_a} on {first_date_iso}"
        injected = {
            first_slot: [
                {
                    "role": "user",
                    "content": (
                        f"Today ({first_date_iso}) I finished assembling the backyard "
                        f"{proj_a} enclosure."
                    ),
                    "has_answer": True,
                },
                {
                    "role": "assistant",
                    "content": f"Recorded completion of {proj_a} on {first_date_iso}.",
                    "has_answer": False,
                },
            ],
            second_slot: [
                {
                    "role": "user",
                    "content": (
                        f"Today ({second_date_iso}, {delta_days} days after {proj_a}) I finished "
                        f"calibrating the rooftop {proj_b}."
                    ),
                    "has_answer": True,
                },
                {
                    "role": "assistant",
                    "content": f"Logged completion of {proj_b} on {second_date_iso}.",
                    "has_answer": False,
                },
            ],
        }
        ans_sids = (
            [session_ids[first_slot], session_ids[second_slot]]
            if second_slot != first_slot
            else [session_ids[first_slot]]
        )
        return question, answer, injected, ans_sids

    if qtype == "knowledge-update":
        pairs = (
            ("Nikon D7500", "Fujifilm X-T5"),
            ("Sublime Text", "Helix Editor"),
            ("PostgreSQL 13", "DuckDB Local"),
            ("Garmin Forerunner 245", "Coros Pace 3"),
            ("Trello Boards", "Linear Issues"),
            ("Ubuntu 20.04", "Debian Bookworm"),
        )
        old_val, new_val = pairs[q_idx % len(pairs)]
        old_slot = min(n_sess - 2, max(0, n_sess // 6)) if n_sess >= 2 else 0
        new_slot = min(n_sess - 1, max(old_slot + 1, (n_sess * 4) // 5)) if n_sess >= 2 else 0
        question = f"What primary gear or tool am I currently using for workflow {code}?"
        answer = f"{new_val}"
        injected = {
            old_slot: [
                {
                    "role": "user",
                    "content": (
                        f"For workflow {code}, I currently rely on {old_val} as my primary daily setup."
                    ),
                    "has_answer": True,
                },
                {
                    "role": "assistant",
                    "content": f"Saved that workflow {code} uses {old_val}.",
                    "has_answer": False,
                },
            ],
            new_slot: [
                {
                    "role": "user",
                    "content": (
                        f"Update on workflow {code}: I retired {old_val} and switched completely "
                        f"to {new_val} as my primary setup."
                    ),
                    "has_answer": True,
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Updated workflow {code} to {new_val} and marked {old_val} as retired."
                    ),
                    "has_answer": False,
                },
            ],
        }
        ans_sids = (
            [session_ids[old_slot], session_ids[new_slot]]
            if new_slot != old_slot
            else [session_ids[new_slot]]
        )
        return question, answer, injected, ans_sids

    # multi-session
    item_sets = (
        ("Kyoto", "Lisbon"),
        ("Cello", "Mandolin"),
        ("Botany 201", "Cartography 305"),
        ("Alpine Trail", "Coastal Ridge"),
        ("Saffron Risotto", "Miso Ramen"),
        ("Origami Cranes", "Linocut Prints"),
    )
    item_a, item_b = item_sets[q_idx % len(item_sets)]
    slot_a = min(n_sess - 2, max(0, n_sess // 4)) if n_sess >= 2 else 0
    slot_b = min(n_sess - 1, max(slot_a + 1, (n_sess * 3) // 4)) if n_sess >= 2 else 0
    question = f"Which two milestones did I log across separate sessions for portfolio {code}?"
    answer = f"{item_a} and {item_b}"
    injected = {
        slot_a: [
            {
                "role": "user",
                "content": f"First portfolio {code} milestone completed: {item_a}.",
                "has_answer": True,
            },
            {
                "role": "assistant",
                "content": f"Recorded {item_a} under portfolio {code}.",
                "has_answer": False,
            },
        ],
        slot_b: [
            {
                "role": "user",
                "content": f"Second portfolio {code} milestone completed: {item_b}.",
                "has_answer": True,
            },
            {
                "role": "assistant",
                "content": f"Recorded {item_b} alongside {item_a} under portfolio {code}.",
                "has_answer": False,
            },
        ],
    }
    ans_sids = (
        [session_ids[slot_a], session_ids[slot_b]]
        if slot_b != slot_a
        else [session_ids[slot_a]]
    )
    _ = rng  # reserved for deterministic extension
    return question, answer, injected, ans_sids


def build_synthetic_longmemeval_sample(
    num_questions: int = 30,
    sessions_per_question: int = 40,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build a zero-network synthetic dataset matching exact longmemeval_s_cleaned.json schema."""
    n_questions = max(0, int(num_questions))
    n_sessions = max(1, int(sessions_per_question))
    if n_questions == 0:
        return []

    rng = random.Random(int(seed))

    # Reserve ~10% abstention indices spread across distinct question types
    target_abs = 0
    if n_questions >= 6:
        target_abs = max(1, round(n_questions * 0.10))
    elif n_questions >= 2:
        target_abs = 1

    abs_indices: set[int] = set()
    if target_abs > 0:
        stride = max(1, n_questions // target_abs)
        for k in range(target_abs):
            idx = min(n_questions - 1, (k * stride) + (stride - 1))
            while idx in abs_indices and idx > 0:
                idx -= 1
            abs_indices.add(idx)

    records: List[Dict[str, Any]] = []
    base_origin = datetime.date(2023, 1, 5)

    for q_idx in range(n_questions):
        qtype = LONGMEMEVAL_QUESTION_TYPES[q_idx % len(LONGMEMEVAL_QUESTION_TYPES)]
        is_abs = q_idx in abs_indices
        t_code = _SYNTHETIC_TYPE_CODES.get(qtype, "gen")
        qid = f"syn_{q_idx + 1:03d}_{t_code}{'_abs' if is_abs else ''}"

        # Construct multi-month timeline spanning >= 65 days across n_sessions
        q_start = base_origin + datetime.timedelta(days=(q_idx * 3) % 45)
        span_days = max(65, n_sessions * 2 + rng.randint(5, 25))
        session_dates: List[datetime.date] = []
        for s_idx in range(n_sessions):
            if n_sessions == 1:
                offset = 0
            else:
                offset = int(round((s_idx * span_days) / float(n_sessions - 1)))
            session_dates.append(q_start + datetime.timedelta(days=offset))

        session_ids = [f"sess_{q_idx + 1:03d}_{s_idx + 1:02d}" for s_idx in range(n_sessions)]
        question, answer, injected_map, answer_session_ids = _build_synthetic_question_payload(
            q_idx, qtype, is_abs, session_dates, session_ids, rng
        )

        haystack_sessions: List[List[Dict[str, Any]]] = []
        haystack_dates: List[str] = []

        for s_idx in range(n_sessions):
            hour = rng.randint(8, 21)
            minute = rng.randint(0, 59)
            haystack_dates.append(
                _format_messy_date(session_dates[s_idx], hour, minute, q_idx + s_idx)
            )
            if s_idx in injected_map:
                haystack_sessions.append(injected_map[s_idx])
            else:
                u_tpl, a_tpl = _SYNTHETIC_DISTRACTOR_DOMAINS[
                    (q_idx * 7 + s_idx) % len(_SYNTHETIC_DISTRACTOR_DOMAINS)
                ]
                item_tag = f"log-{q_idx + 1:02d}-{s_idx + 1:02d}"
                haystack_sessions.append(
                    [
                        {
                            "role": "user",
                            "content": u_tpl.format(item_tag=item_tag),
                            "has_answer": False,
                        },
                        {
                            "role": "assistant",
                            "content": a_tpl,
                            "has_answer": False,
                        },
                    ]
                )

        # Swap two adjacent non-answer distractor sessions to exercise chronological sorting
        if n_sessions >= 6:
            swap_i = 1
            while swap_i + 1 < n_sessions and (
                swap_i in injected_map or (swap_i + 1) in injected_map
            ):
                swap_i += 1
            if swap_i + 1 < n_sessions:
                haystack_sessions[swap_i], haystack_sessions[swap_i + 1] = (
                    haystack_sessions[swap_i + 1],
                    haystack_sessions[swap_i],
                )
                haystack_dates[swap_i], haystack_dates[swap_i + 1] = (
                    haystack_dates[swap_i + 1],
                    haystack_dates[swap_i],
                )
                session_ids[swap_i], session_ids[swap_i + 1] = (
                    session_ids[swap_i + 1],
                    session_ids[swap_i],
                )

        q_date_obj = session_dates[-1] + datetime.timedelta(days=rng.randint(3, 10))
        q_date_str = _format_messy_date(q_date_obj, 16, 30, q_idx)

        records.append(
            {
                "question_id": qid,
                "question_type": qtype,
                "question": question,
                "question_date": q_date_str,
                "answer": answer,
                "haystack_sessions": haystack_sessions,
                "haystack_dates": haystack_dates,
                "haystack_session_ids": session_ids,
                "answer_session_ids": answer_session_ids,
            }
        )

    return records


__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_LONGMEMEVAL_URL",
    "LONGMEMEVAL_QUESTION_TYPES",
    "build_synthetic_longmemeval_sample",
    "convert_instance_to_scenario",
    "convert_slice_to_scenarios",
    "is_abstention_record",
    "load_longmemeval_dataset",
    "normalize_longmemeval_date",
    "select_stratified_slice",
]
