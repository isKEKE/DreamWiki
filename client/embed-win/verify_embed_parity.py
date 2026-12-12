#!/usr/bin/env python3
"""Verify single-space vector parity (cosine > 0.999) between Primary GPU and Fallback CPU endpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SERVER_DIR = str(_REPO_ROOT / "server")
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)

from embeddings import verify_endpoint_parity  # noqa: E402


def run_parity_check(
    primary_url: str,
    fallback_url: str,
    *,
    model_name: str = "Qwen3-Embedding-0.6B-Q8_0",
    min_cosine: float = 0.999,
    api_key: str = "",
    timeout_s: float = 30.0,
    probes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Execute bilingual parity check between two OpenAI-compatible embedding endpoints."""
    return verify_endpoint_parity(
        primary_url=primary_url,
        fallback_url=fallback_url,
        model_name=model_name,
        probes=probes,
        min_cosine=min_cosine,
        api_key=api_key,
        timeout_s=timeout_s,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify vector-space parity between Windows GPU and NAS CPU Qwen3-Embedding endpoints."
    )
    parser.add_argument("--primary", required=True, help="Primary endpoint base URL (e.g. http://127.0.0.1:8790/v1)")
    parser.add_argument("--fallback", required=True, help="Fallback endpoint base URL (e.g. http://192.168.1.100:8790/v1)")
    parser.add_argument("--model", default="Qwen3-Embedding-0.6B-Q8_0", help="Logical embedding model identifier")
    parser.add_argument("--min-cosine", type=float, default=0.999, help="Minimum required cosine similarity (default: 0.999)")
    parser.add_argument("--api-key-env", default="EMBED_API_KEY", help="Optional env var holding Bearer token")
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-request read timeout in seconds")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON summary")
    args = parser.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "").strip() if args.api_key_env else ""
    try:
        res = run_parity_check(
            primary_url=args.primary,
            fallback_url=args.fallback,
            model_name=args.model,
            min_cosine=args.min_cosine,
            api_key=api_key,
            timeout_s=args.timeout,
        )
    except Exception as exc:
        if args.as_json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"[FAIL] Parity check error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if res["ok"] else "FAIL"
        print(f"[{status}] Single-Space Embedding Parity Check ({res['model']})")
        print(f"  Primary  : {res['primary_endpoint']} (dim={res['dim_primary']}, batch={res['primary_batch_ms']}ms)")
        print(f"  Fallback : {res['fallback_endpoint']} (dim={res['dim_fallback']}, batch={res['fallback_batch_ms']}ms)")
        print(f"  Cosine   : min={res['min_cosine']} | mean={res['mean_cosine']} | threshold>={res['threshold']}")
        for item in res["results"]:
            mark = "OK" if item["passed"] else "NG"
            print(f"    [{mark}] ({item['kind']}#{item['index']}) cos={item['cosine']:.6f} | {item['preview']}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
