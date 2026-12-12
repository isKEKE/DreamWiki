"""External public benchmark dataset adapters for DreamWiki Causal Eval Harness."""

from __future__ import annotations

from .longmemeval import (
    DEFAULT_CACHE_DIR,
    DEFAULT_LONGMEMEVAL_URL,
    LONGMEMEVAL_QUESTION_TYPES,
    build_synthetic_longmemeval_sample,
    convert_instance_to_scenario,
    convert_slice_to_scenarios,
    is_abstention_record,
    load_longmemeval_dataset,
    normalize_longmemeval_date,
    select_stratified_slice,
)

DATASET_ADAPTER_VERSION = "1.0.0"

__all__ = [
    "DATASET_ADAPTER_VERSION",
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
