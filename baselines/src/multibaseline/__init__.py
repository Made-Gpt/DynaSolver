"""Unified interfaces for dynamic CFD baseline adaptation."""

from .rich_adapters import ADAPTER_SPECS, get_adapter_spec, prepare_baseline_input
from .rich_sequence import RichSequenceSample
from .official_backends import build_official_backend, official_backend_status

__all__ = [
    "ADAPTER_SPECS",
    "RichSequenceSample",
    "get_adapter_spec",
    "build_official_backend",
    "official_backend_status",
    "prepare_baseline_input",
]
