"""pi_prefilter: A 5 MB, sub-millisecond CPU-only Stage-1 prompt injection pre-filter."""

from pi_prefilter.canonicalize import canonicalize_text, extract_local_spans
from pi_prefilter.model import PIPrefilter, THRESHOLD_PRESETS

__all__ = [
    "PIPrefilter",
    "THRESHOLD_PRESETS",
    "canonicalize_text",
    "extract_local_spans",
]
