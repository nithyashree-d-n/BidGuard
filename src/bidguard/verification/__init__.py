"""Evidence retrieval, prompt-injection defense, NLI, and claim verification."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from bidguard.verification.prompt_guard import (
    PromptGuardResult,
    assert_bidder_isolation,
    detect_prompt_injection,
    wrap_untrusted_passage,
)
from bidguard.verification.retriever import HybridRetriever, RetrievedPassage

__all__ = [
    "PromptGuardResult",
    "assert_bidder_isolation",
    "detect_prompt_injection",
    "wrap_untrusted_passage",
    "HybridRetriever",
    "RetrievedPassage",
]

_LAZY_SUBMODULES = ("bidguard.verification.nli", "bidguard.verification.verifier")


def __getattr__(name: str) -> Any:
    """Lazily expose symbols from nli and verifier once those modules exist."""
    for mod_name in _LAZY_SUBMODULES:
        try:
            module = import_module(mod_name)
        except ModuleNotFoundError:
            continue
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
