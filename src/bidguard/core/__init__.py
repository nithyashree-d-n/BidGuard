"""Core configuration, exception, and hashing primitives for BidGuard."""

from bidguard.core.config import BidGuardSettings
from bidguard.core.exceptions import (
    BidGuardError,
    DocumentIntakeError,
    GateFailureError,
    NormalizationError,
    VerificationError,
)
from bidguard.core.hashing import normalized_text_hash, sha256_bytes, sha256_file

__all__ = [
    "BidGuardError",
    "BidGuardSettings",
    "DocumentIntakeError",
    "GateFailureError",
    "NormalizationError",
    "VerificationError",
    "normalized_text_hash",
    "sha256_bytes",
    "sha256_file",
]
