"""Core domain exceptions for BidGuard."""


class BidGuardError(Exception):
    """Base exception for all BidGuard errors."""


class DocumentIntakeError(BidGuardError):
    """Raised when document ingestion, parsing, or OCR fails."""


class VerificationError(BidGuardError):
    """Raised when vendor or claim verification fails."""


class GateFailureError(BidGuardError):
    """Raised when a hard procurement gate or policy check fails."""


class NormalizationError(BidGuardError):
    """Raised when commercial, currency, or scope normalization fails."""
