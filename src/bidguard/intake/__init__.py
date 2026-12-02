"""Document intake, quality gating, revision detection, and table binding."""

from bidguard.intake.quality_gate import (
    PageQualityReport,
    QualityFlag,
    assess_page_quality,
)
from bidguard.intake.revision import RevisionInfo, detect_revision_metadata

__all__ = [
    "PageQualityReport",
    "QualityFlag",
    "RevisionInfo",
    "assess_page_quality",
    "detect_revision_metadata",
]

try:
    from bidguard.intake.table_binder import (
        BoundTable,
        BoundTableCell,
        bind_table,
        extract_text_tables,
    )

    __all__.extend(
        [
            "BoundTable",
            "BoundTableCell",
            "bind_table",
            "extract_text_tables",
        ]
    )
except ImportError:
    pass

try:
    from bidguard.intake.parser import (
        DocumentIntakeParser,
        ParsedChunk,
        ParsedDocument,
    )

    __all__.extend(
        [
            "DocumentIntakeParser",
            "ParsedChunk",
            "ParsedDocument",
        ]
    )
except ImportError:
    pass
