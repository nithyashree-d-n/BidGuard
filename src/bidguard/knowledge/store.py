"""SQLite repository layer for BidGuard Layer 2."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from bidguard.knowledge.models import (
    AdjustmentKind,
    AuditEvent,
    CostAdjustment,
    DocPage,
    DocumentRecord,
    Evidence,
    GateDecision,
    GateVerdict,
    MaterialityTier,
    NLILabel,
    Requirement,
    ScopeItem,
    ScopeState,
    Tender,
    Vendor,
    VendorResponse,
)

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


_V1_TABLES = (
    "tenders", "vendors", "documents", "doc_pages", "requirements", "scope_items",
    "evidence", "vendor_responses", "cost_adjustments", "gate_decisions", "audit_events",
)


def _needs_migration(conn: sqlite3.Connection) -> bool:
    """True for databases where vendor IDs were unique across all tenders."""
    pk = [r["name"] for r in conn.execute("PRAGMA table_info(vendors)") if r["pk"]]
    return pk == ["vendor_id"]


def _migrate_global_ids(conn: sqlite3.Connection, schema_sql: str) -> None:
    """Rebuild a v1 database so vendor/requirement/scope IDs are unique per tender."""
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("PRAGMA legacy_alter_table = ON")
    present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    tables = [t for t in _V1_TABLES if t in present]
    columns = {
        t: [r["name"] for r in conn.execute(f"PRAGMA table_info({t})")] for t in tables
    }
    indexes = [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")
    ]
    try:
        conn.execute("BEGIN IMMEDIATE")
        for index in indexes:
            conn.execute(f'DROP INDEX "{index}"')
        for t in tables:
            conn.execute(f"ALTER TABLE {t} RENAME TO {t}_v1")
        for statement in schema_sql.split(";"):
            if statement.strip() and not statement.strip().upper().startswith("PRAGMA"):
                conn.execute(statement)
        for t in tables:
            cols = ", ".join(columns[t])
            conn.execute(f"INSERT INTO {t} ({cols}) SELECT {cols} FROM {t}_v1")
        # v1 stored a vendor only under its first tender. Restore the missing rows with a
        # zero price: the other tender's price is unknown, and must not be guessed.
        conn.execute(
            """
            INSERT OR IGNORE INTO vendors
                (vendor_id, tender_id, name, gstin, cin, base_bid_amount, currency, status)
            SELECT DISTINCT v.vendor_id, x.tender_id, v.name, v.gstin, v.cin, 0.0,
                   v.currency, v.status
            FROM (SELECT tender_id, vendor_id FROM documents
                  UNION SELECT tender_id, vendor_id FROM vendor_responses
                  UNION SELECT tender_id, vendor_id FROM cost_adjustments
                  UNION SELECT tender_id, vendor_id FROM gate_decisions) x
            JOIN vendors_v1 v ON v.vendor_id = x.vendor_id
            """
        )
        # Drop links that pointed at another tender's requirement or scope item.
        for t, col, target in (
            ("vendor_responses", "requirement_id", "requirements"),
            ("gate_decisions", "requirement_id", "requirements"),
            ("vendor_responses", "scope_item_id", "scope_items"),
            ("cost_adjustments", "scope_item_id", "scope_items"),
        ):
            conn.execute(
                f"UPDATE {t} SET {col} = NULL WHERE {col} IS NOT NULL AND NOT EXISTS "
                f"(SELECT 1 FROM {target} q WHERE q.tender_id = {t}.tender_id AND q.{col} = {t}.{col})"
            )
        for t in tables:
            conn.execute(f"DROP TABLE {t}_v1")
        if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise sqlite3.IntegrityError("Database upgrade found inconsistent rows; nothing changed.")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA legacy_alter_table = OFF")
        conn.execute("PRAGMA foreign_keys = ON")


def _update_clause(key: str, *fields: str) -> str:
    return f" ON CONFLICT({key}) DO UPDATE SET " + ", ".join(f"{x} = excluded.{x}" for x in fields)


class KnowledgeStore:
    """SQLite-backed knowledge store enforcing foreign keys and structured provenance."""

    def __init__(self, db_path: str | Path) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path: str | Path = ":memory:" if self._is_memory else Path(db_path)
        self._memory_conn: sqlite3.Connection | None = None
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:")
                self._memory_conn.row_factory = sqlite3.Row
            conn = self._memory_conn
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        else:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def close(self) -> None:
        """Close any persistent in-memory connection."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def init_schema(self) -> None:
        """Initialize SQLite tables and indexes from schema.sql."""
        schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            if _needs_migration(conn):
                _migrate_global_ids(conn, schema_sql)
            conn.executescript(schema_sql)
            conn.execute("PRAGMA foreign_keys = ON;")

    # --- Tenders ---

    def create_tender(self, tender: Tender, *, update: bool = False) -> Tender:
        """Insert a new tender record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tenders (
                    tender_id, title, currency, target_delivery_date,
                    tax_config_json, rate_card_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """
                + (_update_clause("tender_id", "title", "currency", "target_delivery_date", "tax_config_json", "rate_card_json") if update else ""),
                (
                    tender.tender_id,
                    tender.title,
                    tender.currency,
                    tender.target_delivery_date,
                    _json_dumps(tender.tax_config),
                    _json_dumps(tender.rate_card),
                    tender.created_at,
                ),
            )
        return tender

    def get_tender(self, tender_id: str) -> Tender | None:
        """Fetch a tender by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tenders WHERE tender_id = ?",
                (tender_id,),
            ).fetchone()
        return self._row_to_tender(row) if row else None

    def list_tenders(self) -> list[Tender]:
        """List all tenders ordered by creation time."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tenders ORDER BY created_at ASC"
            ).fetchall()
        return [self._row_to_tender(row) for row in rows]

    @staticmethod
    def _row_to_tender(row: sqlite3.Row) -> Tender:
        return Tender(
            tender_id=row["tender_id"],
            title=row["title"],
            currency=row["currency"],
            target_delivery_date=row["target_delivery_date"],
            tax_config=json.loads(row["tax_config_json"]),
            rate_card=json.loads(row["rate_card_json"]),
            created_at=row["created_at"],
        )

    # --- Vendors ---

    def add_vendor(self, vendor: Vendor, *, update: bool = False) -> Vendor:
        """Insert a vendor participating in a tender."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vendors (
                    vendor_id, tender_id, name, gstin, cin,
                    base_bid_amount, currency, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """
                + (_update_clause("tender_id, vendor_id", "name", "gstin", "cin", "base_bid_amount", "currency", "status") if update else ""),
                (
                    vendor.vendor_id,
                    vendor.tender_id,
                    vendor.name,
                    vendor.gstin,
                    vendor.cin,
                    vendor.base_bid_amount,
                    vendor.currency,
                    vendor.status,
                ),
            )
        return vendor

    def get_vendor(self, vendor_id: str, tender_id: str | None = None) -> Vendor | None:
        """Fetch a vendor. tender_id is required once a vendor bids on several tenders."""
        query = "SELECT * FROM vendors WHERE vendor_id = ?"
        params: list[Any] = [vendor_id]
        if tender_id is not None:
            query += " AND tender_id = ?"
            params.append(tender_id)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        if len(rows) > 1:
            raise ValueError(f"Vendor '{vendor_id}' bids on several tenders; specify tender_id.")
        return self._row_to_vendor(rows[0]) if rows else None

    def list_vendors(self, tender_id: str) -> list[Vendor]:
        """List all vendors for a tender."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM vendors WHERE tender_id = ? ORDER BY name ASC",
                (tender_id,),
            ).fetchall()
        return [self._row_to_vendor(row) for row in rows]

    @staticmethod
    def _row_to_vendor(row: sqlite3.Row) -> Vendor:
        return Vendor(
            vendor_id=row["vendor_id"],
            tender_id=row["tender_id"],
            name=row["name"],
            gstin=row["gstin"],
            cin=row["cin"],
            base_bid_amount=row["base_bid_amount"],
            currency=row["currency"],
            status=row["status"],
        )

    # --- Documents & Pages ---

    def add_document(self, doc: DocumentRecord) -> DocumentRecord:
        """Insert an immutable SHA-256 versioned document record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_version_id, tender_id, vendor_id, doc_role, filename,
                    sha256, parser_version, ocr_engine, revision_label,
                    issue_date, is_superseded, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.doc_version_id,
                    doc.tender_id,
                    doc.vendor_id,
                    doc.doc_role,
                    doc.filename,
                    doc.sha256,
                    doc.parser_version,
                    doc.ocr_engine,
                    doc.revision_label,
                    doc.issue_date,
                    int(doc.is_superseded),
                    doc.created_at,
                ),
            )
        return doc

    def get_document(self, doc_version_id: str) -> DocumentRecord | None:
        """Fetch a document record by version ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_version_id = ?",
                (doc_version_id,),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(
        self,
        tender_id: str,
        vendor_id: str | None = None,
        include_superseded: bool = True,
    ) -> list[DocumentRecord]:
        """List documents for a tender, optionally filtered by vendor and superseded status."""
        query = "SELECT * FROM documents WHERE tender_id = ?"
        params: list[Any] = [tender_id]
        if vendor_id is not None:
            query += " AND vendor_id = ?"
            params.append(vendor_id)
        if not include_superseded:
            query += " AND is_superseded = 0"
        query += " ORDER BY created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_document(row) for row in rows]

    def mark_document_superseded(
        self, doc_version_id: str, is_superseded: bool = True
    ) -> None:
        """Update the superseded flag on a document version."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET is_superseded = ? WHERE doc_version_id = ?",
                (int(is_superseded), doc_version_id),
            )

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_version_id=row["doc_version_id"],
            tender_id=row["tender_id"],
            vendor_id=row["vendor_id"],
            doc_role=row["doc_role"],
            filename=row["filename"],
            sha256=row["sha256"],
            parser_version=row["parser_version"],
            ocr_engine=row["ocr_engine"],
            revision_label=row["revision_label"],
            issue_date=row["issue_date"],
            is_superseded=bool(row["is_superseded"]),
            created_at=row["created_at"],
        )

    def add_doc_page(self, page: DocPage) -> DocPage:
        """Insert a parsed document page with quality gate metadata."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO doc_pages (
                    page_id, doc_version_id, page_number, text_content,
                    quality_score, quality_flags_json, visual_review_required, char_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    page.page_id,
                    page.doc_version_id,
                    page.page_number,
                    page.text_content,
                    page.quality_score,
                    _json_dumps(page.quality_flags),
                    int(page.visual_review_required),
                    page.char_count,
                ),
            )
        return page

    def list_doc_pages(self, doc_version_id: str) -> list[DocPage]:
        """List all pages for a document version ordered by page number."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM doc_pages WHERE doc_version_id = ? ORDER BY page_number ASC",
                (doc_version_id,),
            ).fetchall()
        return [
            DocPage(
                page_id=row["page_id"],
                doc_version_id=row["doc_version_id"],
                page_number=row["page_number"],
                text_content=row["text_content"],
                quality_score=row["quality_score"],
                quality_flags=json.loads(row["quality_flags_json"]),
                visual_review_required=bool(row["visual_review_required"]),
                char_count=row["char_count"],
            )
            for row in rows
        ]

    # --- Requirements ---

    def add_requirement(self, req: Requirement, *, update: bool = False) -> Requirement:
        """Insert a tender technical or statutory requirement."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO requirements (
                    requirement_id, tender_id, code, title, description,
                    category_tier, is_hard_gate, numeric_target, numeric_unit,
                    min_val, max_val
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
                + (_update_clause("tender_id, requirement_id", "code", "title", "description", "category_tier", "is_hard_gate", "numeric_target", "numeric_unit", "min_val", "max_val") if update else ""),
                (
                    req.requirement_id,
                    req.tender_id,
                    req.code,
                    req.title,
                    req.description,
                    req.category_tier.value,
                    int(req.is_hard_gate),
                    req.numeric_target,
                    req.numeric_unit,
                    req.min_val,
                    req.max_val,
                ),
            )
        return req

    def list_requirements(self, tender_id: str) -> list[Requirement]:
        """List all requirements for a tender."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM requirements WHERE tender_id = ? ORDER BY code ASC",
                (tender_id,),
            ).fetchall()
        return [
            Requirement(
                requirement_id=row["requirement_id"],
                tender_id=row["tender_id"],
                code=row["code"],
                title=row["title"],
                description=row["description"],
                category_tier=MaterialityTier(row["category_tier"]),
                is_hard_gate=bool(row["is_hard_gate"]),
                numeric_target=row["numeric_target"],
                numeric_unit=row["numeric_unit"],
                min_val=row["min_val"],
                max_val=row["max_val"],
            )
            for row in rows
        ]

    # --- Scope Items ---

    def add_scope_item(self, item: ScopeItem, *, update: bool = False) -> ScopeItem:
        """Insert a commercial scope register line item."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scope_items (
                    scope_item_id, tender_id, code, description,
                    unit, estimated_qty, default_rate
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """
                + (_update_clause("tender_id, scope_item_id", "code", "description", "unit", "estimated_qty", "default_rate") if update else ""),
                (
                    item.scope_item_id,
                    item.tender_id,
                    item.code,
                    item.description,
                    item.unit,
                    item.estimated_qty,
                    item.default_rate,
                ),
            )
        return item

    def list_scope_items(self, tender_id: str) -> list[ScopeItem]:
        """List all commercial scope items for a tender."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scope_items WHERE tender_id = ? ORDER BY code ASC",
                (tender_id,),
            ).fetchall()
        return [
            ScopeItem(
                scope_item_id=row["scope_item_id"],
                tender_id=row["tender_id"],
                code=row["code"],
                description=row["description"],
                unit=row["unit"],
                estimated_qty=row["estimated_qty"],
                default_rate=row["default_rate"],
            )
            for row in rows
        ]

    # --- Evidence ---

    def add_evidence(self, ev: Evidence) -> Evidence:
        """Insert an evidence citation and NLI verification record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evidence (
                    evidence_id, doc_version_id, vendor_id, page_number,
                    char_start, char_end, bbox_json, quote_text,
                    normalized_text_hash, nli_label, confidence, deduplicated_from
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.evidence_id,
                    ev.doc_version_id,
                    ev.vendor_id,
                    ev.page_number,
                    ev.char_start,
                    ev.char_end,
                    _json_dumps(ev.bbox) if ev.bbox is not None else None,
                    ev.quote_text,
                    ev.normalized_text_hash,
                    ev.nli_label.value,
                    ev.confidence,
                    ev.deduplicated_from,
                ),
            )
        return ev

    def get_evidence(self, evidence_id: str) -> Evidence | None:
        """Fetch an evidence record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM evidence WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
        return self._row_to_evidence(row) if row else None

    def list_evidence(
        self,
        doc_version_id: str | None = None,
        vendor_id: str | None = None,
        tender_id: str | None = None,
    ) -> list[Evidence]:
        """List evidence records, optionally filtered by document version or vendor."""
        query = "SELECT * FROM evidence WHERE 1=1"
        params: list[Any] = []
        if doc_version_id is not None:
            query += " AND doc_version_id = ?"
            params.append(doc_version_id)
        if vendor_id is not None:
            query += " AND vendor_id = ?"
            params.append(vendor_id)
        if tender_id is not None:
            query += " AND doc_version_id IN (SELECT doc_version_id FROM documents WHERE tender_id = ?)"
            params.append(tender_id)
        query += " ORDER BY page_number ASC, char_start ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_evidence(row) for row in rows]

    @staticmethod
    def _row_to_evidence(row: sqlite3.Row) -> Evidence:
        return Evidence(
            evidence_id=row["evidence_id"],
            doc_version_id=row["doc_version_id"],
            vendor_id=row["vendor_id"],
            page_number=row["page_number"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            bbox=json.loads(row["bbox_json"]) if row["bbox_json"] is not None else None,
            quote_text=row["quote_text"],
            normalized_text_hash=row["normalized_text_hash"],
            nli_label=NLILabel(row["nli_label"]),
            confidence=row["confidence"],
            deduplicated_from=row["deduplicated_from"],
        )

    # --- Vendor Responses ---

    def add_vendor_response(self, resp: VendorResponse) -> VendorResponse:
        """Insert a mapped vendor response on the 9-state scope ontology."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vendor_responses (
                    response_id, tender_id, vendor_id, scope_item_id,
                    requirement_id, scope_state, condition_text, alternate_spec,
                    evidence_id, escalated, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resp.response_id,
                    resp.tender_id,
                    resp.vendor_id,
                    resp.scope_item_id,
                    resp.requirement_id,
                    resp.scope_state.value,
                    resp.condition_text,
                    resp.alternate_spec,
                    resp.evidence_id,
                    int(resp.escalated),
                    resp.notes,
                ),
            )
        return resp

    def list_vendor_responses(
        self, tender_id: str, vendor_id: str | None = None
    ) -> list[VendorResponse]:
        """List vendor responses for a tender, optionally filtered by vendor."""
        query = "SELECT * FROM vendor_responses WHERE tender_id = ?"
        params: list[Any] = [tender_id]
        if vendor_id is not None:
            query += " AND vendor_id = ?"
            params.append(vendor_id)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            VendorResponse(
                response_id=row["response_id"],
                tender_id=row["tender_id"],
                vendor_id=row["vendor_id"],
                scope_item_id=row["scope_item_id"],
                requirement_id=row["requirement_id"],
                scope_state=ScopeState(row["scope_state"]),
                condition_text=row["condition_text"],
                alternate_spec=row["alternate_spec"],
                evidence_id=row["evidence_id"],
                escalated=bool(row["escalated"]),
                notes=row["notes"],
            )
            for row in rows
        ]

    # --- Cost Adjustments ---

    def add_cost_adjustment(self, adj: CostAdjustment) -> CostAdjustment:
        """Insert a commercial cost normalization adjustment."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cost_adjustments (
                    adjustment_id, tender_id, vendor_id, scope_item_id,
                    adjustment_kind, amount_min, amount_expected, amount_max,
                    currency, assumption_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    adj.adjustment_id,
                    adj.tender_id,
                    adj.vendor_id,
                    adj.scope_item_id,
                    adj.adjustment_kind.value,
                    adj.amount_min,
                    adj.amount_expected,
                    adj.amount_max,
                    adj.currency,
                    adj.assumption_text,
                ),
            )
        return adj

    def list_cost_adjustments(
        self, tender_id: str, vendor_id: str | None = None
    ) -> list[CostAdjustment]:
        """List cost adjustments for a tender, optionally filtered by vendor."""
        query = "SELECT * FROM cost_adjustments WHERE tender_id = ?"
        params: list[Any] = [tender_id]
        if vendor_id is not None:
            query += " AND vendor_id = ?"
            params.append(vendor_id)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            CostAdjustment(
                adjustment_id=row["adjustment_id"],
                tender_id=row["tender_id"],
                vendor_id=row["vendor_id"],
                scope_item_id=row["scope_item_id"],
                adjustment_kind=AdjustmentKind(row["adjustment_kind"]),
                amount_min=row["amount_min"],
                amount_expected=row["amount_expected"],
                amount_max=row["amount_max"],
                currency=row["currency"],
                assumption_text=row["assumption_text"],
            )
            for row in rows
        ]

    # --- Gate Decisions ---

    def add_gate_decision(self, decision: GateDecision) -> GateDecision:
        """Insert a mandatory gate evaluation decision."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gate_decisions (
                    gate_id, tender_id, vendor_id, requirement_id, verdict,
                    rule_triggered, evidence_id, human_override, override_reason,
                    decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.gate_id,
                    decision.tender_id,
                    decision.vendor_id,
                    decision.requirement_id,
                    decision.verdict.value,
                    decision.rule_triggered,
                    decision.evidence_id,
                    int(decision.human_override),
                    decision.override_reason,
                    decision.decided_at,
                ),
            )
        return decision

    def list_gate_decisions(
        self, tender_id: str, vendor_id: str | None = None
    ) -> list[GateDecision]:
        """List gate decisions for a tender, optionally filtered by vendor."""
        query = "SELECT * FROM gate_decisions WHERE tender_id = ?"
        params: list[Any] = [tender_id]
        if vendor_id is not None:
            query += " AND vendor_id = ?"
            params.append(vendor_id)
        query += " ORDER BY decided_at ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            GateDecision(
                gate_id=row["gate_id"],
                tender_id=row["tender_id"],
                vendor_id=row["vendor_id"],
                requirement_id=row["requirement_id"],
                verdict=GateVerdict(row["verdict"]),
                rule_triggered=row["rule_triggered"],
                evidence_id=row["evidence_id"],
                human_override=bool(row["human_override"]),
                override_reason=row["override_reason"],
                decided_at=row["decided_at"],
            )
            for row in rows
        ]

    # --- Audit Events ---

    def log_audit_event(self, event: AuditEvent) -> AuditEvent:
        """Append an immutable audit event."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    audit_event_id, tender_id, event_type, actor,
                    payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event.audit_event_id,
                    event.tender_id,
                    event.event_type,
                    event.actor,
                    _json_dumps(event.payload),
                    event.created_at,
                ),
            )
        return event

    def list_audit_events(self, tender_id: str) -> list[AuditEvent]:
        """List all audit events for a tender in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events WHERE tender_id = ? ORDER BY created_at ASC",
                (tender_id,),
            ).fetchall()
        return [
            AuditEvent(
                audit_event_id=row["audit_event_id"],
                tender_id=row["tender_id"],
                event_type=row["event_type"],
                actor=row["actor"],
                payload=json.loads(row["payload_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]
