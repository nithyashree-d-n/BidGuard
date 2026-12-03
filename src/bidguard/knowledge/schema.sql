PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS tenders (
    tender_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'INR',
    target_delivery_date TEXT,
    tax_config_json TEXT NOT NULL DEFAULT '{}',
    rate_card_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vendors (
    vendor_id TEXT NOT NULL,
    tender_id TEXT NOT NULL,
    name TEXT NOT NULL,
    gstin TEXT,
    cin TEXT,
    base_bid_amount REAL NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'INR',
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    PRIMARY KEY (tender_id, vendor_id),
    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documents (
    doc_version_id TEXT PRIMARY KEY,
    tender_id TEXT NOT NULL,
    vendor_id TEXT,
    doc_role TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    parser_version TEXT NOT NULL DEFAULT '1.0',
    ocr_engine TEXT,
    revision_label TEXT,
    issue_date TEXT,
    is_superseded INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id) ON DELETE CASCADE,
    FOREIGN KEY (tender_id, vendor_id) REFERENCES vendors(tender_id, vendor_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS doc_pages (
    page_id TEXT PRIMARY KEY,
    doc_version_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    text_content TEXT NOT NULL DEFAULT '',
    quality_score REAL NOT NULL DEFAULT 1.0,
    quality_flags_json TEXT NOT NULL DEFAULT '[]',
    visual_review_required INTEGER NOT NULL DEFAULT 0,
    char_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (doc_version_id) REFERENCES documents(doc_version_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS requirements (
    requirement_id TEXT NOT NULL,
    tender_id TEXT NOT NULL,
    code TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category_tier TEXT NOT NULL,
    is_hard_gate INTEGER NOT NULL DEFAULT 0,
    numeric_target REAL,
    numeric_unit TEXT,
    min_val REAL,
    max_val REAL,
    PRIMARY KEY (tender_id, requirement_id),
    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS scope_items (
    scope_item_id TEXT NOT NULL,
    tender_id TEXT NOT NULL,
    code TEXT NOT NULL,
    description TEXT NOT NULL,
    unit TEXT NOT NULL DEFAULT 'LS',
    estimated_qty REAL NOT NULL DEFAULT 1.0,
    default_rate REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (tender_id, scope_item_id),
    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT PRIMARY KEY,
    doc_version_id TEXT NOT NULL,
    vendor_id TEXT,
    page_number INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    bbox_json TEXT,
    quote_text TEXT NOT NULL,
    normalized_text_hash TEXT NOT NULL,
    nli_label TEXT NOT NULL DEFAULT 'NOT_ESTABLISHED',
    confidence REAL NOT NULL DEFAULT 0.0,
    deduplicated_from TEXT,
    FOREIGN KEY (doc_version_id) REFERENCES documents(doc_version_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS vendor_responses (
    response_id TEXT PRIMARY KEY,
    tender_id TEXT NOT NULL,
    vendor_id TEXT NOT NULL,
    scope_item_id TEXT,
    requirement_id TEXT,
    scope_state TEXT NOT NULL,
    condition_text TEXT,
    alternate_spec TEXT,
    evidence_id TEXT,
    escalated INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id) ON DELETE CASCADE,
    FOREIGN KEY (tender_id, vendor_id) REFERENCES vendors(tender_id, vendor_id) ON DELETE CASCADE,
    FOREIGN KEY (tender_id, scope_item_id) REFERENCES scope_items(tender_id, scope_item_id),
    FOREIGN KEY (tender_id, requirement_id) REFERENCES requirements(tender_id, requirement_id),
    FOREIGN KEY (evidence_id) REFERENCES evidence(evidence_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS cost_adjustments (
    adjustment_id TEXT PRIMARY KEY,
    tender_id TEXT NOT NULL,
    vendor_id TEXT NOT NULL,
    scope_item_id TEXT,
    adjustment_kind TEXT NOT NULL,
    amount_min REAL NOT NULL DEFAULT 0.0,
    amount_expected REAL NOT NULL DEFAULT 0.0,
    amount_max REAL NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'INR',
    assumption_text TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id) ON DELETE CASCADE,
    FOREIGN KEY (tender_id, vendor_id) REFERENCES vendors(tender_id, vendor_id) ON DELETE CASCADE,
    FOREIGN KEY (tender_id, scope_item_id) REFERENCES scope_items(tender_id, scope_item_id)
);

CREATE TABLE IF NOT EXISTS gate_decisions (
    gate_id TEXT PRIMARY KEY,
    tender_id TEXT NOT NULL,
    vendor_id TEXT NOT NULL,
    requirement_id TEXT,
    verdict TEXT NOT NULL,
    rule_triggered TEXT NOT NULL,
    evidence_id TEXT,
    human_override INTEGER NOT NULL DEFAULT 0,
    override_reason TEXT,
    decided_at TEXT NOT NULL,
    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id) ON DELETE CASCADE,
    FOREIGN KEY (tender_id, vendor_id) REFERENCES vendors(tender_id, vendor_id) ON DELETE CASCADE,
    FOREIGN KEY (tender_id, requirement_id) REFERENCES requirements(tender_id, requirement_id),
    FOREIGN KEY (evidence_id) REFERENCES evidence(evidence_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    audit_event_id TEXT PRIMARY KEY,
    tender_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_vendors_tender ON vendors(tender_id);
CREATE INDEX IF NOT EXISTS idx_documents_tender ON documents(tender_id);
CREATE INDEX IF NOT EXISTS idx_doc_pages_doc ON doc_pages(doc_version_id);
CREATE INDEX IF NOT EXISTS idx_requirements_tender ON requirements(tender_id);
CREATE INDEX IF NOT EXISTS idx_scope_items_tender ON scope_items(tender_id);
CREATE INDEX IF NOT EXISTS idx_evidence_doc ON evidence(doc_version_id);
CREATE INDEX IF NOT EXISTS idx_vendor_responses_tv ON vendor_responses(tender_id, vendor_id);
CREATE INDEX IF NOT EXISTS idx_cost_adjustments_tv ON cost_adjustments(tender_id, vendor_id);
CREATE INDEX IF NOT EXISTS idx_gate_decisions_tv ON gate_decisions(tender_id, vendor_id);
CREATE INDEX IF NOT EXISTS idx_audit_events_tender ON audit_events(tender_id);
