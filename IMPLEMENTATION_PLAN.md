# BidGuard 2.0 — Implementation Plan

**Project:** BidGuard 2.0 (Kaya AI Grand Challenge, Edition 2 — Track 03: Vertical Agents)  
**Core Principle:** Every finding is evidence-verified, every cost adjustment is assumption-transparent, every bidder is evaluated before ranking, and nothing is fabricated.

---

## 1. Target Repository Structure

```text
bidguard-2.0/ (d:\Kaya AI hackathon)
├── pyproject.toml                  # Dependencies, scripts, pytest config
├── .env.example                    # Optional GOOGLE_API_KEY / OPENAI_API_KEY / DATA_GOV_IN_API_KEY
├── README.md                       # Quickstart, architecture, MCP usage, benchmark results
├── Dockerfile                      # One-command containerized run (MCP + UI)
├── IMPLEMENTATION_PLAN.md          # This implementation plan
├── src/
│   └── bidguard/
│       ├── __init__.py
│       ├── core/
│       │   ├── config.py           # Settings, currency rules (INR/USD), model & rate-card defaults
│       │   ├── exceptions.py       # Domain exceptions
│       │   └── hashing.py          # SHA-256 & normalized text hashing utilities
│       ├── knowledge/
│       │   ├── schema.sql          # SQLite relational schema with strict FKs
│       │   ├── models.py           # Pydantic models (9-state ontology, 5-tier materiality, etc.)
│       │   └── store.py            # SQLite DAO / repository layer
│       ├── intake/
│       │   ├── quality_gate.py     # Per-page quality scoring & VISUAL_REVIEW_REQUIRED flags
│       │   ├── revision.py         # Addendum / Revision (Rev A/B, Addendum #) detection
│       │   ├── table_binder.py     # (row_header, column_header, cell_value, unit) extraction
│       │   └── parser.py           # PDF/Doc intake (pdfplumber + optional docling) & chunking
│       ├── verification/
│       │   ├── prompt_guard.py     # Untrusted-document isolation & cross-bidder separation
│       │   ├── retriever.py        # Stage 1: Hybrid BM25 + TF-IDF/embedding passage retrieval
│       │   ├── nli.py              # Stage 2: 3-way NLI (SUPPORTED/CONTRADICTED/NOT_ESTABLISHED)
│       │   └── verifier.py         # Deduplication, calibration, & escalation orchestration
│       ├── agents/
│       │   ├── bid_leveler.py      # BidLeveler + INR/USD Cost Normalizer
│       │   ├── spec_guard.py       # SpecGuard (5-tier materiality & Requirement Decision Matrix)
│       │   ├── vendor_score.py     # VendorScore (7 dimensions, Fact vs Interpretation, NOT_VERIFIED)
│       │   └── lead_time_oracle.py # LeadTimeOracle (P10/P50/P90, time-split validation, priors)
│       ├── decision/
│       │   ├── gates.py            # Mandatory pass/fail gate evaluator
│       │   ├── mcda.py             # Weighted MCDA (35/30/15/15/5) on gate-passing bidders
│       │   ├── sensitivity.py      # +/-10% cost & weight sensitivity analysis
│       │   └── audit.py            # Immutable audit logger & report exporter
│       ├── mcp_server/
│       │   └── server.py           # FastMCP server (Streamable HTTP + stdio) with 6 tools
│       ├── pipeline.py             # End-to-end orchestrator tying Layers 1–5 together
│       └── ui/
│           └── app.py              # Layer 6: Streamlit Evidence Viewer, Assumption Editor & Audit UI
├── data/
│   ├── sample_tender/              # Generated/curated realistic 11kV Switchgear tender + Addendum + 3 bids
│   └── historical_deliveries.csv   # Sample PO-to-actual delivery dataset for LeadTimeOracle validation
└── tests/
    ├── test_knowledge.py
    ├── test_intake.py
    ├── test_verification.py
    ├── test_bid_leveler.py
    ├── test_spec_guard.py
    ├── test_decision_engine.py
    ├── test_vendor_score.py
    ├── test_lead_time_oracle.py
    ├── test_mcp_server.py
    └── test_adversarial_benchmark.py  # Mandatory 12-Case Adversarial Benchmark Suite
```

---

## 2. Sequential Task Breakdown

Each task will be implemented, unit-tested, and verified before moving to the next.

### Task 1: Project Scaffolding, Core Config & Procurement Knowledge Model (Layer 2)
- **Goal:** Establish the Python package, configuration, SQLite relational schema, and Pydantic domain models.
- **Deliverables:**
  - `pyproject.toml`, `.env.example`, `src/bidguard/core/{config,exceptions,hashing}.py`.
  - `src/bidguard/knowledge/schema.sql` with tables for `tenders`, `documents`, `doc_pages`, `requirements`, `scope_items`, `vendors`, `vendor_responses`, `evidence`, `cost_adjustments`, `gate_decisions`, `evaluations`, and `audit_events` (all joined via stable IDs and foreign keys).
  - `src/bidguard/knowledge/models.py` defining:
    - **9-State Scope Ontology:** `INCLUDED`, `CONDITIONAL`, `EXCLUDED`, `NOT_ADDRESSED`, `ALLOWANCE`, `ALTERNATE`, `OWNER_RESPONSIBILITY`, `UNPRICED`, `CONFLICTING`.
    - **5-Tier Requirement Materiality:** `CRITICAL_SAFETY_STATUTORY`, `STRUCTURAL_ESSENTIAL`, `PERFORMANCE`, `DOCUMENTATION`, `COSMETIC_PREFERENCE`.
    - **NLI Labels:** `SUPPORTED`, `CONTRADICTED`, `NOT_ESTABLISHED`.
  - `src/bidguard/knowledge/store.py` implementing CRUD & query methods.
- **Verification:** `pytest tests/test_knowledge.py` passes (schema creation, foreign key integrity, model serialization).

### Task 2: Document Intake, Revision Detection & Quality Gate (Layer 1)
- **Goal:** Parse tender specs, addenda, and vendor bid PDFs with immutable provenance, table context binding, and per-page quality gating.
- **Deliverables:**
  - `src/bidguard/intake/quality_gate.py`: Computes per-page quality metrics (text density, OCR/garbled ratio, broken tables, reading-order anomalies, missing page numbers) and flags risky pages as `VISUAL_REVIEW_REQUIRED`.
  - `src/bidguard/intake/revision.py`: Detects `Rev A/B`, `Addendum #`, `Corrigendum #`, and issue dates; marks superseded clauses so they are never silently mixed.
  - `src/bidguard/intake/table_binder.py`: Extracts tables preserving `(row_header, column_header, cell_value, unit)` tuples.
  - `src/bidguard/intake/parser.py`: `pdfplumber`-based parser (with optional `docling` integration) producing SHA-256 versioned document records and chunks with `page`, `char_start`, `char_end`, and optional `bbox`.
- **Verification:** `pytest tests/test_intake.py` passes on generated multi-page PDFs (including tables, addenda, and low-quality/scanned pages).

### Task 3: 2-Stage NLI Evidence Verifier & Prompt-Injection Isolation (Layer 4)
- **Goal:** Replace keyword overlap with hybrid retrieval + 3-way entailment verification, deduplication, calibration, and untrusted-document isolation.
- **Deliverables:**
  - `src/bidguard/verification/prompt_guard.py`: Wraps untrusted PDF text in strict data-delimiters, detects/neutralizes prompt injection patterns, and enforces single-vendor context isolation.
  - `src/bidguard/verification/retriever.py`: Stage 1 hybrid retriever combining BM25 + TF-IDF/cosine similarity (with optional dense embeddings), returning top-k passages with exact `page`, `char_start`, `char_end`, `bbox`.
  - `src/bidguard/verification/nli.py`: Stage 2 3-way NLI classifier (`SUPPORTED`, `CONTRADICTED`, `NOT_ESTABLISHED`) with a deterministic/heuristic-NLI engine (handling negation, exceptions, conditions, responsibility transfer, conflicts) plus optional Gemini/OpenAI LLM refinement when API keys are configured.
  - `src/bidguard/verification/verifier.py`: Deduplicates boilerplate by `(normalized_text_hash, scope_item_id)`, calibrates confidence, and escalates `CRITICAL_SAFETY_STATUTORY` or `CONFLICTING` items regardless of confidence.
- **Verification:** `pytest tests/test_verification.py` passes (negation, exceptions, deduplication, conflict detection, prompt-injection isolation).

### Task 4: BidLeveler Agent & Cost Normalization Engine (Layer 3 & 4)
- **Goal:** Evaluate every bidder's commercial scope onto the 9-state ontology and compute transparent `Evaluated / Normalised Cost`.
- **Deliverables:**
  - `src/bidguard/agents/bid_leveler.py`:
    - Runs across **every** bidder.
    - Maps commercial line items, cover-letter qualifications, and footnotes onto the tender's scope register.
    - **Cost Normalizer:** Separates `Base Bid` (INR/USD), `Known Scope Adjustments` (computed from configurable tender rate cards, e.g., freight by distance/tonnage, commissioning man-days x rate, factory testing fees), and `Uncertain Risk Exposure` (min / expected / max range for `CONDITIONAL`, `ALLOWANCE`, `CONFLICTING`).
    - Applies explicit, tender-configured tax/freight rules (e.g., GST %, Ex-Works vs DDP) — never LLM-guessed.
- **Verification:** `pytest tests/test_bid_leveler.py` passes (all 9 scope states, INR/USD normalization, explicit assumption breakdown).

### Task 5: SpecGuard Agent & Requirement Decision Matrix (Layer 3)
- **Goal:** Evaluate every bidder technically against the 5-tier requirement register and produce an explainable Requirement Decision Matrix.
- **Deliverables:**
  - `src/bidguard/agents/spec_guard.py`:
    - Runs on **every** bidder (never skipped for non-low bidders).
    - Evaluates requirements by materiality (`CRITICAL_SAFETY_STATUTORY`, `STRUCTURAL_ESSENTIAL`, `PERFORMANCE`, `DOCUMENTATION`, `COSMETIC_PREFERENCE`).
    - Performs numerical tolerance comparisons for `PERFORMANCE` specs (value, unit, min/max tolerance).
    - Outputs `PASS_GATES`, `CONDITIONAL`, or `FAIL_GATES` with exact triggering rules and supporting `evidence_id`s.
- **Verification:** `pytest tests/test_spec_guard.py` passes (critical safety gate failure, performance tolerance pass/fail, alternate technical review).

### Task 6: Decision Engine (Gates, MCDA, Sensitivity) & Audit Logger (Layer 5 & 6)
- **Goal:** Enforce mandatory gates before ranking, run weighted MCDA on gate-passing bidders, compute sensitivity analysis, and log an immutable audit trail.
- **Deliverables:**
  - `src/bidguard/decision/gates.py`: Enforces technical, safety, and mandatory corporate gates; logs exact exclusion evidence; supports recorded human overrides.
  - `src/bidguard/decision/mcda.py`: Weighted scoring (default 35% Evaluated Cost / 30% Technical Compliance / 15% Delivery Reliability / 15% Supplier Capability / 5% Warranty & After-Sales) for gate-passing bidders only.
  - `src/bidguard/decision/sensitivity.py`: Tests +/-10% cost assumption shifts and alternative weightings to report whether the #1 ranked bidder changes.
  - `src/bidguard/decision/audit.py`: Records `tender_id`, `doc_hashes`, `parser_version`, `model_names`, `prompt_rule_version`, `retrieved_evidence_ids`, `cost_assumptions`, `gate_decisions`, and `human_overrides`; exports JSON & Markdown/HTML audit reports.
- **Verification:** `pytest tests/test_decision_engine.py` passes (low-price gate-failing bidder cannot win; sensitivity flips detected; audit trail complete).

### Task 7: VendorScore Agent (Layer 3)
- **Goal:** Assess gate-passing (or all) suppliers across 7 dimensions with strict Fact vs. Interpretation separation and `NOT_VERIFIED` handling.
- **Deliverables:**
  - `src/bidguard/agents/vendor_score.py`:
    - 7 dimensions: Corporate Verification, Financial Capability, Technical Capability, Past Performance, Execution Capacity, Legal/Compliance Exposure, Safety & After-Sales Support.
    - Stores verified facts with query date, parameters, and source URL/record.
    - Marks unreachable/unmatched MCA/GSTIN/litigation records as `NOT_VERIFIED` (never penalized as negative performance; never auto-disqualifies on raw litigation counts).
- **Verification:** `pytest tests/test_vendor_score.py` passes (verified vs `NOT_VERIFIED` handling, fact/interpretation split).

### Task 8: LeadTimeOracle Agent & Time-Split Validation Harness (Layer 3)
- **Goal:** Predict P10/P50/P90 delivery dates and schedule buffers, with honest validation metrics and `INDUSTRY_PRIOR_ESTIMATE` labeling when historical data is absent.
- **Deliverables:**
  - `src/bidguard/agents/lead_time_oracle.py`:
    - Structured delivery schema (`po_date`, `promised_date`, `dispatch_date`, `actual_delivery_date`, `equipment_category`, `quantity`, `origin`, `destination`, `vendor`, `partial_shipment_flag`).
    - Time-based train/test split validator computing MAE, Pinball/Quantile Loss, and empirical P10–P90 coverage.
    - Explicitly tags outputs as `CALIBRATED_HISTORICAL_MODEL` vs `INDUSTRY_PRIOR_ESTIMATE` (with cited sources) depending on category data availability.
- **Verification:** `pytest tests/test_lead_time_oracle.py` passes (time-split leak-free validation, coverage metrics, prior tagging).

### Task 9: End-to-End Pipeline & FastMCP Server (Amber Integration)
- **Goal:** Wire Layers 1–5 into a unified pipeline and expose all 6 tools via FastMCP (Streamable HTTP + stdio).
- **Deliverables:**
  - `src/bidguard/pipeline.py`: End-to-end orchestration (`ingest_tender_package`, `evaluate_tender_package`).
  - `src/bidguard/mcp_server/server.py`: FastMCP server exposing:
    1. `ingest_tender_package`
    2. `level_bids`
    3. `check_compliance`
    4. `score_vendor`
    5. `predict_lead_time`
    6. `evaluate_tender_package`
  - Supports both `--transport streamable-http` and `--transport stdio`.
- **Verification:** `pytest tests/test_mcp_server.py` passes (all 6 tools callable end-to-end with structured JSON + citations).

### Task 10: Sample Tender Package, 12-Case Adversarial Benchmark, Evidence UI & Packaging (Layer 6)
- **Goal:** Build the interactive Human Review & Audit UI, generate realistic sample tender PDFs + historical delivery CSV, pass all 12 adversarial benchmark cases, and finalize Docker/README.
- **Deliverables:**
  - `data/sample_tender/` (PDF generator & pre-generated 11kV Switchgear spec, Addendum #1, and 3 realistic vendor bids) + `data/historical_deliveries.csv`.
  - `tests/test_adversarial_benchmark.py`: Automated verification of all **12 Mandatory Adversarial Cases** (Negation, Exceptions, Conditional, Responsibility transfer, Silence, Alternates, Conflicts, Table context, Revisions, Deduplication, Ambiguous pricing, Unverified public data).
  - `src/bidguard/ui/app.py`: Streamlit UI with side-by-side requirement vs. quoted evidence viewer, cost assumption editor, gate override controls, sensitivity chart, and exportable JSON + Audit Report.
  - `README.md` and `Dockerfile`.
- **Verification:** `12/12` adversarial benchmark cases passing, full test suite green, and UI + MCP server verified end-to-end.

---

## 3. Ready for Approval

Please review this implementation plan. Once you approve, I will begin with **Task 1** and proceed sequentially through **Task 10**, verifying each task before moving to the next.
