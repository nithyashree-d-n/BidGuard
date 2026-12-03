# BidGuard

**BidGuard** is a forensic procurement bid evaluation and verification engine. It ingests multi-vendor tender packages, extracts and binds tabular and textual evidence with page/character citations, runs specialized commercial/technical/vendor/delivery agents, enforces mandatory pass/fail gates before weighted ranking, and produces reproducible audit bundles.

---

## Architecture Overview

BidGuard is organized into six layers:

1. **Intake & Quality Gate (`src/bidguard/intake/`)**
   - `parser.py`: `DocumentIntakeParser` extracts text and page metadata from `.pdf` (via `pdfplumber` with a pure-Python PDF fallback), `.txt`, `.md`, and `.csv` files.
   - `quality_gate.py`: Flags garbled OCR, scanned/image-only pages, and low-extractability pages (`VISUAL_REVIEW_REQUIRED`).
   - `revision.py`: Detects addenda/revisions and marks superseded document versions.
   - `table_binder.py`: Binds table cell values to their row and column headers.

2. **Knowledge Store (`src/bidguard/knowledge/`)**
   - `store.py`, `models.py`, `schema.sql`: SQLite-backed persistence (`KnowledgeStore`) for tenders, vendors, document versions, pages, requirements, scope items, evidence, and audit events.

3. **Layer 3 — Specialized Evaluation Agents (`src/bidguard/agents/`)**
   - `BidLeveler` (`bid_leveler.py`): Normalizes commercial bids (currency conversion, taxes, freight, commissioning), identifies scope gaps and ambiguous pricing, and computes min/expected/max cost exposure.
   - `SpecGuard` (`spec_guard.py`): Evaluates technical requirements with explicit handling for negations, exceptions, conditionals, alternates, responsibility transfers, conflicts, and silence (`NOT_ESTABLISHED`).
   - `VendorScoreAgent` (`vendor_score.py`): Performs 7-dimension supplier assessment separating verified facts from interpretations, returning `NOT_VERIFIED` when live public registry/news data is unavailable.
   - `LeadTimeOracle` (`lead_time_oracle.py`): Forecasts delivery schedules using historical PO-to-actual delivery records (`data/historical_deliveries.csv`) with prior-based fallback.

4. **Layer 4 — Evidence Verification (`src/bidguard/verification/`)**
   - `retriever.py`: Bidder-isolated `HybridRetriever` (BM25 + TF-IDF).
   - `nli.py`: `NLIClassifier` for stance/entailment classification.
   - `verifier.py`: `EvidenceVerifier` for clause deduplication, conflict detection, and human-review escalation.
   - `prompt_guard.py`: Prompt-injection detection and strict bidder isolation checks.

5. **Layer 5 — Decision Engine (`src/bidguard/decision/`)**
   - `gates.py`: Mandatory `GateEvaluator` executed **before** any ranking; supports documented `HumanOverrideRecord` overrides.
   - `mcda.py`: `MCDAScorer` for weighted Multi-Criteria Decision Analysis (`cost`, `technical`, `delivery`, `vendor`, `warranty`).
   - `sensitivity.py`: `SensitivityAnalyzer` for weight-perturbation and cost-shift stability checks.

6. **Layer 6 — Audit, UI & MCP Server**
   - `src/bidguard/decision/audit.py`: Builds `DecisionAuditBundle` records and exports JSON, Markdown, and HTML audit reports (`export_json`, `export_markdown`, `export_html`).
   - `src/bidguard/pipeline.py`: End-to-end `BidGuardPipeline` (`ingest_tender_package`, `evaluate_tender_package`).
   - `src/bidguard/ui/app.py`: Streamlit forensic review workspace.
   - `src/bidguard/mcp_server/server.py`: FastMCP server (with JSON-RPC 2.0 fallback) exposing 6 tools: `ingest_tender_package`, `level_bids`, `check_compliance`, `score_vendor`, `predict_lead_time`, and `evaluate_tender_package`.

---

## Local Setup

Requires **Python 3.11+**.

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

Install the package with development dependencies:

```bash
pip install -e .[dev]
```

### Optional Environment Configuration

Copy `.env.example` to `.env` if you want to customize settings:

```bash
cp .env.example .env
```

All external API keys are **optional**; BidGuard runs fully offline without them:

| Variable | Purpose | Default |
|---|---|---|
| `BIDGUARD_DB_PATH` | SQLite knowledge store path | `bidguard.db` |
| `BIDGUARD_DEFAULT_CURRENCY` | Base evaluation currency | `INR` |
| `BIDGUARD_TAX_RATE_PCT` | Default tax rate (%) | `18.0` |
| `BIDGUARD_FREIGHT_RATE_PER_KM_TON` | Freight normalization rate | `12.0` |
| `BIDGUARD_COMMISSIONING_DAY_RATE_INR` | Daily commissioning rate (INR) | `25000.0` |
| `BIDGUARD_USD_TO_INR_RATE` | USD to INR conversion rate | `84.0` |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` | Optional LLM API keys (also `BIDGUARD_*`) | unset |
| `DATA_GOV_IN_API_KEY` / `NEWS_API_KEY` | Optional public registry/news keys (also `BIDGUARD_*`) | unset |

---

## Running Tests & Benchmarks

Run the full test suite:

```bash
pytest
```

Run the **12-case adversarial benchmark** (`tests/test_adversarial_benchmark.py`), which validates negation, exceptions, conditionals, responsibility transfer, silence, alternates, conflicts, table context, revisions, deduplication, ambiguous pricing, and unverified public data:

```bash
pytest tests/test_adversarial_benchmark.py -v
```

---

## Running the Streamlit UI

Launch the interactive forensic review workspace (default port `8501`):

```bash
streamlit run src/bidguard/ui/app.py
```

The UI supports loading the built-in sample tender package (`data/sample_tender/` + `data/historical_deliveries.csv`) or uploading custom tender and bidder files, inspecting page-quality warnings and revisions, reviewing source-grounded citations, adjusting commercial assumptions (`BidGuardSettings`), applying `HumanOverrideRecord` gate overrides, viewing sensitivity results, and downloading JSON / Markdown / HTML audit reports.

---

## Running the FastMCP Server

The MCP server (`src/bidguard/mcp_server/server.py`) supports both `stdio` and `streamable-http` transports:

- **stdio (default):**
  ```bash
  python -m bidguard.mcp_server.server --transport stdio
  ```

- **Streamable HTTP (default `127.0.0.1:8000`):**
  ```bash
  python -m bidguard.mcp_server.server --transport streamable-http --host 127.0.0.1 --port 8000
  ```

CLI flags:
- `--transport`: `stdio` (default) or `streamable-http`
- `--host`: Bind host for `streamable-http` (default: `127.0.0.1`)
- `--port`: Bind port for `streamable-http` (default: `8000`)

---

## Sample Tender Data

Fictional sample procurement data is provided under `data/`:

- `data/sample_tender/`: Fictional 11kV Metal-Clad Switchgear tender specification, Addendum #1 (for revision/supersession testing), and three fictional bidder response PDFs.
- `data/historical_deliveries.csv`: Fictional PO-to-actual delivery records used by `LeadTimeOracle` for training and validation.

---

## Docker

Build the container image (requires `data/` to be present in the build context):

```bash
docker build -t bidguard .
```

Run the **Streamlit UI** (default `CMD`, exposed on port `8501`):

```bash
docker run --rm -p 8501:8501 bidguard
```

Run the **FastMCP server over Streamable HTTP** (exposed on port `8000`):

```bash
docker run --rm -p 8000:8000 bidguard python -m bidguard.mcp_server.server --transport streamable-http --host 0.0.0.0 --port 8000
```

Run the **FastMCP server over stdio**:

```bash
docker run --rm -i bidguard python -m bidguard.mcp_server.server --transport stdio
```

---

## Limitations

- **No fabricated external verification:** When live external registry or news APIs are unconfigured or unreachable, `VendorScoreAgent` / `VendorRegistryConnector` returns `NOT_VERIFIED` rather than inventing external checks.
- **No automatic OCR for scanned PDFs:** Image-only or garbled PDF pages are flagged with `SCANNED_IMAGE_ONLY` / `GARBLED_OCR_TEXT` and `VISUAL_REVIEW_REQUIRED` for human inspection rather than silently OCR'd.
- **Local deterministic verification:** NLI stance classification and compliance extraction run locally using deterministic rules and hybrid BM25/TF-IDF retrieval; ambiguous or conflicting clauses escalate for human review.
- **Fictional sample data:** All tenders, vendors, and delivery records in `data/` are synthetic and for demonstration and testing only.
