# BidGuard

**BidGuard** is an automated tool that helps organizations **fairly compare and fact-check vendor bids** (proposals from suppliers) when buying expensive equipment or services.

> **In technical terms:** BidGuard is a forensic procurement bid evaluation and verification engine. It ingests multi-vendor tender packages, extracts and binds tabular and textual evidence with page/character citations, runs specialized commercial/technical/vendor/delivery agents, enforces mandatory pass/fail gates before weighted ranking, and produces reproducible audit bundles.

---

## Why Procurement Teams Need Forensic Bid Verification

In capital equipment and industrial EPC tendering (such as 11kV switchgear, turbines, or plant automation packages), the lowest sticker price is rarely the lowest total evaluated cost. Bid evaluation breaks down in the fine print:

- **Apples-to-oranges pricing:** One vendor quotes ex-works excluding GST, freight, and commissioning; another bundles turnkey delivery—distorting raw price comparisons.
- **Conditional compliance ("yes, except..."):** Subtle carve-outs, negations, responsibility transfers, and silent omissions routinely slip past manual spreadsheet reviews.
- **Addendum drift:** Late-stage technical revisions supersede earlier tender clauses, turning stale checklists into award risk.
- **Unverifiable claims:** Black-box summaries without exact citations cannot survive internal audit, finance sign-off, or public procurement scrutiny.

**BidGuard treats every vendor proposal like an auditable evidence package—not a chat prompt.** Every commercial adjustment, technical compliance call, and pass/fail gate is isolated per bidder, tied to exact page and character offsets, and defended against prompt-injection and fabricated external checks (`NOT_VERIFIED` instead of guessing). Non-compliant bids are blocked at mandatory gates *before* weighted MCDA ranking and sensitivity analysis ever run.

---

## What Is BidGuard? (In Plain English)

Suppose an organization needs to buy industrial equipment (like electrical switchgear). They publish a **tender**—a rulebook listing technical requirements, commercial terms, and deadlines. Multiple **vendors** (suppliers) respond with long PDF proposals.

Comparing those proposals manually is slow and error-prone because bids often:
- Hide extra costs (taxes, shipping, installation) in fine print or footnotes.
- Use tricky wording such as *"we comply, except for..."* or simply skip a requirement.
- Include last-minute addendums that replace earlier rules.

**BidGuard** automates this review like a strict, transparent auditor:
1. **Reads** the tender rules and every vendor's proposal (PDF, CSV, TXT, Markdown).
2. **Checks** prices, technical compliance, vendor reliability, and delivery timelines.
3. **Verifies** every finding with **exact page and character citations** so a human reviewer can double-check any claim in seconds.
4. **Blocks** non-compliant bids using mandatory pass/fail gates *before* ranking the remaining vendors.
5. **Exports** a complete, reproducible audit report (JSON, Markdown, or HTML).

---

## How It Works (Step by Step)

```text
Tender & Vendor PDFs
   │
   ▼
1. Intake & Quality Gate ──▶ Reads text & tables; flags blurry/scanned pages & newer revisions
   │
   ▼
2. Knowledge Store       ──▶ Saves tenders, bids, requirements & evidence in SQLite
   │
   ▼
3. 4 Evaluation Agents   ──▶ BidLeveler (fair cost) · SpecGuard (technical rules)
   │                         VendorScoreAgent (supplier health) · LeadTimeOracle (delivery ETA)
   ▼
4. Evidence Verification ──▶ Isolates each bidder; catches contradictions & prompt-injection tricks
   │
   ▼
5. Decision Engine       ──▶ Mandatory Pass/Fail Gates ──▶ Weighted Ranking & Sensitivity Check
   │
   ▼
6. Audit, UI & MCP       ──▶ Audit Reports (JSON/MD/HTML) · Streamlit Dashboard · MCP Server
```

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
   - `scoping.py`: Keeps text about one requirement or scope item from affecting another.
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

### 1. Prerequisites

- **Python 3.11 or newer** (`requires-python = ">=3.11"` in `pyproject.toml`).
- `pip` (included with standard Python installers).
- **Optional:** Docker Desktop / Docker Engine if you prefer running BidGuard in a container.

Check your Python version from the repository root:

- **Windows (PowerShell):**
  ```powershell
  python --version
  ```
- **macOS / Linux:**
  ```bash
  python3 --version
  ```

### 2. Create and Activate a Virtual Environment

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 3. Install BidGuard and Development Dependencies

Install the package in editable mode along with its declared `dev` dependencies (`pytest>=8.0`):

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

*(Quoting `".[dev]"` works in both PowerShell and macOS/Linux shells such as `zsh`, and `python -m pip` guarantees installation into the active `.venv`.)*

### 4. Optional Environment Configuration (Offline Demo Ready)

Copy `.env.example` to `.env` only if you want to customize local settings:

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```

All external API keys (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, `DATA_GOV_IN_API_KEY`, `NEWS_API_KEY`) are **optional** and can be left unset for a complete offline demo.

| Variable | Purpose | Default |
|---|---|---|
| `BIDGUARD_DB_PATH` | SQLite knowledge store path | `bidguard.db` |
| `BIDGUARD_DEFAULT_CURRENCY` | Base evaluation currency | `INR` |
| `BIDGUARD_TAX_RATE_PCT` | Default tax rate (%) | `18.0` |
| `BIDGUARD_FREIGHT_RATE_PER_KM_TON` | Freight normalization rate | `12.0` |
| `BIDGUARD_COMMISSIONING_DAY_RATE_INR` | Daily commissioning rate (INR) | `25000.0` |
| `BIDGUARD_USD_TO_INR_RATE` | USD to INR conversion rate | `84.0` |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` | Reserved for optional LLM refinement; not used by the current pipeline (also `BIDGUARD_*`) | unset |
| `DATA_GOV_IN_API_KEY` / `NEWS_API_KEY` | Optional public registry/news keys (also `BIDGUARD_*`) | unset |

---

## Running Tests & Benchmarks

Run the full test suite from the activated virtual environment using `python -m pytest` (ensures `.venv` is used rather than a global `pytest` on `PATH`):

```powershell
python -m pytest -v
```

Run the **12-case adversarial benchmark** (`tests/test_adversarial_benchmark.py`), which validates negation, exceptions, conditionals, responsibility transfer, silence, alternates, conflicts, table context, revisions, deduplication, ambiguous pricing, and unverified public data:

```powershell
python -m pytest tests/test_adversarial_benchmark.py -v
```

Other test files worth knowing:

- `tests/test_system_end_to_end.py`: sample PDFs, Streamlit UI, and real MCP clients over `stdio` and HTTP.
- `tests/test_bug_hunt.py`: regression tests for bid wording, prices, revisions, saved databases, and citations.

---

## Running the Streamlit UI

Start the interactive forensic review workspace from the activated virtual environment:

```powershell
python -m streamlit run src/bidguard/ui/app.py
```

1. Open **`http://localhost:8501`** in your browser (Streamlit usually opens it automatically).
2. In the left sidebar under **1. Tender Package Source**, **Sample Tender (data/sample_tender/)** is selected by default and loads the bundled sample tender PDFs along with `data/historical_deliveries.csv`.
3. Click **Run / Re-evaluate Pipeline** in the sidebar to run the evaluation, inspect page-quality warnings and citations, test `HumanOverrideRecord` gate overrides, or download JSON / Markdown / HTML audit reports.
4. To stop the app, press **`Ctrl+C`** in the terminal where Streamlit is running.

---

## Running the MCP Server

The MCP server (`src/bidguard/mcp_server/server.py`) supports two transports:

- **`stdio` (default — for MCP clients):**
  ```powershell
  python -m bidguard.mcp_server.server --transport stdio
  ```
  `stdio` communicates over standard input/output for integration with an MCP client (such as an IDE or agent host). It does **not** open a browser or bind a network port.

- **Streamable HTTP (local HTTP endpoint):**
  ```powershell
  python -m bidguard.mcp_server.server --transport streamable-http --host 127.0.0.1 --port 8000
  ```
  Connect MCP HTTP clients to **`http://127.0.0.1:8000/mcp`**. Press **`Ctrl+C`** in the terminal to stop the server.

  > **Note:** Opening `http://127.0.0.1:8000/mcp` directly in a web browser returns `400 Bad Request: Missing session ID` because it is a Streamable HTTP MCP protocol endpoint, not a web UI. To verify it from another PowerShell terminal while the server is running:
  > ```powershell
  > @'
  > import asyncio
  > from fastmcp import Client
  >
  > async def main():
  >     async with Client("http://127.0.0.1:8000/mcp") as c:
  >         print([t.name for t in await c.list_tools()])
  >
  > asyncio.run(main())
  > '@ | python -
  > ```

CLI flags:
- `--transport`: `stdio` (default) or `streamable-http`
- `--host`: Bind host for `streamable-http` (default: `127.0.0.1`)
- `--port`: Bind port for `streamable-http` (default: `8000`)

### Separate Terminals Overview

If you run multiple services at the same time (activate `.venv` in each terminal first):

- **Terminal 1 (foreground server):** `python -m streamlit run src/bidguard/ui/app.py` — keep running while using `http://localhost:8501`.
- **Terminal 2 (foreground server):** `python -m bidguard.mcp_server.server --transport streamable-http --host 127.0.0.1 --port 8000` — keep running while HTTP MCP clients connect to `http://127.0.0.1:8000/mcp`.
- **Terminal 3 (one-off commands):** Run the `fastmcp.Client` verification script, `python -m pytest -v`, or `docker build -t bidguard .`.
- **`--transport stdio`:** Does not need a dedicated terminal for normal use; your MCP host/IDE spawns it automatically.

---

## Sample Tender Data

Fictional sample procurement data is provided under `data/`:

- `data/sample_tender/`: Fictional 11kV Metal-Clad Switchgear tender specification, Addendum #1 (for revision/supersession testing), and three fictional bidder response PDFs.
- `data/historical_deliveries.csv`: Fictional PO-to-actual delivery records used by `LeadTimeOracle` for training and validation.

> **Note:** All sample vendors, tender documents, and delivery records in `data/` are fictional and for demonstration and testing only. Scanned or image-only PDF pages are flagged for human visual review (`VISUAL_REVIEW_REQUIRED`) rather than automatically OCR'd.

---

## Docker (Optional)

Ensure Docker Engine / Docker Desktop is running, then build the image from the repository root (note the trailing `.` for the build context, and `data/` must be present):

```powershell
docker build -t bidguard .
```

- **Run the Streamlit UI** (default `CMD`; exposes port `8501` at `http://localhost:8501`):
  ```bash
  docker run --rm -p 8501:8501 bidguard
  ```
- **Run the FastMCP server over Streamable HTTP** (exposes port `8000` at `http://127.0.0.1:8000/mcp`):
  ```bash
  docker run --rm -p 8000:8000 bidguard python -m bidguard.mcp_server.server --transport streamable-http --host 0.0.0.0 --port 8000
  ```
- **Run the FastMCP server over `stdio`** (no network port; communicates via stdin/stdout):
  ```bash
  docker run --rm -i bidguard python -m bidguard.mcp_server.server --transport stdio
  ```

---

## Troubleshooting

- **Missing or wrong Python version:** Verify `python --version` (or `python3 --version` on macOS/Linux) reports **3.11+**. On Windows, if multiple Python versions are installed, create the environment with `py -3.11 -m venv .venv`.
- **PowerShell activation blocked:** If `.\.venv\Scripts\Activate.ps1` fails with an execution policy error, run:
  ```powershell
  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
  ```
  Then retry `.\.venv\Scripts\Activate.ps1`.
- **Installation failures:** Make sure your virtual environment is activated, upgrade `pip` (`python -m pip install --upgrade pip`), and quote the extras target (`python -m pip install -e ".[dev]"`).
- **`ModuleNotFoundError` when running `pytest`:** If `pytest` is not installed inside `.venv`, PowerShell may fall back to a global `pytest` on `PATH`. Run `python -m pytest -v` (or `.\.venv\Scripts\python.exe -m pytest -v`), or install `dev` extras with `python -m pip install -e ".[dev]"`.
- **Busy ports (`8501` or `8000`):** Stop the conflicting process or specify another port:
  - Streamlit: `python -m streamlit run src/bidguard/ui/app.py --server.port 8502`
  - MCP Streamable HTTP: `python -m bidguard.mcp_server.server --transport streamable-http --port 8001`
- **Docker Engine not running:** Start Docker Desktop (Windows/macOS) or the `docker` daemon (Linux) before running `docker build` or `docker run`.
- **`DLL load failed` when starting the UI (Windows):** If an Application Control policy blocks the newest pandas, run `pip install pandas==2.2.3`.
- **Databases from earlier versions:** Back up first; they are upgraded automatically when opened. A vendor that bid on several tenders may show a price of 0 for the later ones (it was never saved), so enter it again. Re-ingesting an old bid adds a second copy.
- **Missing external registry data (`NOT_VERIFIED`):** When `DATA_GOV_IN_API_KEY` or `NEWS_API_KEY` are unset or unreachable offline, `VendorScoreAgent` / `VendorRegistryConnector` intentionally returns `NOT_VERIFIED` instead of fabricating external checks.

---

## Limitations & Verification Status

- **No fabricated external verification:** When live external registry or news APIs are unconfigured or unreachable, `VendorScoreAgent` / `VendorRegistryConnector` returns `NOT_VERIFIED` rather than inventing external checks.
- **No automatic OCR for scanned PDFs:** Image-only or garbled PDF pages are flagged with `SCANNED_IMAGE_ONLY` / `GARBLED_OCR_TEXT` and `VISUAL_REVIEW_REQUIRED` for human inspection rather than silently OCR'd.
- **Local deterministic verification:** NLI stance classification and compliance extraction run locally using deterministic rules and hybrid BM25/TF-IDF retrieval; ambiguous or conflicting clauses escalate for human review.
- **Fictional sample data:** All tenders, vendors, and delivery records in `data/` are synthetic and for demonstration and testing only.
- **Unmentioned scope is priced:** If a bidder does not address a scope item, the tender's configured rate is added to its evaluated cost. Confirm such items with the bidder before award.
- **Delivery needs a scoring rule:** Without a configured `delivery_scoring_rule`, delivery scores zero for every bidder and the ranking is reported as unreliable.
- **Wording rules are not exhaustive:** Unusual bid wording can be misread; a person should confirm important decisions.
- **Verification status:** The full test suite (`pytest`) passed **146 tests** on Windows with Python 3.12 and pandas 2.2.3, including the 12-case adversarial benchmark, automated Streamlit UI tests, and real MCP clients. The Streamlit server was also started and responded. Docker and live registry/news lookups have not been verified.
