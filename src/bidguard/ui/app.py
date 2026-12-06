"""BidGuard Streamlit Procurement Review Workspace.

Provides a calm, evidence-grounded review UI over BidGuardPipeline without
duplicating evaluation, scoring, gate, or leveling logic.
"""

from __future__ import annotations

import html
import json
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from bidguard.agents.lead_time_oracle import (
    DeliveryRecord,
    PredictionSourceLabel,
    load_delivery_records_from_csv,
)
from bidguard.agents.vendor_score import VerificationStatus
from bidguard.core.config import BidGuardSettings
from bidguard.decision.audit import export_html, export_json, export_markdown
from bidguard.decision.models import HumanOverrideRecord
from bidguard.knowledge.models import (
    GateVerdict,
    MaterialityTier,
    NLILabel,
    Requirement,
    ScopeItem,
    Tender,
    Vendor,
)
from bidguard.knowledge.store import KnowledgeStore
from bidguard.pipeline import (
    BidGuardPipeline,
    Citation,
    EvaluateTenderResult,
    IngestTenderResult,
    PackageDocumentInput,
)

_WORKSPACE_CSS = """
<style>
:root {
  --bg-canvas: #F6F4EF;
  --bg-surface: #FCFBF8;
  --bg-muted: #ECE8DF;
  --ink-primary: #1B2228;
  --ink-secondary: #4D5761;
  --border-subtle: #D8D2C7;
  --focus-ring: #1D4ED8;
}

html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--bg-canvas);
  color: var(--ink-primary);
  font-family: "IBM Plex Sans", "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}

[data-testid="stSidebar"] {
  background-color: var(--bg-surface);
  border-right: 1px solid var(--border-subtle);
}

code, pre, .bg-mono {
  font-family: "IBM Plex Mono", "JetBrains Mono", Consolas, monospace;
}

.bg-card {
  background-color: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  padding: 0.9rem 1rem;
  margin-bottom: 0.75rem;
}

.bg-divider {
  border: 0;
  border-top: 1px solid var(--border-subtle);
  margin: 0.85rem 0;
}

.bg-quote {
  background-color: var(--bg-muted);
  border-left: 3px solid #6E7781;
  padding: 0.65rem 0.85rem;
  border-radius: 0 4px 4px 0;
  font-family: "IBM Plex Mono", "JetBrains Mono", Consolas, monospace;
  font-size: 0.86rem;
  line-height: 1.45;
  white-space: pre-wrap;
  word-break: break-word;
}

.bg-badge {
  display: inline-block;
  padding: 0.14rem 0.48rem;
  border-radius: 4px;
  font-family: "IBM Plex Mono", "JetBrains Mono", Consolas, monospace;
  font-size: 0.76rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  border: 1px solid transparent;
  vertical-align: middle;
}

.bg-badge-pass {
  background-color: #EAF5EE;
  color: #1B5E3A;
  border-color: #B7DFC5;
}

.bg-badge-warn {
  background-color: #FDF3E1;
  color: #7A4900;
  border-color: #EBD09B;
}

.bg-badge-fail {
  background-color: #FBEAEA;
  color: #8F2223;
  border-color: #E7B8B8;
}

.bg-badge-neutral {
  background-color: #EDF0F3;
  color: #35414D;
  border-color: #CBD3DC;
}

.bg-badge-override {
  background-color: #EEF2FF;
  color: #1E3A8A;
  border-color: #C7D2FE;
}

.bg-meta-line {
  color: var(--ink-secondary);
  font-size: 0.85rem;
}

.bg-grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.75rem;
}

@media (max-width: 768px) {
  .bg-grid-2 {
    grid-template-columns: 1fr;
  }
}

button:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
[tabindex]:focus-visible {
  outline: 2px solid var(--focus-ring) !important;
  outline-offset: 2px !important;
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
    scroll-behavior: auto !important;
  }
}
</style>
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _badge(label: str, tone: str = "neutral", prefix: str = "") -> str:
    tone_cls = {
        "pass": "bg-badge-pass",
        "warn": "bg-badge-warn",
        "fail": "bg-badge-fail",
        "neutral": "bg-badge-neutral",
        "override": "bg-badge-override",
    }.get(tone, "bg-badge-neutral")
    text = f"{prefix} {label}".strip() if prefix else label
    return f'<span class="bg-badge {tone_cls}">{_esc(text)}</span>'


def _verdict_badge(verdict: GateVerdict | str) -> str:
    val = verdict.value if isinstance(verdict, GateVerdict) else str(verdict)
    if val == GateVerdict.PASS_GATES.value:
        return _badge("PASS_GATES", "pass", "[PASS]")
    if val == GateVerdict.CONDITIONAL.value:
        return _badge("CONDITIONAL", "warn", "[COND]")
    return _badge("FAIL_GATES", "fail", "[FAIL]")


def _nli_badge(label: NLILabel | str) -> str:
    val = label.value if isinstance(label, NLILabel) else str(label)
    if val == NLILabel.SUPPORTED.value:
        return _badge("SUPPORTED", "pass", "[OK]")
    if val == NLILabel.CONTRADICTED.value:
        return _badge("CONTRADICTED", "fail", "[!]")
    return _badge("NOT_ESTABLISHED", "neutral", "[?]")


def _verification_badge(status: VerificationStatus | str) -> str:
    val = status.value if isinstance(status, VerificationStatus) else str(status)
    if val == VerificationStatus.VERIFIED.value:
        return _badge("VERIFIED", "pass", "[FACT]")
    if val == VerificationStatus.AMBIGUOUS.value:
        return _badge("AMBIGUOUS", "warn", "[AMBIG]")
    return _badge("NOT VERIFIED", "neutral", "[N/V]")


def _prediction_badge(label: PredictionSourceLabel | str) -> str:
    val = label.value if isinstance(label, PredictionSourceLabel) else str(label)
    if val == PredictionSourceLabel.CALIBRATED_HISTORICAL_MODEL.value:
        return _badge("CALIBRATED HISTORICAL MODEL", "pass", "[MODEL]")
    return _badge("INDUSTRY PRIOR ESTIMATE", "warn", "[PRIOR]")


def _fmt_money(amount: float | None, currency: str = "INR") -> str:
    if amount is None:
        return "UNRELIABLE / N/A"
    return f"{currency} {amount:,.2f}"


def _default_11kv_entities(
    vendor_files: list[tuple[str, Path]] | None = None,
) -> tuple[Tender, list[Vendor], list[Requirement], list[ScopeItem]]:
    """Build baseline 11kV switchgear tender entities when no manifest JSON is provided."""
    tender_id = "T-11KV-SAMPLE-001"
    tender = Tender(
        tender_id=tender_id,
        title="11kV Metal-Clad Vacuum Switchgear Package (Sample Tender)",
        currency="INR",
        target_delivery_date="2026-10-15",
        tax_config={"tax_rate_pct": 18.0, "apply_tax": True},
        rate_card={
            "delivery_term": "DDP",
            "apply_freight": False,
            "freight_rate_per_km_ton": 12.0,
            "commissioning_day_rate_inr": 25000.0,
            "usd_to_inr_rate": 84.0,
        },
    )

    vendors: list[Vendor] = []
    if vendor_files:
        for idx, (vendor_id, path) in enumerate(vendor_files, start=1):
            stem = path.stem.replace("bid_", "").replace("_", " ").title()
            vendors.append(
                Vendor(
                    vendor_id=vendor_id,
                    tender_id=tender_id,
                    name=stem or f"Bidder {idx}",
                    base_bid_amount=0.0,
                    currency="INR",
                )
            )
    else:
        vendors = [
            Vendor(
                vendor_id="V-APEX",
                tender_id=tender_id,
                name="Apex Switchgear Ltd (Fictional)",
                gstin="27AABCA1001F1Z5",
                base_bid_amount=4_500_000.0,
                currency="INR",
            ),
            Vendor(
                vendor_id="V-BHARAT",
                tender_id=tender_id,
                name="Bharat Switchgear Pvt Ltd (Fictional)",
                gstin="27AABCB2002F1Z2",
                base_bid_amount=4_250_000.0,
                currency="INR",
            ),
            Vendor(
                vendor_id="V-CREST",
                tender_id=tender_id,
                name="Crest Power Systems (Fictional)",
                gstin="27AABCC3003F1Z9",
                base_bid_amount=3_950_000.0,
                currency="INR",
            ),
        ]

    requirements = [
        Requirement(
            requirement_id="REQ-11KV-01",
            tender_id=tender_id,
            code="REQ-IEC-62271",
            title="IEC 62271-200 Type Test & 31.5 kA Short-Circuit Rating",
            description="11kV metal-clad switchgear shall be type tested per IEC 62271-200 for 31.5 kA for 3 seconds.",
            category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
            is_hard_gate=True,
            numeric_target=31.5,
            numeric_unit="kA",
            min_val=31.5,
        ),
        Requirement(
            requirement_id="REQ-11KV-02",
            tender_id=tender_id,
            code="REQ-IAC-AFLR",
            title="Internal Arc Classification IAC AFLR 31.5 kA 1s",
            description="Switchgear panels shall comply with IAC AFLR 31.5 kA for 1 second.",
            category_tier=MaterialityTier.CRITICAL_SAFETY_STATUTORY,
            is_hard_gate=True,
        ),
        Requirement(
            requirement_id="REQ-11KV-03",
            tender_id=tender_id,
            code="REQ-IP4X",
            title="Enclosure Ingress Protection IP4X",
            description="Main enclosure ingress protection shall be minimum IP4X.",
            category_tier=MaterialityTier.STRUCTURAL_ESSENTIAL,
            is_hard_gate=False,
        ),
        Requirement(
            requirement_id="REQ-11KV-04",
            tender_id=tender_id,
            code="REQ-BUSBAR-CU",
            title="Electrolytic Copper Busbar 1250A",
            description="Main busbar shall be electrolytic grade copper rated 1250A.",
            category_tier=MaterialityTier.PERFORMANCE,
            is_hard_gate=False,
            numeric_target=1250.0,
            numeric_unit="A",
            min_val=1250.0,
        ),
        Requirement(
            requirement_id="REQ-11KV-05",
            tender_id=tender_id,
            code="REQ-DOCS-GA",
            title="GA Drawings & Type Test Reports Submission",
            description="Submit General Arrangement drawings and CPRI/ERDA type test certificates.",
            category_tier=MaterialityTier.DOCUMENTATION,
            is_hard_gate=False,
        ),
    ]

    scope_items = [
        ScopeItem(
            scope_item_id="SC-11KV-01",
            tender_id=tender_id,
            code="SC-PANELS",
            description="11kV VCB Metal-Clad Switchgear Panels (Supply)",
            unit="LOT",
            estimated_qty=1.0,
            default_rate=3_800_000.0,
        ),
        ScopeItem(
            scope_item_id="SC-11KV-02",
            tender_id=tender_id,
            code="SC-FAT",
            description="Factory Acceptance Testing (FAT)",
            unit="LOT",
            estimated_qty=1.0,
            default_rate=150_000.0,
        ),
        ScopeItem(
            scope_item_id="SC-11KV-03",
            tender_id=tender_id,
            code="SC-COMM",
            description="Site Erection, Testing and Commissioning",
            unit="LOT",
            estimated_qty=1.0,
            default_rate=250_000.0,
        ),
        ScopeItem(
            scope_item_id="SC-11KV-04",
            tender_id=tender_id,
            code="SC-SPARES",
            description="Mandatory 2-Year Operational Spares",
            unit="LOT",
            estimated_qty=1.0,
            default_rate=180_000.0,
        ),
    ]
    return tender, vendors, requirements, scope_items


def _infer_vendor_id(path: Path, index: int) -> str:
    stem = path.stem.lower()
    if "apex" in stem or "vendor_a" in stem:
        return "V-APEX"
    if "bharat" in stem or "vendor_b" in stem:
        return "V-BHARAT"
    if "crest" in stem or "vendor_c" in stem:
        return "V-CREST"
    cleaned = re.sub(r"[^A-Z0-9]+", "-", path.stem.upper()).strip("-")
    return f"V-{cleaned[:14] or index}"


def _classify_package_files(
    paths: list[Path],
) -> tuple[list[PackageDocumentInput], list[tuple[str, Path]]]:
    package_inputs: list[PackageDocumentInput] = []
    vendor_files: list[tuple[str, Path]] = []
    for idx, p in enumerate(sorted(paths, key=lambda x: x.name.lower()), start=1):
        name_l = p.name.lower()
        if any(tok in name_l for tok in ("addendum", "corrigendum")):
            package_inputs.append(PackageDocumentInput(path=p, doc_role="tender_addendum"))
        elif any(tok in name_l for tok in ("bid", "vendor", "quote", "offer", "proposal")):
            vid = _infer_vendor_id(p, idx)
            vendor_files.append((vid, p))
            package_inputs.append(
                PackageDocumentInput(path=p, doc_role="vendor_bid", vendor_id=vid)
            )
        else:
            package_inputs.append(PackageDocumentInput(path=p, doc_role="tender_spec"))
    return package_inputs, vendor_files


_TIER_ALIAS_MAP: dict[str, str] = {
    "QUALITY_ASSURANCE": MaterialityTier.DOCUMENTATION.value,
    "COMMERCIAL_CONTRACTUAL": MaterialityTier.STRUCTURAL_ESSENTIAL.value,
    "TECHNICAL": MaterialityTier.PERFORMANCE.value,
    "SAFETY": MaterialityTier.CRITICAL_SAFETY_STATUTORY.value,
}


def _normalize_requirement_dict(raw_req: dict[str, Any], tender_id: str) -> dict[str, Any]:
    req = dict(raw_req)
    req.setdefault("tender_id", tender_id)
    tier = str(req.get("category_tier", MaterialityTier.PERFORMANCE.value)).upper()
    valid_tiers = {m.value for m in MaterialityTier}
    if tier not in valid_tiers:
        tier = _TIER_ALIAS_MAP.get(tier, MaterialityTier.PERFORMANCE.value)
    req["category_tier"] = tier
    return req


def _load_manifest_if_present(
    folder: Path,
) -> tuple[
    Tender,
    list[Vendor],
    list[Requirement],
    list[ScopeItem],
    list[PackageDocumentInput],
    str,
] | None:
    for candidate in ("manifest.json", "metadata.json", "tender_manifest.json"):
        manifest_path = folder / candidate
        if not manifest_path.is_file():
            continue
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or "tender" not in raw:
                continue
            tender_raw = dict(raw["tender"])
            equipment_category = str(tender_raw.get("equipment_category") or "11kv_switchgear")
            tender = Tender.model_validate(tender_raw)

            vendors = [
                Vendor.model_validate({**v, "tender_id": v.get("tender_id", tender.tender_id)})
                for v in raw.get("vendors", [])
            ]
            requirements = [
                Requirement.model_validate(_normalize_requirement_dict(r, tender.tender_id))
                for r in raw.get("requirements", [])
            ]
            scope_items = [
                ScopeItem.model_validate({**s, "tender_id": s.get("tender_id", tender.tender_id)})
                for s in raw.get("scope_items", [])
            ]

            raw_docs = raw.get("files") or raw.get("documents") or []
            files: list[PackageDocumentInput] = []
            for entry in raw_docs:
                entry_dict = dict(entry)
                raw_ref = entry_dict.get("path") or entry_dict.get("filename")
                if not raw_ref:
                    continue
                raw_path = Path(raw_ref)
                if not raw_path.is_absolute():
                    resolved = folder / raw_path
                    if not resolved.exists():
                        resolved = folder / raw_path.name
                    entry_dict["path"] = resolved
                files.append(
                    PackageDocumentInput(
                        path=entry_dict["path"],
                        doc_role=entry_dict.get("doc_role", "tender_spec"),
                        vendor_id=entry_dict.get("vendor_id"),
                    )
                )
            if files and vendors and requirements and scope_items:
                return tender, vendors, requirements, scope_items, files, equipment_category
        except Exception:
            continue
    return None


def _discover_folder_package(
    folder: Path,
) -> tuple[
    Tender,
    list[Vendor],
    list[Requirement],
    list[ScopeItem],
    list[PackageDocumentInput],
    str,
    str,
] | None:
    if not folder.is_dir():
        return None
    manifest_loaded = _load_manifest_if_present(folder)
    if manifest_loaded is not None:
        tender, vendors, requirements, scope_items, files, equipment_category = manifest_loaded
        return tender, vendors, requirements, scope_items, files, equipment_category, "manifest"

    supported = {".pdf", ".txt", ".md", ".csv"}
    doc_paths = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in supported
    ]
    if not doc_paths:
        return None
    package_inputs, vendor_files = _classify_package_files(doc_paths)
    tender, vendors, requirements, scope_items = _default_11kv_entities(vendor_files)
    return tender, vendors, requirements, scope_items, package_inputs, "11kv_switchgear", "auto-discovered"


def _sync_settings_to_tender(tender: Tender, settings: BidGuardSettings) -> Tender:
    """Propagate BidGuardSettings cost assumptions into Tender.tax_config and Tender.rate_card."""
    tax_cfg = dict(tender.tax_config or {})
    tax_cfg["tax_rate_pct"] = float(settings.tax_rate_pct)

    rate_card = dict(tender.rate_card or {})
    rate_card["freight_rate_per_km_ton"] = float(settings.freight_rate_per_km_ton)
    rate_card["commissioning_day_rate_inr"] = float(settings.commissioning_day_rate_inr)
    rate_card["usd_to_inr_rate"] = float(settings.usd_to_inr_rate)

    return tender.model_copy(
        update={
            "tax_config": tax_cfg,
            "rate_card": rate_card,
        }
    )


def _run_pipeline_bundle(
    tender: Tender,
    vendors: list[Vendor],
    requirements: list[Requirement],
    scope_items: list[ScopeItem],
    files: list[PackageDocumentInput],
    equipment_category: str,
    historical_records: list[DeliveryRecord] | None,
    settings: BidGuardSettings,
    cost_shift_pct: float,
    human_overrides: list[HumanOverrideRecord],
) -> tuple[IngestTenderResult, EvaluateTenderResult]:
    """Execute BidGuardPipeline ingestion + full Layer 3-6 evaluation."""
    synced_tender = _sync_settings_to_tender(tender, settings)
    store = KnowledgeStore(":memory:")
    pipeline = BidGuardPipeline(settings=settings, store=store)

    ingest_res = pipeline.ingest_tender_package(
        tender=synced_tender,
        files=files,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        store=store,
        persist=True,
    )

    tender_docs = [
        doc for doc in ingest_res.parsed_documents if not doc.document.vendor_id
    ]
    docs_by_vendor: dict[str, list[Any]] = {}
    for doc in ingest_res.parsed_documents:
        vid = doc.document.vendor_id
        if vid:
            docs_by_vendor.setdefault(vid, []).append(doc)

    eval_res = pipeline.evaluate_tender_package(
        tender=synced_tender,
        vendors=vendors,
        requirements=requirements,
        scope_items=scope_items,
        documents_by_vendor=docs_by_vendor,
        tender_documents=tender_docs,
        equipment_category=equipment_category,
        historical_records=historical_records or None,
        mcda_weights=dict(settings.mcda_weights),
        cost_shift_pct=cost_shift_pct,
        human_overrides=human_overrides or None,
        store=store,
    )
    return ingest_res, eval_res


def _render_intake_tab(ingest_res: IngestTenderResult) -> None:
    st.subheader("Package & Document Intake")
    st.caption(
        "Immutable SHA-256 document inventory, revision supersession, and page-level quality gates."
    )

    total_docs = len(ingest_res.parsed_documents)
    superseded_count = len(ingest_res.superseded_doc_ids)
    visual_review_pages = [
        (doc.document.filename, rep)
        for doc in ingest_res.parsed_documents
        for rep in doc.quality_reports
        if rep.visual_review_required
    ]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents Ingested", total_docs)
    c2.metric("Active Documents", total_docs - superseded_count)
    c3.metric("Superseded Documents", superseded_count)
    c4.metric("Pages Needing Visual Review", len(visual_review_pages))

    st.markdown("#### Document Status & Revision Register")
    for doc in ingest_res.parsed_documents:
        rec = doc.document
        status_badge = (
            _badge("SUPERSEDED", "neutral", "[REV-OLD]")
            if rec.is_superseded
            else _badge("ACTIVE", "pass", "[ACTIVE]")
        )
        doc_visual_count = sum(1 for r in doc.quality_reports if r.visual_review_required)
        vis_badge = (
            _badge(f"VISUAL REVIEW ({doc_visual_count}p)", "warn", "[EYE]")
            if doc_visual_count > 0
            else _badge("TEXT OK", "pass", "[TXT]")
        )
        sup_clauses = ", ".join(doc.revision.supersedes_clauses) or "None"
        st.markdown(
            f"""
            <div class="bg-card">
              <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem;">
                <div><strong>{_esc(rec.filename)}</strong> &nbsp; {status_badge} {vis_badge}</div>
                <div class="bg-mono bg-meta-line">role={_esc(rec.doc_role)} | vendor={_esc(rec.vendor_id or 'TENDER')}</div>
              </div>
              <div class="bg-meta-line" style="margin-top:0.35rem;">
                Revision: <span class="bg-mono">{_esc(rec.revision_label or 'N/A')}</span> |
                Issue Date: <span class="bg-mono">{_esc(rec.issue_date or 'N/A')}</span> |
                Pages: <span class="bg-mono">{len(doc.pages)}</span> |
                Supersedes Clauses: <span class="bg-mono">{_esc(sup_clauses)}</span>
              </div>
              <div class="bg-meta-line" style="margin-top:0.2rem;">
                SHA-256: <span class="bg-mono">{_esc(rec.sha256[:24])}...</span> |
                Doc ID: <span class="bg-mono">{_esc(rec.doc_version_id)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_warn, col_vis = st.columns(2)
    with col_warn:
        st.markdown("#### Page-Quality Warnings")
        if ingest_res.quality_warnings:
            for warn in ingest_res.quality_warnings:
                st.warning(warn)
        else:
            st.info("No page-quality warnings raised across ingested documents.")

    with col_vis:
        st.markdown("#### Visual Review Queue")
        if visual_review_pages:
            for fname, rep in visual_review_pages:
                flags_str = ", ".join(rep.flags) or "VISUAL_REVIEW_REQUIRED"
                st.markdown(
                    f"""
                    <div class="bg-card">
                      <div>{_badge("VISUAL REVIEW REQUIRED", "warn", "[EYE]")} <strong>{_esc(fname)}</strong> (p.{rep.page_number})</div>
                      <div class="bg-meta-line" style="margin-top:0.25rem;">
                        Score: <span class="bg-mono">{rep.quality_score:.2f}</span> |
                        Chars: <span class="bg-mono">{rep.char_count}</span> |
                        Flags: <span class="bg-mono">{_esc(flags_str)}</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No pages flagged for mandatory visual review.")


def _render_technical_tab(
    requirements: list[Requirement],
    eval_res: EvaluateTenderResult,
) -> None:
    st.subheader("Technical Requirement Matrix & Evidence Inspector")
    st.caption(
        "SpecGuard 5-tier materiality evaluation and source-grounded NLI citations. "
        "Evaluated strictly before any MCDA ranking."
    )

    req_by_id = {r.requirement_id: r for r in requirements}
    cite_by_id: dict[str, Citation] = {c.evidence_id: c for c in eval_res.citations}

    matrices = eval_res.spec_guard.vendor_matrices
    if not matrices:
        st.info("No technical requirement matrices available.")
        return

    vendor_names = {m.vendor_id: m.vendor_name for m in matrices}
    selected_vid = st.selectbox(
        "Select Bidder Matrix",
        options=[m.vendor_id for m in matrices],
        format_func=lambda vid: f"{vendor_names.get(vid, vid)} ({vid})",
        key="tech_vendor_select",
    )
    matrix = next(m for m in matrices if m.vendor_id == selected_vid)

    signoff_badge = (
        _badge("HUMAN SIGN-OFF REQUIRED", "warn", "[REVIEW]")
        if matrix.requires_human_signoff
        else _badge("NO SIGN-OFF BLOCK", "pass", "[OK]")
    )
    st.markdown(
        f"**Matrix Verdict:** {_verdict_badge(matrix.overall_verdict)} &nbsp; {signoff_badge}",
        unsafe_allow_html=True,
    )

    if matrix.unreliable_requirements:
        st.warning(
            "Unreliable requirements flagged: " + ", ".join(matrix.unreliable_requirements)
        )

    rows = []
    for ev in matrix.evaluations:
        rows.append(
            {
                "Code": ev.code,
                "Title": ev.title,
                "Tier": ev.category_tier.value,
                "Hard Gate": "YES" if ev.is_hard_gate else "NO",
                "NLI Label": ev.nli_label.value,
                "Scope State": ev.scope_state.value,
                "Verdict": ev.verdict.value,
                "Confidence": round(ev.confidence, 3),
                "Sign-off": "REQUIRED" if ev.requires_human_signoff else "No",
                "Rule": ev.rule_triggered,
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)

    st.markdown('<hr class="bg-divider" />', unsafe_allow_html=True)
    st.markdown("#### Requirement vs. Cited Bidder Evidence")

    if not matrix.evaluations:
        st.info("No requirement evaluations for this bidder.")
        return

    selected_req_id = st.selectbox(
        "Inspect Requirement",
        options=[ev.requirement_id for ev in matrix.evaluations],
        format_func=lambda rid: (
            f"{req_by_id[rid].code} — {req_by_id[rid].title}"
            if rid in req_by_id
            else rid
        ),
        key="tech_req_select",
    )
    ev_row = next(e for e in matrix.evaluations if e.requirement_id == selected_req_id)
    req_obj = req_by_id.get(selected_req_id)

    col_req, col_resp = st.columns(2)
    with col_req:
        st.markdown("**Tender Requirement**")
        if req_obj is not None:
            target_text = (
                f"{req_obj.numeric_target} {req_obj.numeric_unit or ''}".strip()
                if req_obj.numeric_target is not None
                else "N/A"
            )
            st.markdown(
                f"""
                <div class="bg-card">
                  <div class="bg-mono"><strong>{_esc(req_obj.code)}</strong> ({_esc(req_obj.requirement_id)})</div>
                  <div style="margin-top:0.3rem;"><strong>{_esc(req_obj.title)}</strong></div>
                  <div style="margin-top:0.35rem;">{_esc(req_obj.description or 'No description')}</div>
                  <div class="bg-meta-line" style="margin-top:0.45rem;">
                    Tier: <span class="bg-mono">{_esc(req_obj.category_tier.value)}</span> |
                    Hard Gate: <span class="bg-mono">{'YES' if req_obj.is_hard_gate else 'NO'}</span> |
                    Numeric Target: <span class="bg-mono">{_esc(target_text)}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_resp:
        st.markdown("**Bidder Evaluation Summary**")
        quoted_num = (
            f"{ev_row.quoted_numeric_value} {ev_row.quoted_numeric_unit or ''}".strip()
            if ev_row.quoted_numeric_value is not None
            else "None extracted"
        )
        st.markdown(
            f"""
            <div class="bg-card">
              <div>{_verdict_badge(ev_row.verdict)} &nbsp; {_nli_badge(ev_row.nli_label)}</div>
              <div class="bg-meta-line" style="margin-top:0.4rem;">
                Scope State: <span class="bg-mono">{_esc(ev_row.scope_state.value)}</span> |
                Confidence: <span class="bg-mono">{ev_row.confidence:.3f}</span> |
                Quoted Value: <span class="bg-mono">{_esc(quoted_num)}</span>
              </div>
              <div class="bg-meta-line" style="margin-top:0.25rem;">
                Rule Triggered: <span class="bg-mono">{_esc(ev_row.rule_triggered)}</span>
              </div>
              {f'<div class="bg-meta-line" style="margin-top:0.25rem;">Alternate Spec: {_esc(ev_row.alternate_spec)}</div>' if ev_row.alternate_spec else ''}
              {f'<div class="bg-meta-line" style="margin-top:0.25rem;">Unreliable Reasons: {_esc("; ".join(ev_row.unreliable_reasons))}</div>' if ev_row.unreliable_reasons else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("**Source Citations (`Citation`)**")
    matched_citations = [cite_by_id[eid] for eid in ev_row.evidence_ids if eid in cite_by_id]
    if matched_citations:
        for cite in matched_citations:
            rev_badge = (
                _badge("SUPERSEDED", "fail", "[OLD]")
                if cite.is_superseded
                else _badge(cite.revision_label or "ACTIVE", "pass", "[REV]")
            )
            qflags = ", ".join(cite.quality_flags) if cite.quality_flags else "None"
            st.markdown(
                f"""
                <div class="bg-card">
                  <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem;">
                    <div>{_nli_badge(cite.nli_label)} &nbsp; {rev_badge} &nbsp; <strong>{_esc(cite.filename or cite.doc_version_id)}</strong></div>
                    <div class="bg-mono bg-meta-line">
                      p.{cite.page_number} | chars {cite.char_start}–{cite.char_end} | {_esc(cite.evidence_id)}
                    </div>
                  </div>
                  <div class="bg-quote" style="margin-top:0.5rem;">{_esc(cite.quote_text)}</div>
                  <div class="bg-meta-line" style="margin-top:0.35rem;">
                    Page Quality Flags: <span class="bg-mono">{_esc(qflags)}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    elif ev_row.source_locations:
        for loc in ev_row.source_locations:
            st.code(json.dumps(loc, indent=2), language="json")
    else:
        st.info(
            "No supporting evidence citation found for this requirement (SILENCE / NOT_ESTABLISHED)."
        )


def _render_commercial_tab(eval_res: EvaluateTenderResult) -> None:
    st.subheader("Commercial Leveling & Transparent Cost Exposure")
    st.caption(
        "Base bid normalization, known scope/tax/freight adjustments, and uncertain min/expected/max risk exposure."
    )

    leveling = eval_res.bid_leveling
    if not leveling.results:
        st.info("No commercial leveling results available.")
        return

    summary_rows = []
    for res in leveling.results:
        summary_rows.append(
            {
                "Vendor": f"{res.vendor_name} ({res.vendor_id})",
                "Base Bid": _fmt_money(res.base_bid_amount, res.base_currency),
                "Normalized Base": _fmt_money(res.base_bid_normalized, res.normalized_currency),
                "Known Scope Adj": _fmt_money(res.known_scope_adjustments, res.normalized_currency),
                "Tax/Freight Adj": _fmt_money(res.tax_freight_adjustments, res.normalized_currency),
                "Uncertain Expected": _fmt_money(res.uncertain_risk_expected, res.normalized_currency),
                "Evaluated Min": _fmt_money(res.evaluated_cost_min, res.normalized_currency),
                "Evaluated Expected": _fmt_money(res.evaluated_cost_expected, res.normalized_currency),
                "Evaluated Max": _fmt_money(res.evaluated_cost_max, res.normalized_currency),
                "Reliable": "YES" if res.reliable_total else "REVIEW",
            }
        )
    st.dataframe(summary_rows, width="stretch", hide_index=True)

    selected_vid = st.selectbox(
        "Inspect Bidder Cost Breakdown",
        options=[r.vendor_id for r in leveling.results],
        format_func=lambda vid: next(
            (f"{r.vendor_name} ({r.vendor_id})" for r in leveling.results if r.vendor_id == vid),
            vid,
        ),
        key="comm_vendor_select",
    )
    bid = next(r for r in leveling.results if r.vendor_id == selected_vid)

    rel_badge = (
        _badge("RELIABLE TOTAL", "pass", "[OK]")
        if bid.reliable_total
        else _badge("UNRELIABLE / REVIEW REQUIRED", "warn", "[!]")
    )
    st.markdown(f"**Status:** {rel_badge}", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Base Bid (Normalized)", _fmt_money(bid.base_bid_normalized, bid.normalized_currency))
    m2.metric("Known Adjustments", _fmt_money(bid.known_scope_adjustments + bid.tax_freight_adjustments, bid.normalized_currency))
    m3.metric("Uncertain Risk (Expected)", _fmt_money(bid.uncertain_risk_expected, bid.normalized_currency))
    m4.metric("Evaluated Total (Expected)", _fmt_money(bid.evaluated_cost_expected, bid.normalized_currency))

    st.markdown(
        f"<div class='bg-meta-line'>FX Rate Applied: <span class='bg-mono'>{bid.fx_rate_applied or '1.0 (same currency)'}</span> | "
        f"Uncertain Exposure Range: <span class='bg-mono'>{_fmt_money(bid.uncertain_risk_min, bid.normalized_currency)}</span> "
        f"to <span class='bg-mono'>{_fmt_money(bid.uncertain_risk_max, bid.normalized_currency)}</span> | "
        f"Evaluated Total Range: <span class='bg-mono'>{_fmt_money(bid.evaluated_cost_min, bid.normalized_currency)}</span> "
        f"to <span class='bg-mono'>{_fmt_money(bid.evaluated_cost_max, bid.normalized_currency)}</span></div>",
        unsafe_allow_html=True,
    )

    if bid.review_flags:
        for flag in bid.review_flags:
            st.warning(flag)

    st.markdown("#### Scope Decisions")
    scope_rows = [
        {
            "Code": sm.code,
            "Description": sm.description,
            "Scope State": sm.scope_state.value,
            "Quoted Amount": (
                f"{sm.quoted_currency or bid.base_currency} {sm.quoted_amount:,.2f}"
                if sm.quoted_amount is not None
                else "Not Priced"
            ),
            "Condition / Alternate": sm.condition_text or sm.alternate_spec or "-",
            "Escalated": "YES" if sm.escalated else "No",
            "Notes": sm.notes or "-",
            "Evidence ID": sm.evidence_id or "-",
        }
        for sm in bid.scope_mappings
    ]
    st.dataframe(scope_rows, width="stretch", hide_index=True)

    st.markdown("#### Cost Adjustments & Risk Exposure Items")
    if bid.adjustments:
        adj_rows = [
            {
                "Kind": adj.adjustment_kind.value,
                "Scope Item": adj.scope_item_id or "TENDER_LEVEL",
                "Min": round(adj.amount_min, 2),
                "Expected": round(adj.amount_expected, 2),
                "Max": round(adj.amount_max, 2),
                "Currency": adj.currency,
                "Assumption": adj.assumption_text,
            }
            for adj in bid.adjustments
        ]
        st.dataframe(adj_rows, width="stretch", hide_index=True)
    else:
        st.info("No cost adjustments recorded for this bidder.")


def _render_gates_tab(
    eval_res: EvaluateTenderResult,
    requirements: list[Requirement],
) -> None:
    st.subheader("Mandatory Gate Outcomes & Human Overrides")
    st.caption(
        "Mandatory technical, safety, and corporate gates are enforced BEFORE MCDA ranking. "
        "Any human override is explicitly logged and re-evaluated through BidGuardPipeline."
    )

    gates = eval_res.gate_summary
    c1, c2 = st.columns(2)
    c1.metric("Eligible for MCDA Ranking", len(gates.eligible_vendor_ids))
    c2.metric("Excluded by Mandatory Gates", len(gates.excluded_vendor_ids))

    for ev in gates.evaluations:
        elig_badge = (
            _badge("ELIGIBLE FOR MCDA", "pass", "[ELIGIBLE]")
            if ev.eligible_for_ranking
            else _badge("EXCLUDED FROM MCDA", "fail", "[EXCLUDED]")
        )
        ov_badge = (
            _badge(f"HUMAN OVERRIDE ({len(ev.overrides_applied)})", "override", "[OVERRIDE]")
            if ev.overrides_applied
            else ""
        )
        st.markdown(
            f"""
            <div class="bg-card">
              <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem;">
                <div><strong>{_esc(ev.vendor_name)}</strong> <span class="bg-mono">({_esc(ev.vendor_id)})</span></div>
                <div>{elig_badge} {ov_badge}</div>
              </div>
              <div class="bg-meta-line" style="margin-top:0.35rem;">
                Automated Verdict: {_verdict_badge(ev.automated_verdict)} &nbsp;|&nbsp;
                Effective Verdict: {_verdict_badge(ev.effective_verdict)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if ev.exclusions:
            with st.expander(f"Exclusion / Conditional Evidence for {ev.vendor_name}", expanded=True):
                for ex in ev.exclusions:
                    ex_ov = _badge("OVERRIDDEN", "override", "[OVERRIDE]") if ex.overridden else ""
                    st.markdown(
                        f"- **{_esc(ex.gate_category)}** (`{_esc(ex.gate_id)}`) "
                        f"{_verdict_badge(ex.verdict)} {ex_ov} — {_esc(ex.rule_triggered)}",
                        unsafe_allow_html=True,
                    )

    st.markdown('<hr class="bg-divider" />', unsafe_allow_html=True)
    st.markdown("#### Apply Human Gate Override (Re-evaluates via BidGuardPipeline)")

    with st.form("human_override_form", clear_on_submit=False):
        vendor_options = [ev.vendor_id for ev in gates.evaluations]
        vendor_labels = {ev.vendor_id: ev.vendor_name for ev in gates.evaluations}
        ov_vendor_id = st.selectbox(
            "Target Bidder",
            options=vendor_options,
            format_func=lambda vid: f"{vendor_labels.get(vid, vid)} ({vid})",
        )

        selected_eval = next(e for e in gates.evaluations if e.vendor_id == ov_vendor_id)
        gate_options = ["VENDOR_LEVEL"] + [gd.gate_id for gd in selected_eval.gate_decisions]
        ov_gate_choice = st.selectbox("Gate ID (or Vendor-Level)", options=gate_options)

        req_options = ["NONE"] + [r.requirement_id for r in requirements]
        ov_req_choice = st.selectbox("Requirement ID (Optional)", options=req_options)

        new_verdict_str = st.selectbox(
            "New Verdict",
            options=[
                GateVerdict.PASS_GATES.value,
                GateVerdict.CONDITIONAL.value,
                GateVerdict.FAIL_GATES.value,
            ],
        )
        override_by = st.text_input("Reviewer Name / ID", value="procurement-lead")
        reason = st.text_area(
            "Justification / Audit Reason",
            placeholder="Document why this automated gate decision is being overridden...",
        )
        submitted = st.form_submit_button("Apply Override & Re-evaluate Pipeline")

        if submitted:
            if not reason.strip() or not override_by.strip():
                st.error("Both Reviewer Name and Justification Reason are required for an audit override.")
            else:
                gate_id_val = None if ov_gate_choice == "VENDOR_LEVEL" else ov_gate_choice
                req_id_val = None if ov_req_choice == "NONE" else ov_req_choice
                prev_verdict = selected_eval.effective_verdict
                if gate_id_val is not None:
                    matched_gd = next(
                        (gd for gd in selected_eval.gate_decisions if gd.gate_id == gate_id_val),
                        None,
                    )
                    if matched_gd is not None:
                        prev_verdict = matched_gd.verdict

                new_ov = HumanOverrideRecord(
                    override_id=f"OVR-{uuid.uuid4().hex[:8].upper()}",
                    vendor_id=ov_vendor_id,
                    gate_id=gate_id_val,
                    requirement_id=req_id_val,
                    previous_verdict=prev_verdict,
                    new_verdict=GateVerdict(new_verdict_str),
                    override_by=override_by.strip(),
                    reason=reason.strip(),
                )
                overrides = list(st.session_state.get("human_overrides", []))
                overrides.append(new_ov)
                st.session_state["human_overrides"] = overrides
                st.session_state["needs_rerun"] = True
                st.rerun()

    active_overrides: list[HumanOverrideRecord] = st.session_state.get("human_overrides", [])
    if active_overrides:
        st.markdown("#### Active Human Overrides")
        for idx, ov in enumerate(active_overrides):
            col_info, col_btn = st.columns([5, 1])
            with col_info:
                st.markdown(
                    f"""
                    <div class="bg-card">
                      <div>{_badge("HUMAN OVERRIDE", "override", "[OVERRIDE]")} <span class="bg-mono">{_esc(ov.override_id)}</span>
                      &nbsp; Vendor: <span class="bg-mono">{_esc(ov.vendor_id)}</span> &nbsp;
                      {_verdict_badge(ov.previous_verdict)} &rarr; {_verdict_badge(ov.new_verdict)}</div>
                      <div class="bg-meta-line" style="margin-top:0.25rem;">
                        By: <strong>{_esc(ov.override_by)}</strong> | At: <span class="bg-mono">{_esc(ov.override_at)}</span> |
                        Reason: {_esc(ov.reason)}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_btn:
                if st.button("Remove", key=f"rm_ov_{ov.override_id}_{idx}"):
                    updated = [o for o in active_overrides if o.override_id != ov.override_id]
                    st.session_state["human_overrides"] = updated
                    st.session_state["needs_rerun"] = True
                    st.rerun()


def _render_vendor_and_delivery_tab(eval_res: EvaluateTenderResult) -> None:
    st.subheader("Vendor Intelligence & Delivery Forecasts")
    st.caption(
        "Strict separation of verified facts vs. interpretations, NOT VERIFIED external checks, "
        "and calibrated historical models vs. industry prior delivery estimates."
    )

    st.markdown("### 1. VendorScore 7-Dimension Assessment")
    for profile in eval_res.vendor_scores.profiles:
        rel_badge = (
            _badge("VENDOR SCORE RELIABLE", "pass", "[OK]")
            if profile.vendor_reliable
            else _badge("PARTIAL / NOT VERIFIED", "neutral", "[N/V]")
        )
        score_txt = (
            f"{profile.overall_vendor_score:.1f}/100"
            if profile.overall_vendor_score is not None
            else "N/A (Insufficient verified data)"
        )
        with st.expander(f"{profile.vendor_name} ({profile.vendor_id}) — Score: {score_txt}", expanded=False):
            st.markdown(
                f"{rel_badge} &nbsp; Verified Dimensions: `{profile.verified_dimensions_count}` | "
                f"NOT VERIFIED: `{profile.not_verified_dimensions_count}` | "
                f"Ambiguous: `{profile.ambiguous_dimensions_count}`",
                unsafe_allow_html=True,
            )
            if profile.limitations:
                for lim in profile.limitations:
                    st.info(lim)

            st.markdown("**Dimension Interpretations (citing underlying Facts)**")
            for dim, assess in profile.dimensions.items():
                dim_score = f"{assess.score:.1f}" if assess.score is not None else "N/A"
                st.markdown(
                    f"""
                    <div class="bg-card">
                      <div>{_verification_badge(assess.status)} &nbsp; <strong>{_esc(dim.value)}</strong> &nbsp;
                      <span class="bg-mono">Score: {_esc(dim_score)}</span></div>
                      <div style="margin-top:0.3rem;">{_badge("INTERPRETATION", "neutral", "[INTERP]")} {_esc(assess.interpretation)}</div>
                      <div class="bg-meta-line" style="margin-top:0.25rem;">
                        Supporting Fact IDs: <span class="bg-mono">{_esc(', '.join(assess.supporting_fact_ids) or 'None')}</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if profile.facts:
                st.markdown("**Raw Verified / Unverified Facts (`VerifiedFact`)**")
                fact_rows = [
                    {
                        "Fact ID": f.fact_id,
                        "Dimension": f.dimension.value,
                        "Status": f.verification_status.value,
                        "Claim": f.claim,
                        "Value": str(f.value),
                        "Query Date": f.query_date[:19],
                        "Notes": f.notes or "-",
                    }
                    for f in profile.facts
                ]
                st.dataframe(fact_rows, width="stretch", hide_index=True)

    st.markdown('<hr class="bg-divider" />', unsafe_allow_html=True)
    st.markdown("### 2. LeadTimeOracle Delivery Forecasts")
    for fc in eval_res.lead_times.forecasts:
        vlabel = fc.vendor_name or fc.vendor_id or "Tender Baseline"
        st.markdown(
            f"""
            <div class="bg-card">
              <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem;">
                <div><strong>{_esc(vlabel)}</strong> &nbsp; <span class="bg-mono">({_esc(fc.equipment_category)})</span></div>
                <div>{_prediction_badge(fc.prediction_label)}</div>
              </div>
              <div class="bg-meta-line" style="margin-top:0.4rem;">
                P10: <span class="bg-mono">{fc.p10_days:.1f}d</span> |
                P50: <span class="bg-mono">{fc.p50_days:.1f}d</span> |
                P90: <span class="bg-mono">{fc.p90_days:.1f}d</span> |
                Contingency Buffer: <span class="bg-mono">{fc.contingency_buffer_days:.1f}d</span>
              </div>
              <div class="bg-meta-line" style="margin-top:0.25rem;">
                Source Citation: {_esc(fc.source_citation)}
              </div>
              <div class="bg-meta-line" style="margin-top:0.25rem;">
                MCDA Scoring Note: {_esc(fc.mcda_scoring_note)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if fc.validation_metrics is not None:
            vm = fc.validation_metrics
            st.caption(
                f"Time-Split Validation — Usable Records: {vm.usable_records} "
                f"(Train {vm.train_size} / Test {vm.test_size}), "
                f"MAE: {vm.mae_days if vm.mae_days is not None else 'N/A'}d, "
                f"P10–P90 Coverage: {vm.empirical_p10_p90_coverage if vm.empirical_p10_p90_coverage is not None else 'N/A'}, "
                f"Passed: {vm.validation_passed}"
            )
        for lim in fc.limitations:
            st.warning(lim)


def _render_mcda_sensitivity_audit_tab(eval_res: EvaluateTenderResult) -> None:
    st.subheader("MCDA Ranking, Sensitivity Analysis & Audit Export")
    st.caption(
        "MCDA ranking is computed strictly AFTER mandatory gate filtering. "
        "Gate-excluded bidders are listed separately and never ranked."
    )

    mcda = eval_res.mcda_ranking
    if not mcda.comparison_reliable:
        st.warning("MCDA comparison reliability warning: incomplete or unverified inputs present.")
    for warn in mcda.reliability_warnings:
        st.info(warn)

    c1, c2 = st.columns(2)
    c1.metric("Baseline Winner", mcda.winner_vendor_name or "None Eligible")
    c2.metric("Eligible Ranked Bidders", len(mcda.ranked_bidders))

    st.markdown("#### Ranked Eligible Bidders")
    if mcda.ranked_bidders:
        ranked_rows = []
        for b in mcda.ranked_bidders:
            row = {
                "Rank": b.rank,
                "Vendor": f"{b.vendor_name} ({b.vendor_id})",
                "Total Score": round(b.total_score, 2) if b.total_score is not None else "N/A",
                "Complete": "YES" if b.is_complete else "PARTIAL",
                "Missing": ", ".join(b.missing_inputs) or "None",
                "Unreliable": ", ".join(b.unreliable_inputs) or "None",
            }
            for cname, cscore in b.criteria.items():
                row[f"{cname.title()} (w={cscore.weight:.2f})"] = (
                    f"{cscore.normalized_score:.1f} [{cscore.status}]"
                    if cscore.normalized_score is not None
                    else f"N/A [{cscore.status}]"
                )
            ranked_rows.append(row)
        st.dataframe(ranked_rows, width="stretch", hide_index=True)
    else:
        st.warning("No eligible bidders passed mandatory gates for MCDA ranking.")

    if mcda.excluded_bidders:
        st.markdown("#### Gate-Excluded Bidders (Not Ranked)")
        excl_rows = [
            {
                "Vendor": f"{b.vendor_name} ({b.vendor_id})",
                "Gate Verdict": b.gate_verdict.value,
                "Exclusion Reasons": "; ".join(b.exclusion_reasons) or "Mandatory gate failure",
            }
            for b in mcda.excluded_bidders
        ]
        st.dataframe(excl_rows, width="stretch", hide_index=True)

    st.markdown('<hr class="bg-divider" />', unsafe_allow_html=True)
    st.markdown("#### Sensitivity Analysis")
    sens = eval_res.sensitivity_analysis
    s1, s2, s3 = st.columns(3)
    s1.metric("Scenarios Tested", len(sens.all_scenarios))
    s2.metric("Winner Flips Detected", len(sens.flip_scenarios))
    s3.metric("Flip Status", "FLIP DETECTED" if sens.any_flip_detected else "STABLE")

    if sens.all_scenarios:
        sens_rows = [
            {
                "Scenario": sc.scenario_name,
                "Type": sc.scenario_type,
                "Baseline Winner": sc.baseline_winner_id or "N/A",
                "Scenario Winner": sc.scenario_winner_id or "N/A",
                "Winner Flipped": "YES" if sc.winner_flipped else "No",
                "Ranked Order": " > ".join(sc.ranked_order) or "N/A",
            }
            for sc in sens.all_scenarios
        ]
        st.dataframe(sens_rows, width="stretch", hide_index=True)

    if eval_res.limitations:
        st.markdown("#### System Limitations & Uncertainty Disclosures")
        for lim in eval_res.limitations:
            st.markdown(f"- {lim}")

    st.markdown('<hr class="bg-divider" />', unsafe_allow_html=True)
    st.markdown("#### Audit Bundle Downloads")
    bundle = eval_res.audit_bundle
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="Download Audit JSON",
            data=export_json(bundle),
            file_name=f"{bundle.tender_id}_audit.json",
            mime="application/json",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="Download Audit Markdown",
            data=export_markdown(bundle),
            file_name=f"{bundle.tender_id}_audit.md",
            mime="text/markdown",
            width="stretch",
        )
    with d3:
        st.download_button(
            label="Download Audit HTML",
            data=export_html(bundle),
            file_name=f"{bundle.tender_id}_audit.html",
            mime="text/html",
            width="stretch",
        )


def main() -> None:
    """Render the BidGuard Streamlit review workspace."""
    st.set_page_config(
        page_title="BidGuard — Forensic Procurement Review",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_WORKSPACE_CSS, unsafe_allow_html=True)

    st.title("BidGuard Procurement Review Workspace")
    st.caption(
        "Evidence-grounded bid leveling, technical compliance, mandatory gates, and auditable MCDA."
    )

    if "human_overrides" not in st.session_state:
        st.session_state["human_overrides"] = []
    if "upload_dir" not in st.session_state:
        st.session_state["upload_dir"] = tempfile.mkdtemp(prefix="bidguard_ui_")

    default_settings = BidGuardSettings()

    with st.sidebar:
        st.header("1. Tender Package Source")
        source_mode = st.radio(
            "Select Package Source",
            options=["Sample Tender (data/sample_tender/)", "Upload Tender & Bidder Files", "Custom Local Folder"],
            index=0,
        )

        tender: Tender | None = None
        vendors: list[Vendor] = []
        requirements: list[Requirement] = []
        scope_items: list[ScopeItem] = []
        package_files: list[PackageDocumentInput] = []
        equipment_category: str = "11kv_switchgear"
        historical_records: list[DeliveryRecord] = []
        source_status_msg = ""

        if source_mode == "Sample Tender (data/sample_tender/)":
            sample_dir = Path("data/sample_tender")
            discovered = _discover_folder_package(sample_dir)
            if discovered is not None:
                tender, vendors, requirements, scope_items, package_files, equipment_category, mode_tag = discovered
                source_status_msg = f"Loaded {len(package_files)} files from `data/sample_tender/` ({mode_tag})."
            else:
                st.warning(
                    "`data/sample_tender/` is missing or empty. "
                    "Switch to 'Upload Tender & Bidder Files' or populate `data/sample_tender/`."
                )
            hist_csv = Path("data/historical_deliveries.csv")
            if hist_csv.is_file():
                try:
                    historical_records, csv_warnings = load_delivery_records_from_csv(hist_csv)
                    source_status_msg += f" Loaded {len(historical_records)} historical delivery records."
                    for cw in csv_warnings:
                        st.warning(cw)
                except Exception as exc:
                    st.warning(f"Could not load `data/historical_deliveries.csv`: {exc}")

        elif source_mode == "Upload Tender & Bidder Files":
            up_tender = st.file_uploader(
                "Tender Specification & Addenda (PDF/TXT/MD)",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key="up_tender_files",
            )
            up_bids = st.file_uploader(
                "Bidder Response Files (PDF/TXT/MD)",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key="up_bid_files",
            )
            up_hist = st.file_uploader(
                "Historical Deliveries CSV (Optional)",
                type=["csv"],
                accept_multiple_files=False,
                key="up_hist_csv",
            )
            upload_root = Path(st.session_state["upload_dir"])
            saved_paths: list[Path] = []
            vendor_files: list[tuple[str, Path]] = []
            for f in up_tender or []:
                dest = upload_root / f.name
                dest.write_bytes(f.getvalue())
                saved_paths.append(dest)
                role = (
                    "tender_addendum"
                    if any(k in f.name.lower() for k in ("addendum", "corrigendum"))
                    else "tender_spec"
                )
                package_files.append(PackageDocumentInput(path=dest, doc_role=role))
            for idx, f in enumerate(up_bids or [], start=1):
                dest = upload_root / f.name
                dest.write_bytes(f.getvalue())
                saved_paths.append(dest)
                vid = _infer_vendor_id(dest, idx)
                vendor_files.append((vid, dest))
                package_files.append(
                    PackageDocumentInput(path=dest, doc_role="vendor_bid", vendor_id=vid)
                )
            if package_files:
                tender, vendors, requirements, scope_items = _default_11kv_entities(vendor_files)
                source_status_msg = f"Loaded {len(package_files)} uploaded files."
            if up_hist is not None:
                csv_dest = upload_root / up_hist.name
                csv_dest.write_bytes(up_hist.getvalue())
                try:
                    historical_records, csv_warnings = load_delivery_records_from_csv(csv_dest)
                    for cw in csv_warnings:
                        st.warning(cw)
                except Exception as exc:
                    st.warning(f"Could not parse uploaded CSV: {exc}")

        else:
            custom_dir_str = st.text_input("Local Folder Path", value="data/sample_tender")
            custom_dir = Path(custom_dir_str)
            discovered = _discover_folder_package(custom_dir)
            if discovered is not None:
                tender, vendors, requirements, scope_items, package_files, equipment_category, mode_tag = discovered
                source_status_msg = f"Loaded {len(package_files)} files from `{custom_dir}` ({mode_tag})."
            else:
                st.warning(f"No supported tender/bidder documents found in `{custom_dir}`.")

        st.header("2. Cost Assumptions (BidGuardSettings)")
        tax_rate_pct = st.number_input(
            "Tax Rate (%)",
            min_value=0.0,
            max_value=50.0,
            value=float(default_settings.tax_rate_pct),
            step=0.5,
        )
        freight_rate = st.number_input(
            "Freight Rate (INR / km-ton)",
            min_value=0.0,
            max_value=500.0,
            value=float(default_settings.freight_rate_per_km_ton),
            step=1.0,
        )
        comm_day_rate = st.number_input(
            "Commissioning Day Rate (INR)",
            min_value=0.0,
            max_value=500000.0,
            value=float(default_settings.commissioning_day_rate_inr),
            step=1000.0,
        )
        usd_to_inr = st.number_input(
            "USD / INR Exchange Rate",
            min_value=1.0,
            max_value=500.0,
            value=float(default_settings.usd_to_inr_rate),
            step=0.5,
        )
        cost_shift_pct = st.slider(
            "Sensitivity Cost Shift (%)",
            min_value=5,
            max_value=30,
            value=10,
            step=5,
        ) / 100.0

        run_clicked = st.button(
            "Run / Re-evaluate Pipeline",
            type="primary",
            width="stretch",
            disabled=not bool(package_files and tender is not None),
        )

    if source_status_msg:
        st.info(source_status_msg)

    if not package_files or tender is None:
        st.markdown(
            """
            <div class="bg-card">
              <strong>No tender package loaded yet.</strong>
              <div class="bg-meta-line" style="margin-top:0.3rem;">
                Place sample PDFs in <span class="bg-mono">data/sample_tender/</span> or upload tender and bidder files in the sidebar to begin forensic evaluation.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    edited_settings = BidGuardSettings(
        tax_rate_pct=tax_rate_pct,
        freight_rate_per_km_ton=freight_rate,
        commissioning_day_rate_inr=comm_day_rate,
        usd_to_inr_rate=usd_to_inr,
    )

    should_run = (
        run_clicked
        or st.session_state.get("needs_rerun", False)
        or "eval_result" not in st.session_state
        or st.session_state.get("last_source_key") != (source_mode, len(package_files))
    )

    if should_run:
        with st.spinner("Running BidGuardPipeline (Intake -> Agents -> Gates -> MCDA -> Sensitivity)..."):
            ingest_res, eval_res = _run_pipeline_bundle(
                tender=tender,
                vendors=vendors,
                requirements=requirements,
                scope_items=scope_items,
                files=package_files,
                equipment_category=equipment_category,
                historical_records=historical_records,
                settings=edited_settings,
                cost_shift_pct=cost_shift_pct,
                human_overrides=st.session_state.get("human_overrides", []),
            )
            st.session_state["ingest_result"] = ingest_res
            st.session_state["eval_result"] = eval_res
            st.session_state["last_source_key"] = (source_mode, len(package_files))
            st.session_state["needs_rerun"] = False

    ingest_res: IngestTenderResult = st.session_state["ingest_result"]
    eval_res: EvaluateTenderResult = st.session_state["eval_result"]

    st.markdown(
        f"**Tender:** `{eval_res.tender_id}` — {eval_res.tender_title} &nbsp;|&nbsp; "
        f"**Bidders:** `{len(vendors)}` &nbsp;|&nbsp; "
        f"**Requirements:** `{len(requirements)}` &nbsp;|&nbsp; "
        f"**Scope Items:** `{len(scope_items)}`",
    )

    tabs = st.tabs(
        [
            "1. Intake & Revisions",
            "2. Technical Matrix & Evidence",
            "3. Commercial Leveling",
            "4. Mandatory Gates & Overrides",
            "5. Vendor & Delivery Intel",
            "6. MCDA, Sensitivity & Audit",
        ]
    )

    with tabs[0]:
        _render_intake_tab(ingest_res)
    with tabs[1]:
        _render_technical_tab(requirements, eval_res)
    with tabs[2]:
        _render_commercial_tab(eval_res)
    with tabs[3]:
        _render_gates_tab(eval_res, requirements)
    with tabs[4]:
        _render_vendor_and_delivery_tab(eval_res)
    with tabs[5]:
        _render_mcda_sensitivity_audit_tab(eval_res)


if __name__ == "__main__":
    main()
