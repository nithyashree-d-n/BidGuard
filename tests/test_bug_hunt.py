"""Expected-behaviour tests. A failure here is a real product bug, not a broken test."""

from __future__ import annotations

from pathlib import Path

import pytest

from bidguard.agents.bid_leveler import BidLeveler, _parse_amount_and_currency
from bidguard.intake.parser import DocumentIntakeParser
from bidguard.intake.revision import detect_revision_metadata
from bidguard.knowledge.models import (
    MaterialityTier, NLILabel, Requirement, ScopeItem, ScopeState, Tender, Vendor,
)
from bidguard.knowledge.store import KnowledgeStore
from bidguard.mcp_server.server import call_tool
from bidguard.pipeline import BidGuardPipeline
from bidguard.verification.nli import NLIClassifier
from bidguard.verification.retriever import RetrievedPassage
from tests.test_system_end_to_end import sample  # noqa: F401 - shared fixture

TENDER = {"tender_id": "T1", "title": "Panels", "currency": "INR"}
VENDORS = [{"vendor_id": "V1", "name": "One", "base_bid_amount": 100.0}]
REQS = [{"requirement_id": "R1", "code": "REQ-IEC", "title": "IEC 62271 type test",
         "category_tier": "STRUCTURAL_ESSENTIAL", "is_hard_gate": True}]
ITEMS = [{"scope_item_id": "S1", "code": "SC-PANEL", "description": "Switchgear Panels",
          "default_rate": 10.0}]
BID = ("REQ-IEC: Complies with IEC 62271 type test.\n\n"
       "| Scope Code | Description | Price (INR) | Scope Status |\n"
       "| SC-PANEL | Switchgear Panels | 100 | Included |\n")


def _classify(text: str):
    req = Requirement(requirement_id="R1", tender_id="T1", code="REQ-IEC",
                      title="IEC 62271 type test", category_tier=MaterialityTier.STRUCTURAL_ESSENTIAL)
    return NLIClassifier().classify(req, RetrievedPassage(
        chunk_id="c", doc_version_id="d", vendor_id="V1", page_number=1, char_start=0,
        char_end=len(text), text=text, bm25_score=1, semantic_score=1, hybrid_score=1))


def _write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


# --- Evidence from one table row must not decide another row -----------------

@pytest.mark.parametrize("code", ["SC-PANELS", "SC-FAT"])
def test_sample_bharat_priced_included_items_stay_included(sample, code):
    bid = next(r for r in sample[1].bid_leveling.results if r.vendor_id == "V-BHARAT")
    assert next(m for m in bid.scope_mappings if m.code == code).scope_state == ScopeState.INCLUDED


def test_sample_bharat_is_not_charged_twice_for_panels(sample):
    bid = next(r for r in sample[1].bid_leveling.results if r.vendor_id == "V-BHARAT")
    assert bid.known_scope_adjustments < 14_500_000


def test_sample_bharat_compliant_safety_requirement_passes(sample):
    m = next(m for m in sample[1].spec_guard.vendor_matrices if m.vendor_id == "V-BHARAT")
    assert next(e for e in m.evaluations if e.code == "REQ-IEC-62271").verdict.value == "PASS_GATES"


def test_sample_crest_failure_does_not_taint_other_requirements(sample):
    m = next(m for m in sample[1].spec_guard.vendor_matrices if m.vendor_id == "V-CREST")
    assert next(e for e in m.evaluations if e.code == "REQ-FAT").verdict.value == "PASS_GATES"


def test_sample_apex_relay_price_is_found(sample):
    bid = next(r for r in sample[1].bid_leveling.results if r.vendor_id == "V-APEX")
    relay = next(m for m in bid.scope_mappings if m.code == "SC-RELAYS")
    assert relay.quoted_amount == 1_850_000


def test_sample_standard_number_is_not_read_as_a_measurement(sample):
    m = next(m for m in sample[1].spec_guard.vendor_matrices if m.vendor_id == "V-APEX")
    relay = next(e for e in m.evaluations if e.code == "REQ-RELAYS")
    assert relay.quoted_numeric_value != 61850


def test_sample_fully_compliant_bidder_gets_full_technical_marks(sample):
    m = next(m for m in sample[1].spec_guard.vendor_matrices if m.vendor_id == "V-APEX")
    assert [e.code for e in m.evaluations if e.verdict.value != "PASS_GATES"] == []


def test_citation_offsets_point_at_the_quote(sample):
    pages = {(d.document.doc_version_id, p.page_number): p.text_content
             for d in sample[0].parsed_documents for p in d.pages}
    wrong = [c.quote_text[:60] for c in sample[1].citations
             if pages[c.doc_version_id, c.page_number][c.char_start:c.char_end] != c.quote_text]
    assert wrong == []


# --- Meaning of common bid wording ------------------------------------------

@pytest.mark.parametrize("text", [
    "REQ-IEC: We cannot comply with the IEC 62271 type test.",
    "REQ-IEC: We are unable to meet the IEC 62271 type test.",
    "REQ-IEC: Our panels fail the IEC 62271 type test.",
    "REQ-IEC: IEC 62271 type test is not available.",
    "REQ-IEC: Panels have not been type tested to IEC 62271.",
    "REQ-IEC: No IEC 62271 type test has been done.",
    "REQ-IEC: Does not meet the IEC 62271 type test.",
])
def test_refusals_are_never_supported(text):
    assert _classify(text).label != NLILabel.SUPPORTED


def test_plain_refusal_is_contradicted():
    assert _classify("REQ-IEC: Does not comply with IEC 62271 type test.").label == NLILabel.CONTRADICTED


def test_restating_the_requirement_is_not_proof():
    assert _classify("The tender asks for an IEC 62271 type test.").label != NLILabel.SUPPORTED


@pytest.mark.parametrize("text", [
    "REQ-IEC: We comply with IEC 62271 type test without any deviation.",
    "REQ-IEC: IEC 62271 type test certificate supplied; inspection witnessed by the buyer.",
])
def test_full_compliance_is_supported(text):
    assert _classify(text).label == NLILabel.SUPPORTED


# --- Prices ------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("INR 14,500,000", 14_500_000), ("Rs. 1,45,00,000", 14_500_000), ("$ 1,200.50", 1200.5),
    ("INR 1.45 Crore", 14_500_000), ("Rs. 5 Lakh", 500_000), ("USD 2 million", 2_000_000),
])
def test_price_text(text, expected):
    assert _parse_amount_and_currency(text)[0] == expected


def test_code_prefix_does_not_match_longer_code(tmp_path):
    doc = DocumentIntakeParser().parse_file(_write(
        tmp_path / "b.txt",
        "| Scope Code | Description | Price (INR) |\n| SC-10 | Cable | 999 |\n| SC-1 | Pump | 111 |\n"),
        "T1", "vendor_bid", "V1")
    result = BidLeveler().level_vendor(
        Tender(**TENDER), Vendor(tender_id="T1", **VENDORS[0]),
        [ScopeItem(scope_item_id="S1", tender_id="T1", code="SC-1", description="Pump"),
         ScopeItem(scope_item_id="S10", tender_id="T1", code="SC-10", description="Cable")], [doc])
    assert result.scope_mappings[0].quoted_amount == 111


# --- Revisions ---------------------------------------------------------------

@pytest.mark.parametrize("text", ["Annual revenue INR 5 crore", "Please review the offer",
                                  "Reverse power relay included"])
def test_ordinary_words_are_not_revisions(text):
    assert detect_revision_metadata(text).revision_label is None


def test_real_revision_is_found():
    assert detect_revision_metadata("Revision: Rev A").revision_label is not None


def test_word_revenue_does_not_discard_the_price_bid(tmp_path):
    docs = DocumentIntakeParser().ingest_package("T1", [
        {"path": _write(tmp_path / "price.txt", "SC-PANEL included."), "doc_role": "vendor_bid", "vendor_id": "V1"},
        {"path": _write(tmp_path / "profile.txt", "Our revenue grew."), "doc_role": "vendor_bid", "vendor_id": "V1"}])
    assert not any(d.document.is_superseded for d in docs)


# --- Saved database + MCP tools ----------------------------------------------

def _ingest(tmp_path, text=BID):
    db = str(tmp_path / "x.db")
    path = _write(tmp_path / "bid.txt", text)
    out = call_tool("ingest_tender_package", {
        "tender": TENDER, "vendors": VENDORS, "requirements": REQS, "scope_items": ITEMS,
        "files": [{"path": path, "doc_role": "vendor_bid", "vendor_id": "V1"}], "db_path": db})
    assert out["status"] == "ok"
    return db, path


@pytest.mark.parametrize("tool", ["level_bids", "check_compliance", "score_vendor", "evaluate_tender_package"])
def test_mcp_tools_work_from_saved_db_with_tables(tmp_path, tool):
    db, _ = _ingest(tmp_path)
    assert call_tool(tool, {"tender": "T1", "db_path": db})


@pytest.mark.parametrize("tool", ["level_bids", "check_compliance"])
def test_mcp_tools_work_from_saved_db_without_tables(tmp_path, tool):
    db, _ = _ingest(tmp_path, "REQ-IEC: Complies with IEC 62271 type test.")
    assert call_tool(tool, {"tender": "T1", "db_path": db})


@pytest.mark.parametrize("tool", ["level_bids", "check_compliance"])
def test_mcp_tools_accept_new_file_and_fresh_db(tmp_path, tool):
    path = _write(tmp_path / "bid.txt", BID)
    assert call_tool(tool, {"tender": TENDER, "vendors": VENDORS, "requirements": REQS,
                            "scope_items": ITEMS, "files_by_vendor": {"V1": [path]},
                            "db_path": str(tmp_path / "new.db")})


def test_mcp_human_override_as_json(tmp_path):
    path = _write(tmp_path / "bid.txt", "REQ-IEC: Does not comply with IEC 62271 type test.")
    out = call_tool("evaluate_tender_package", {
        "tender": TENDER, "vendors": VENDORS, "requirements": REQS, "scope_items": ITEMS,
        "files_by_vendor": {"V1": [path]},
        "human_overrides": [{"override_id": "o", "vendor_id": "V1", "previous_verdict": "FAIL_GATES",
                             "new_verdict": "CONDITIONAL", "override_by": "me", "reason": "r"}]})
    assert out["gate_summary"]["eligible_vendor_ids"] == ["V1"]


def test_mcp_old_bid_revision_is_ignored(tmp_path):
    a = _write(tmp_path / "bid_a.txt", "Rev A\nREQ-IEC: Does not comply with IEC 62271 type test.")
    b = _write(tmp_path / "bid_b.txt", "Rev B\nREQ-IEC: Complies with IEC 62271 type test.")
    out = call_tool("check_compliance", {"tender": TENDER, "vendors": VENDORS, "requirements": REQS,
                                        "files_by_vendor": {"V1": [a, b]}})
    assert out["vendor_matrices"][0]["evaluations"][0]["verdict"] == "PASS_GATES"


def _ingest_pipeline(store, tender, vendors, files):
    return BidGuardPipeline(store=store).ingest_tender_package(tender, files, vendors=vendors, store=store)


def test_two_bidders_with_identical_files_stay_separate(tmp_path):
    store = KnowledgeStore(tmp_path / "a.db")
    vs = [Vendor(vendor_id=v, tender_id="T1", name=v) for v in ("V1", "V2")]
    files = [{"path": _write(tmp_path / f"{v}.txt", "Same boilerplate"), "doc_role": "vendor_bid",
              "vendor_id": v} for v in ("V1", "V2")]
    _ingest_pipeline(store, Tender(**TENDER), vs, files)
    assert len(store.list_documents("T1", vendor_id="V2")) == 1


def test_same_vendor_can_bid_on_two_tenders(tmp_path):
    store = KnowledgeStore(tmp_path / "a.db")
    for tid in ("T1", "T2"):
        _ingest_pipeline(store, Tender(tender_id=tid, title=tid),
                         [Vendor(vendor_id="V1", tender_id=tid, name="One")], [])
    assert len(store.list_vendors("T2")) == 1


def test_corrected_bid_price_is_saved_on_reingest(tmp_path):
    store = KnowledgeStore(tmp_path / "a.db")
    for price in (100.0, 90.0):
        _ingest_pipeline(store, Tender(**TENDER),
                         [Vendor(vendor_id="V1", tender_id="T1", name="One", base_bid_amount=price)], [])
    assert store.get_vendor("V1").base_bid_amount == 90.0


def test_silent_bidder_fails_hard_gate(tmp_path):
    path = _write(tmp_path / "b.txt", "Thank you for the opportunity.")
    out = call_tool("check_compliance", {"tender": TENDER, "vendors": VENDORS, "requirements": REQS,
                                        "files_by_vendor": {"V1": [path]}})
    assert out["vendor_matrices"][0]["overall_verdict"] == "FAIL_GATES"


def test_manifest_freight_rate_uses_the_name_the_code_reads():
    import json
    root = Path(__file__).resolve().parents[1]
    card = json.loads((root / "data/sample_tender/manifest.json").read_text(encoding="utf-8"))["tender"]["rate_card"]
    assert "freight_rate_per_km_ton" in card


def test_env_prefixed_setting_is_used(monkeypatch):
    from bidguard.core.config import BidGuardSettings
    monkeypatch.setenv("BIDGUARD_TAX_RATE_PCT", "5")
    assert BidGuardSettings().tax_rate_pct == 5


# --- Guards on the fixes: wording and layouts beyond the original failures ---

@pytest.mark.parametrize("text", [
    "REQ-IEC: Complies. Warranty not less than 24 months. IEC 62271 type test supplied.",
    "REQ-IEC: IEC 62271 type test provided at no extra cost.",
    "REQ-IEC: Complies with IEC 62271 type test, price excluding GST.",
    "REQ-IEC: Complies with IEC 62271 type test as per Addendum No. 1.",
])
def test_harmless_negatives_stay_supported(text):
    assert _classify(text).label == NLILabel.SUPPORTED


@pytest.mark.parametrize("text", [
    "REQ-IEC: We don't comply with the IEC 62271 type test.",
    "IEC 62271 type test is listed. This is not included.",
    "REQ-IEC: IEC 62271 type test certificate to be supplied by the buyer.",
])
def test_more_refusals_are_contradicted(text):
    assert _classify(text).label == NLILabel.CONTRADICTED


def test_unrelated_exclusion_sentence_is_ignored():
    assert _classify("Taxes and crane hire are excluded. Complies with IEC 62271 type test."
                     ).label == NLILabel.SUPPORTED


def test_price_scale_in_column_header():
    assert _parse_amount_and_currency("145", unit_hint="INR Lakh", header="Price (INR Lakh)") == (14_500_000, "INR")


@pytest.mark.parametrize("text", ["Rev. 2", "Revision No. 3", "RevA", "Rev B"])
def test_real_revision_forms(text):
    assert detect_revision_metadata(text).revision_label is not None


def test_unpiped_lines_do_not_taint_each_other(tmp_path):
    path = _write(tmp_path / "b.txt", "SC-A Panels supply Included\nSC-B Freight Excluded by Buyer\n")
    doc = DocumentIntakeParser().parse_file(path, "T1", "vendor_bid", "V1")
    res = BidLeveler().level_vendor(
        Tender(**TENDER), Vendor(tender_id="T1", **VENDORS[0]),
        [ScopeItem(scope_item_id=c, tender_id="T1", code=c, description=d)
         for c, d in (("SC-A", "Panels supply"), ("SC-B", "Freight"))], [doc])
    assert [m.scope_state.value for m in res.scope_mappings] == ["INCLUDED", "OWNER_RESPONSIBILITY"]


def test_wrong_enclosure_rating_never_passes(tmp_path):
    path = _write(tmp_path / "b.txt", "REQ-IP4X: Enclosure protection IP2X included.")
    out = call_tool("check_compliance", {
        "tender": TENDER, "vendors": VENDORS, "files_by_vendor": {"V1": [path]},
        "requirements": [{"requirement_id": "R", "code": "REQ-IP4X", "title": "IP4X Enclosure Protection",
                          "category_tier": "PERFORMANCE"}]})
    assert out["vendor_matrices"][0]["evaluations"][0]["verdict"] != "PASS_GATES"


# --- Database and MCP guards --------------------------------------------------

def test_two_tenders_may_reuse_ids_and_do_not_mix(tmp_path):
    db = str(tmp_path / "x.db")
    for tid, word in (("T1", "Complies with"), ("T2", "Does not comply with")):
        path = _write(tmp_path / f"{tid}.txt", f"REQ-IEC: {word} IEC 62271 type test.")
        out = call_tool("evaluate_tender_package", {
            "tender": {"tender_id": tid, "title": tid}, "vendors": VENDORS, "requirements": REQS,
            "scope_items": ITEMS, "files_by_vendor": {"V1": [path]}, "db_path": db})
        assert {c["filename"] for c in out["citations"]} == {f"{tid}.txt"}
    assert out["gate_summary"]["excluded_vendor_ids"] == ["V1"]
    assert len(KnowledgeStore(db).list_requirements("T1")) == 1


def test_single_tool_does_not_erase_saved_price(tmp_path):
    db, _ = _ingest(tmp_path)
    call_tool("check_compliance", {"tender": "T1", "db_path": db,
                                   "vendors": [{"vendor_id": "V1", "name": "One"}]})
    assert KnowledgeStore(db).get_vendor("V1", "T1").base_bid_amount == 100.0


def test_saved_and_fresh_results_agree(tmp_path):
    db, path = _ingest(tmp_path)
    common = {"tender": TENDER, "vendors": VENDORS, "requirements": REQS, "scope_items": ITEMS}
    fresh = call_tool("level_bids", {**common, "files_by_vendor": {"V1": [path]}})
    saved = call_tool("level_bids", {"tender": "T1", "db_path": db})
    assert [m["scope_state"] for m in fresh["results"][0]["scope_mappings"]] == \
           [m["scope_state"] for m in saved["results"][0]["scope_mappings"]]
    assert fresh["results"][0]["evaluated_cost_expected"] == saved["results"][0]["evaluated_cost_expected"]


def test_old_database_is_upgraded_without_losing_data(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript((Path(__file__).parent / "fixtures" / "schema_v1.sql").read_text(encoding="utf-8"))
    con.executescript("""
        INSERT INTO tenders (tender_id,title,created_at) VALUES ('T1','a','1'),('T2','b','2');
        INSERT INTO vendors (vendor_id,tender_id,name,base_bid_amount) VALUES ('V1','T1','One',55);
        INSERT INTO documents (doc_version_id,tender_id,vendor_id,doc_role,filename,sha256,created_at)
          VALUES ('D1','T1','V1','vendor_bid','a','h','1'),('D2','T2','V1','vendor_bid','b','h','1');
        INSERT INTO requirements (requirement_id,tender_id,code,title,category_tier)
          VALUES ('R1','T1','C','t','PERFORMANCE');
        INSERT INTO evidence (evidence_id,doc_version_id,vendor_id,page_number,char_start,char_end,quote_text,normalized_text_hash)
          VALUES ('E1','D1','V1',1,0,1,'q','h');
        INSERT INTO gate_decisions (gate_id,tender_id,vendor_id,requirement_id,verdict,rule_triggered,evidence_id,decided_at)
          VALUES ('G1','T1','V1','R1','PASS_GATES','r','E1','1');
        INSERT INTO audit_events (audit_event_id,tender_id,event_type,actor,created_at) VALUES ('A1','T1','x','y','1');
    """)
    con.close()
    store = KnowledgeStore(db)
    store.init_schema()
    store.init_schema()
    assert store.get_vendor("V1", "T1").base_bid_amount == 55
    assert store.get_vendor("V1", "T2").base_bid_amount == 0  # unknown, never guessed
    assert [d.doc_version_id for d in store.list_documents("T2", vendor_id="V1")] == ["D2"]
    assert store.list_gate_decisions("T1")[0].requirement_id == "R1"
    assert len(store.list_evidence(tender_id="T1")) == len(store.list_audit_events("T1")) == 1
    con = sqlite3.connect(db)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert not any(n.endswith("_v1") for n in names)
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    con.close()


def test_mcp_override_single_object_and_http_schema(tmp_path):
    path = _write(tmp_path / "bid.txt", "REQ-IEC: Does not comply with IEC 62271 type test.")
    out = call_tool("evaluate_tender_package", {
        "tender": TENDER, "vendors": VENDORS, "requirements": REQS, "scope_items": ITEMS,
        "files_by_vendor": {"V1": [path]},
        "human_overrides": {"override_id": "o", "vendor_id": "V1", "previous_verdict": "FAIL_GATES",
                            "new_verdict": "CONDITIONAL", "override_by": "me", "reason": "r"}})
    assert out["audit_bundle"]["human_overrides"][0]["reason"] == "r"


def test_evaluate_ignores_old_revision_and_citations_match_db(tmp_path):
    db = str(tmp_path / "x.db")
    a = _write(tmp_path / "a.txt", "Rev A\n\n" + BID.replace("Complies", "Does not comply"))
    b = _write(tmp_path / "b.txt", "Rev B\n\n" + BID)
    out = call_tool("evaluate_tender_package", {
        "tender": TENDER, "vendors": VENDORS, "requirements": REQS, "scope_items": ITEMS,
        "files_by_vendor": {"V1": [a, b]}, "db_path": db})
    assert out["gate_summary"]["eligible_vendor_ids"] == ["V1"]
    store = KnowledgeStore(db)
    for c in out["citations"]:
        page = store.list_doc_pages(c["doc_version_id"])[c["page_number"] - 1].text_content
        assert page[c["char_start"]:c["char_end"]] == c["quote_text"]


@pytest.mark.parametrize("saved", [True, False])
def test_single_mcp_tools_agree_with_full_evaluation(tmp_path, saved):
    import json
    folder = Path(__file__).resolve().parents[1] / "data" / "sample_tender"
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    args = {k: m[k] for k in ("tender", "vendors", "requirements", "scope_items")}
    files = [{**d, "path": str(folder / d["filename"])} for d in m["documents"]]
    if saved:
        db = str(tmp_path / "s.db")
        call_tool("ingest_tender_package", {**args, "files": files, "db_path": db})
        args = {"tender": m["tender"]["tender_id"], "db_path": db}
    else:
        args["files_by_vendor"] = {f["vendor_id"]: [f["path"]] for f in files if f["vendor_id"]}
    full = call_tool("evaluate_tender_package", args)
    assert {r["vendor_id"]: r["evaluated_cost_expected"] for r in call_tool("level_bids", args)["results"]} == \
        {r["vendor_id"]: r["evaluated_cost_expected"] for r in full["bid_leveling"]["results"]}
    assert {x["vendor_id"]: x["overall_verdict"] for x in call_tool("check_compliance", args)["vendor_matrices"]} == \
        {x["vendor_id"]: x["overall_verdict"] for x in full["spec_guard"]["vendor_matrices"]}
