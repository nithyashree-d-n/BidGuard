"""Deterministic sample data generator for BidGuard (FICTIONAL SAMPLE DATA ONLY).

Generates:
1. data/historical_deliveries.csv (matching LeadTimeOracle's load_delivery_records_from_csv schema)
2. data/sample_tender/tender_spec_11kv_switchgear.pdf
3. data/sample_tender/addendum_01_11kv_switchgear.pdf
4. data/sample_tender/bid_vendor_a_apex_switchgear.pdf
5. data/sample_tender/bid_vendor_b_bharat_switchgear.pdf
6. data/sample_tender/bid_vendor_c_crest_power.pdf
7. data/sample_tender/manifest.json

All organizations, GSTINs, tenders, prices, and delivery records are 100% fictional.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import reportlab.rl_config

reportlab.rl_config.useA85 = 0
reportlab.rl_config.pageCompression = 0

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DATA_DIR = Path(__file__).resolve().parent
SAMPLE_TENDER_DIR = DATA_DIR / "sample_tender"
HISTORICAL_CSV_PATH = DATA_DIR / "historical_deliveries.csv"


def generate_historical_deliveries_csv(output_path: Path = HISTORICAL_CSV_PATH) -> int:
    """Create deterministic fictional historical PO-to-delivery records."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "po_date",
        "promised_date",
        "dispatch_date",
        "actual_delivery_date",
        "equipment_category",
        "quantity",
        "origin",
        "destination",
        "vendor",
        "partial_shipment_flag",
    ]

    vendors = [
        ("Apex Switchgear Pvt. Ltd. (Fictional)", "Pune, IN", 0),
        ("Bharat Switchgear Industries (Fictional)", "Vadodara, IN", 12),
        ("Crest Power Equipment Ltd. (Fictional)", "Chennai, IN", 8),
        ("Delta Grid Equipments (Fictional)", "Bengaluru, IN", 5),
    ]
    destinations = [
        "Mumbai Substation",
        "Hyderabad Grid",
        "Ahmedabad Plant",
        "Delhi NCR",
        "Nagpur Depot",
    ]

    rows: list[dict[str, str]] = []

    # 44 completed 11kv_switchgear records (2021-06 to 2025-10) for time-split calibration
    base_po = date(2021, 6, 15)
    for idx in range(44):
        po_date = base_po + timedelta(days=idx * 34)
        vendor_name, origin, vendor_bias = vendors[idx % len(vendors)]
        destination = destinations[idx % len(destinations)]
        qty = float(4 + (idx % 5) * 2)  # 4, 6, 8, 10, 12
        partial = (idx % 4 == 3)
        promised_days = 115 + int(qty * 2)
        # Deterministic realistic delay model with moderate variance
        actual_days = (
            114
            + int(qty * 3)
            + vendor_bias
            + (16 if partial else 0)
            + ((idx * 3) % 9)
        )
        dispatch_days = actual_days - (5 + (idx % 4))
        rows.append(
            {
                "po_date": po_date.isoformat(),
                "promised_date": (po_date + timedelta(days=promised_days)).isoformat(),
                "dispatch_date": (po_date + timedelta(days=dispatch_days)).isoformat(),
                "actual_delivery_date": (po_date + timedelta(days=actual_days)).isoformat(),
                "equipment_category": "11kv_switchgear",
                "quantity": str(int(qty)),
                "origin": origin,
                "destination": destination,
                "vendor": vendor_name,
                "partial_shipment_flag": "true" if partial else "false",
            }
        )

    # 2 open/undelivered 11kv_switchgear POs (excluded cleanly by LeadTimeOracle)
    for idx in range(2):
        po_date = date(2025, 11, 10 + idx * 15)
        vendor_name, origin, _ = vendors[idx]
        rows.append(
            {
                "po_date": po_date.isoformat(),
                "promised_date": (po_date + timedelta(days=130)).isoformat(),
                "dispatch_date": "",
                "actual_delivery_date": "",
                "equipment_category": "11kv_switchgear",
                "quantity": "8",
                "origin": origin,
                "destination": destinations[idx],
                "vendor": vendor_name,
                "partial_shipment_flag": "false",
            }
        )

    # 10 distribution_transformer records for secondary category coverage
    base_dt = date(2023, 2, 1)
    for idx in range(10):
        po_date = base_dt + timedelta(days=idx * 60)
        qty = float(2 + (idx % 3) * 2)
        promised_days = 135 + int(qty * 4)
        actual_days = 145 + int(qty * 5) + ((idx * 11) % 21)
        rows.append(
            {
                "po_date": po_date.isoformat(),
                "promised_date": (po_date + timedelta(days=promised_days)).isoformat(),
                "dispatch_date": (po_date + timedelta(days=actual_days - 6)).isoformat(),
                "actual_delivery_date": (po_date + timedelta(days=actual_days)).isoformat(),
                "equipment_category": "distribution_transformer",
                "quantity": str(int(qty)),
                "origin": "Bhopal, IN",
                "destination": destinations[(idx + 1) % len(destinations)],
                "vendor": "Delta Grid Equipments (Fictional)",
                "partial_shipment_flag": "false",
            }
        )

    # 6 power_transformer records (below threshold -> triggers industry prior fallback)
    base_pt = date(2023, 6, 1)
    for idx in range(6):
        po_date = base_pt + timedelta(days=idx * 95)
        actual_days = 290 + (idx * 15)
        rows.append(
            {
                "po_date": po_date.isoformat(),
                "promised_date": (po_date + timedelta(days=270)).isoformat(),
                "dispatch_date": (po_date + timedelta(days=actual_days - 10)).isoformat(),
                "actual_delivery_date": (po_date + timedelta(days=actual_days)).isoformat(),
                "equipment_category": "power_transformer",
                "quantity": "1",
                "origin": "Vadodara, IN",
                "destination": "Mumbai Substation",
                "vendor": "Crest Power Equipment Ltd. (Fictional)",
                "partial_shipment_flag": "false",
            }
        )

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "banner": ParagraphStyle(
            "Banner",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            textColor=colors.HexColor("#7F1D1D"),
            backColor=colors.HexColor("#FEE2E2"),
            borderPadding=4,
            spaceAfter=6,
        ),
        "title": ParagraphStyle(
            "TitleCustom",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            textColor=colors.HexColor("#111827"),
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "H2Custom",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            textColor=colors.HexColor("#1F2937"),
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1F2937"),
            spaceAfter=4,
        ),
        "mono": ParagraphStyle(
            "MonoCustom",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=7.5,
            leading=10.5,
            textColor=colors.HexColor("#111827"),
            spaceAfter=4,
        ),
    }


def _styled_table(data: list[list[str]], col_widths: list[float]) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5E7EB")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111827")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9CA3AF")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _make_footer_callback(doc_label: str, skip_last_page: bool = False):
    def _on_page(canvas, doc) -> None:
        if skip_last_page and doc.page == 3:
            return
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#4B5563"))
        canvas.drawString(18 * mm, 12 * mm, f"{doc_label} • FICTIONAL SAMPLE DATA")
        canvas.drawRightString(192 * mm, 12 * mm, f"Page {doc.page}")
        canvas.restoreState()

    return _on_page


def _build_pdf(
    path: Path,
    story: list[Any],
    doc_label: str,
    *,
    skip_last_page_footer: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=doc_label,
        author="BidGuard Sample Data Generator (Fictional)",
    )
    cb = _make_footer_callback(doc_label, skip_last_page=skip_last_page_footer)
    doc.build(story, onFirstPage=cb, onLaterPages=cb)


def _generate_tender_spec_pdf(path: Path) -> None:
    st = _styles()
    story = [
        Paragraph("FICTIONAL SAMPLE TENDER - FOR BIDGUARD DEMONSTRATION ONLY", st["banner"]),
        Paragraph("TENDER SPECIFICATION: 11kV METAL-CLAD VCB SWITCHGEAR", st["title"]),
        Paragraph(
            "Tender ID: TND-SAMPLE-11KV-2026-001 • Rev A • Issue Date: 2026-01-15 • "
            "Target Delivery Date: 2026-08-15 • Currency: INR",
            st["body"],
        ),
        Paragraph(
            "Issuing Authority: Western Grid Utilities Corp. (Fictional Entity) • "
            "Project: 33/11kV Urban Distribution Substation Upgrade",
            st["body"],
        ),
        Paragraph("1. Technical Requirements Matrix", st["h2"]),
        Paragraph(
            "REQ-IEC-62271: Switchgear panels shall be type-tested per IEC 62271-200 for "
            "31.5 kA 3-second short-time withstand current and internal arc classification "
            "IAC AFLR 31.5 kA 1s. Valid CPRI/ASTA/ERDA type test certificates are mandatory.",
            st["body"],
        ),
        Paragraph(
            "REQ-IP4X: Enclosure ingress protection shall be minimum IP4X for outer "
            "enclosure and IP2X between internal compartments per IEC 60529.",
            st["body"],
        ),
        Paragraph(
            "REQ-RELAYS: Numerical protection and control relays shall natively support "
            "IEC 61850 Edition 2 communication protocol with dual redundant fiber-optic Ethernet ports.",
            st["body"],
        ),
        Paragraph(
            "REQ-FAT: Factory Acceptance Test (FAT) witnessed by Buyer's representative "
            "shall be included in vendor base scope prior to dispatch.",
            st["body"],
        ),
        Paragraph(
            "REQ-WARRANTY: Minimum defect liability and warranty period shall be 24 months "
            "from commissioning or 30 months from dispatch, whichever is earlier.",
            st["body"],
        ),
        PageBreak(),
        Paragraph("2. Commercial Scope & Bill of Quantities (BOQ)", st["h2"]),
        Paragraph(
            "| Scope Code | Description | Unit | Qty | Notes |<br/>"
            "| SC-PANELS | 11kV 1250A/630A 31.5kA Metal-Clad VCB Panels | LOT | 1 | 12 Panels |<br/>"
            "| SC-RELAYS | Numerical Protection Relay Suite (IEC 61850) | LOT | 1 | Dual Fiber |<br/>"
            "| SC-FAT | Factory Acceptance Test & Type Test Dossier | LOT | 1 | Witnessed |<br/>"
            "| SC-FREIGHT | Inland Freight, Transit Insurance & Delivery | LOT | 1 | DDP Site |<br/>"
            "| SC-COMM | Site Erection Supervision, Testing & Commissioning | LOT | 1 | Mandatory |",
            st["mono"],
        ),
    ]
    _build_pdf(path, story, "TND-SAMPLE-11KV-2026-001 Rev A")


def _generate_addendum_pdf(path: Path) -> None:
    st = _styles()
    story = [
        Paragraph("FICTIONAL SAMPLE TENDER - ADDENDUM NO. 1", st["banner"]),
        Paragraph("ADDENDUM NO. 1 TO TENDER TND-SAMPLE-11KV-2026-001", st["title"]),
        Paragraph(
            "Addendum No. 1 • Rev B • Issue Date: 2026-02-05 • "
            "Reference: tender_spec_11kv_switchgear.pdf (Rev A)",
            st["body"],
        ),
        Paragraph("1. Summary of Amendments", st["h2"]),
        Paragraph(
            "Amends Clause REQ-IEC-62271: Both 1250A incomer panels and 630A outgoing feeder "
            "panels shall carry valid CPRI, ERDA, or ASTA type test certificates for 31.5 kA "
            "3-second short-time withstand and IAC AFLR 31.5 kA 1s internal arc rating.",
            st["body"],
        ),
        Paragraph(
            "Modifies Clause REQ-WARRANTY: Minimum defect liability period remains 24 months "
            "from successful site commissioning (or 30 months from dispatch). Bid submission "
            "deadline is extended to 2026-02-25.",
            st["body"],
        ),
        Paragraph(
            "Supersedes Clause SC-COMM: Site Erection Supervision, Testing & Commissioning "
            "(SC-COMM) is mandatory in the base bid price. Unpriced or excluded commissioning "
            "will be normalized with risk adjustment.",
            st["body"],
        ),
    ]
    _build_pdf(path, story, "TND-SAMPLE-11KV-2026-001 Addendum No. 1")


def _generate_vendor_a_pdf(path: Path) -> None:
    st = _styles()
    story = [
        Paragraph("FICTIONAL BIDDER RESPONSE - APEX SWITCHGEAR PVT. LTD. (FICTIONAL)", st["banner"]),
        Paragraph("TECHNO-COMMERCIAL BID: APEX SWITCHGEAR PVT. LTD. (FICTIONAL)", st["title"]),
        Paragraph(
            "Tender ID: TND-SAMPLE-11KV-2026-001 • Vendor ID: V-APEX • "
            "GSTIN: 27AABCA0001F1Z5 (Fictional) • Issue Date: 2026-02-18 • Currency: INR",
            st["body"],
        ),
        Paragraph("1. Technical Compliance Matrix", st["h2"]),
        Paragraph(
            "| Requirement | Status | Bidder Compliance Statement |<br/>"
            "| REQ-IEC-62271 | Compliant | Complies IEC 62271-200 31.5 kA 3s IAC AFLR (CPRI-FICT-2025-118). |<br/>"
            "| REQ-IP4X | Compliant | Complies IP4X outer enclosure & IP2X internal per IEC 60529. |<br/>"
            "| REQ-RELAYS | Compliant | Complies IEC 61850 Ed.2 relays with dual fiber Ethernet ports. |<br/>"
            "| REQ-FAT | Compliant | Complies; witnessed FAT at Pune works included in base scope. |<br/>"
            "| REQ-WARRANTY | Compliant | Complies 24 months from commissioning / 30 months from dispatch. |",
            st["mono"],
        ),
        PageBreak(),
        Paragraph("2. Commercial Price Schedule (INR)", st["h2"]),
        Paragraph(
            "Delivery Terms: DDP Project Site. GST @ 18% extra as applicable. "
            "Base Bid Total: INR 17,800,000.",
            st["body"],
        ),
        Paragraph(
            "| Scope Code | Description | Price (INR) | Scope Status |<br/>"
            "| SC-PANELS | 11kV VCB Switchgear Panels (12 Nos) | INR 14,500,000 | Included |<br/>"
            "| SC-RELAYS | Numerical Relay Suite (IEC 61850) | INR 1,850,000 | Included |<br/>"
            "| SC-FAT | Factory Acceptance Test | INR 350,000 | Included |<br/>"
            "| SC-FREIGHT | Inland Freight & Insurance (DDP) | INR 420,000 | Included |<br/>"
            "| SC-COMM | Site Testing & Commissioning | INR 680,000 | Included |",
            st["mono"],
        ),
    ]
    _build_pdf(path, story, "Bid - Apex Switchgear Pvt. Ltd. (Fictional)")


def _generate_vendor_b_pdf(path: Path) -> None:
    st = _styles()
    story = [
        Paragraph("FICTIONAL BIDDER RESPONSE - BHARAT SWITCHGEAR INDUSTRIES (FICTIONAL)", st["banner"]),
        Paragraph("TECHNO-COMMERCIAL BID: BHARAT SWITCHGEAR INDUSTRIES (FICTIONAL)", st["title"]),
        Paragraph(
            "Tender ID: TND-SAMPLE-11KV-2026-001 • Vendor ID: V-BHARAT • "
            "GSTIN: 24AABCB0002F1Z2 (Fictional) • Issue Date: 2026-02-20 • Currency: INR",
            st["body"],
        ),
        Paragraph("1. Technical Compliance & Clarifications", st["h2"]),
        Paragraph(
            "| Requirement | Status | Bidder Compliance Statement |<br/>"
            "| REQ-IEC-62271 | Compliant | Complies IEC 62271-200 31.5 kA 3s IAC AFLR (ERDA-FICT-2024-772). |<br/>"
            "| REQ-IP4X | Compliant | Complies with IP4X outer enclosure protection per IEC 60529. |<br/>"
            "| REQ-RELAYS | Exception | Comply with exception: Modbus base; IEC 61850 Alternate INR 450,000. |<br/>"
            "| REQ-FAT | Conditional | FAT at Vadodara works included; Buyer witness travel by Buyer. |<br/>"
            "| REQ-WARRANTY | Conditional | Conditional: 18 months dispatch; 24 months subject to AMC contract. |",
            st["mono"],
        ),
        PageBreak(),
        Paragraph("2. Commercial Price Schedule (INR)", st["h2"]),
        Paragraph(
            "Delivery Terms: Ex-Works (EXW) Vadodara. Taxes extra (GST 18% excluded). "
            "Base Bid Total: INR 15,950,000.",
            st["body"],
        ),
        Paragraph(
            "| Scope Code | Description | Price (INR) | Scope Status |<br/>"
            "| SC-PANELS | 11kV VCB Switchgear Panels (12 Nos) | INR 14,200,000 | Included |<br/>"
            "| SC-RELAYS | Protection Relays (Modbus Base) | INR 1,450,000 | Alternate |<br/>"
            "| SC-FAT | Factory Acceptance Test | INR 300,000 | Included |<br/>"
            "| SC-FREIGHT | Inland Freight & Insurance | Excluded | Excluded (by Buyer) |<br/>"
            "| SC-COMM | Site Testing & Commissioning | TBA | Unpriced |",
            st["mono"],
        ),
    ]
    _build_pdf(path, story, "Bid - Bharat Switchgear Industries (Fictional)")


def _make_scanned_appendix_image() -> io.BytesIO:
    """Create a deterministic synthetic scanned-page PNG for quality-gate demonstration."""
    img = Image.new("RGB", (520, 680), color=(248, 247, 243))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 500, 660], outline=(180, 180, 175), width=2)
    draw.text((40, 45), "ANNEXURE-C (FICTIONAL SCANNED CERTIFICATE)", fill=(60, 60, 60))
    draw.text((40, 80), "Sample Visual-Review Page - Low Selectable Text", fill=(90, 90, 90))
    draw.line([(40, 105), (480, 105)], fill=(160, 160, 160), width=1)
    for y in range(135, 580, 28):
        draw.line([(40, y), (460 - (y % 70), y)], fill=(205, 205, 200), width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _generate_vendor_c_pdf(path: Path) -> None:
    st = _styles()
    scan_buf = _make_scanned_appendix_image()
    story = [
        Paragraph("FICTIONAL BIDDER RESPONSE - CREST POWER EQUIPMENT LTD. (FICTIONAL)", st["banner"]),
        Paragraph("TECHNO-COMMERCIAL BID: CREST POWER EQUIPMENT LTD. (FICTIONAL)", st["title"]),
        Paragraph(
            "Tender ID: TND-SAMPLE-11KV-2026-001 • Vendor ID: V-CREST • "
            "GSTIN: 33AABCC0003F1Z9 (Fictional) • Issue Date: 2026-02-21 • Currency: INR",
            st["body"],
        ),
        Paragraph("1. Technical Compliance Matrix", st["h2"]),
        Paragraph(
            "| Requirement | Status | Bidder Compliance Statement |<br/>"
            "| REQ-IEC-62271 | Non-Compliant | Does not comply 31.5 kA 3s IAC AFLR; tested only to 25 kA 3s. |<br/>"
            "| REQ-IP4X | Compliant | Complies with IP4X enclosure protection per IEC 60529. |<br/>"
            "| REQ-RELAYS | Compliant | Complies with IEC 61850 Edition 2 numerical relay requirement. |<br/>"
            "| REQ-FAT | Compliant | Complies; FAT included at Chennai works prior to dispatch. |<br/>"
            "| REQ-WARRANTY | Compliant | Complies with 24 months warranty from date of commissioning. |",
            st["mono"],
        ),
        PageBreak(),
        Paragraph("2. Commercial Price Schedule (INR)", st["h2"]),
        Paragraph(
            "Delivery Terms: DDP Site. GST @ 18% extra. Base Bid Total: INR 17,100,000.",
            st["body"],
        ),
        Paragraph(
            "| Scope Code | Description | Price (INR) | Scope Status |<br/>"
            "| SC-PANELS | 11kV VCB Switchgear Panels (25 kA) | INR 13,900,000 | Included |<br/>"
            "| SC-RELAYS | Numerical Relay Suite (IEC 61850) | INR 1,800,000 | Included |<br/>"
            "| SC-FAT | Factory Acceptance Test | INR 320,000 | Included |<br/>"
            "| SC-FREIGHT | Inland Freight & Insurance | INR 430,000 | Included |<br/>"
            "| SC-COMM | Site Testing & Commissioning | INR 650,000 | Conditional (Subject to Buyer crane) |",
            st["mono"],
        ),
        PageBreak(),
        # Page 3: Intentional low-text / scanned image appendix without page number
        RLImage(scan_buf, width=155 * mm, height=200 * mm),
    ]
    _build_pdf(
        path,
        story,
        "Bid - Crest Power Equipment Ltd. (Fictional)",
        skip_last_page_footer=True,
    )


def generate_manifest(output_path: Path) -> None:
    manifest = {
        "fictional_notice": "All tender details, vendors, GSTINs, and figures are 100% fictional sample data.",
        "tender": {
            "tender_id": "TND-SAMPLE-11KV-2026-001",
            "title": "11kV Metal-Clad VCB Switchgear Package (FICTIONAL SAMPLE)",
            "currency": "INR",
            "equipment_category": "11kv_switchgear",
            "target_delivery_date": "2026-08-15",
            "tax_config": {"tax_rate_pct": 18.0},
            "rate_card": {
                "freight_rate_per_km_ton": 12.0,
                "commissioning_day_rate_inr": 25000.0,
            },
        },
        "vendors": [
            {
                "vendor_id": "V-APEX",
                "name": "Apex Switchgear Pvt. Ltd. (Fictional)",
                "gstin": "27AABCA0001F1Z5",
                "base_bid_amount": 17800000.0,
                "currency": "INR",
            },
            {
                "vendor_id": "V-BHARAT",
                "name": "Bharat Switchgear Industries (Fictional)",
                "gstin": "24AABCB0002F1Z2",
                "base_bid_amount": 15950000.0,
                "currency": "INR",
            },
            {
                "vendor_id": "V-CREST",
                "name": "Crest Power Equipment Ltd. (Fictional)",
                "gstin": "33AABCC0003F1Z9",
                "base_bid_amount": 17100000.0,
                "currency": "INR",
            },
        ],
        "requirements": [
            {
                "requirement_id": "REQ-1",
                "code": "REQ-IEC-62271",
                "title": "IEC 62271-200 31.5kA Type Test & IAC AFLR",
                "description": "Switchgear panels shall be type-tested per IEC 62271-200 at 31.5 kA 3s and IAC AFLR 31.5 kA 1s.",
                "category_tier": "CRITICAL_SAFETY_STATUTORY",
                "is_hard_gate": True,
            },
            {
                "requirement_id": "REQ-2",
                "code": "REQ-IP4X",
                "title": "IP4X Enclosure Ingress Protection",
                "description": "Enclosure ingress protection shall be minimum IP4X per IEC 60529.",
                "category_tier": "PERFORMANCE",
                "is_hard_gate": False,
            },
            {
                "requirement_id": "REQ-3",
                "code": "REQ-RELAYS",
                "title": "IEC 61850 Edition 2 Numerical Relays",
                "description": "Numerical protection relays shall support IEC 61850 Edition 2 with dual fiber-optic Ethernet ports.",
                "category_tier": "PERFORMANCE",
                "is_hard_gate": False,
            },
            {
                "requirement_id": "REQ-4",
                "code": "REQ-FAT",
                "title": "Witnessed Factory Acceptance Test",
                "description": "Factory Acceptance Test witnessed by Buyer representative shall be included.",
                "category_tier": "DOCUMENTATION",
                "is_hard_gate": False,
            },
            {
                "requirement_id": "REQ-5",
                "code": "REQ-WARRANTY",
                "title": "24-Month Commissioning Warranty",
                "description": "Minimum 24 months warranty from commissioning or 30 months from dispatch.",
                "category_tier": "STRUCTURAL_ESSENTIAL",
                "is_hard_gate": False,
            },
        ],
        "scope_items": [
            {
                "scope_item_id": "SC-1",
                "code": "SC-PANELS",
                "description": "11kV VCB Switchgear Panels (12 Nos)",
                "unit": "LOT",
                "estimated_qty": 1.0,
                "default_rate": 14500000.0,
            },
            {
                "scope_item_id": "SC-2",
                "code": "SC-RELAYS",
                "description": "Numerical Protection Relay Suite (IEC 61850)",
                "unit": "LOT",
                "estimated_qty": 1.0,
                "default_rate": 1850000.0,
            },
            {
                "scope_item_id": "SC-3",
                "code": "SC-FAT",
                "description": "Factory Acceptance Test",
                "unit": "LOT",
                "estimated_qty": 1.0,
                "default_rate": 350000.0,
            },
            {
                "scope_item_id": "SC-4",
                "code": "SC-FREIGHT",
                "description": "Inland Freight and Transit Insurance",
                "unit": "LOT",
                "estimated_qty": 1.0,
                "default_rate": 450000.0,
            },
            {
                "scope_item_id": "SC-5",
                "code": "SC-COMM",
                "description": "Site Testing and Commissioning",
                "unit": "LOT",
                "estimated_qty": 1.0,
                "default_rate": 680000.0,
            },
        ],
        "documents": [
            {
                "filename": "tender_spec_11kv_switchgear.pdf",
                "doc_role": "tender_spec",
                "vendor_id": None,
            },
            {
                "filename": "addendum_01_11kv_switchgear.pdf",
                "doc_role": "addendum",
                "vendor_id": None,
            },
            {
                "filename": "bid_vendor_a_apex_switchgear.pdf",
                "doc_role": "vendor_bid",
                "vendor_id": "V-APEX",
            },
            {
                "filename": "bid_vendor_b_bharat_switchgear.pdf",
                "doc_role": "vendor_bid",
                "vendor_id": "V-BHARAT",
            },
            {
                "filename": "bid_vendor_c_crest_power.pdf",
                "doc_role": "vendor_bid",
                "vendor_id": "V-CREST",
            },
        ],
    }
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    csv_count = generate_historical_deliveries_csv(HISTORICAL_CSV_PATH)
    _generate_tender_spec_pdf(SAMPLE_TENDER_DIR / "tender_spec_11kv_switchgear.pdf")
    _generate_addendum_pdf(SAMPLE_TENDER_DIR / "addendum_01_11kv_switchgear.pdf")
    _generate_vendor_a_pdf(SAMPLE_TENDER_DIR / "bid_vendor_a_apex_switchgear.pdf")
    _generate_vendor_b_pdf(SAMPLE_TENDER_DIR / "bid_vendor_b_bharat_switchgear.pdf")
    _generate_vendor_c_pdf(SAMPLE_TENDER_DIR / "bid_vendor_c_crest_power.pdf")
    generate_manifest(SAMPLE_TENDER_DIR / "manifest.json")
    print(f"Generated {csv_count} historical delivery rows at {HISTORICAL_CSV_PATH}")
    print(f"Generated 5 sample PDFs and manifest.json in {SAMPLE_TENDER_DIR}")


if __name__ == "__main__":
    main()
