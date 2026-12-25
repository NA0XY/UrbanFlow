from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "docs" / "urbanflow" / "UrbanFlow_Technical_Handover.docx"
EXPECTED_SOURCES = [
    ROOT / "docs" / "urbanflow" / "01_SYSTEM_OVERVIEW.md",
    ROOT / "docs" / "urbanflow" / "02_DATA_AND_MODEL.md",
    ROOT / "docs" / "urbanflow" / "03_PLATFORM_API_AND_DEPLOYMENT.md",
    ROOT / "docs" / "urbanflow" / "04_HISTORY_AND_DECISIONS.md",
    ROOT / "docs" / "urbanflow" / "05_OPERATIONS_RUNBOOK.md",
    ROOT / "docs" / "urbanflow" / "06_SECURITY_AND_RISK_REGISTER.md",
    ROOT / "docs" / "urbanflow" / "07_TRACEABILITY_MATRIX.md",
    ROOT / "docs" / "urbanflow" / "08_ROADMAP.md",
]


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def validate() -> None:
    if not DOCX.exists() or DOCX.stat().st_size < 20_000:
        fail("handover DOCX is missing or unexpectedly small")

    for source in EXPECTED_SOURCES:
        if not source.exists() or source.stat().st_size < 500:
            fail(f"documentation source missing or unexpectedly small: {source}")

    if not zipfile.is_zipfile(DOCX):
        fail("DOCX is not a valid OOXML ZIP archive")

    with zipfile.ZipFile(DOCX) as archive:
        names = set(archive.namelist())
        required = {
            "word/document.xml",
            "word/styles.xml",
            "word/numbering.xml",
            "word/header1.xml",
            "word/footer1.xml",
        }
        missing = required - names
        if missing:
            fail(f"OOXML parts missing: {sorted(missing)}")

    doc = Document(DOCX)
    if len(doc.paragraphs) < 300:
        fail(f"expected substantial handover content, found {len(doc.paragraphs)} paragraphs")
    if len(doc.tables) < 20:
        fail(f"expected structured tables, found {len(doc.tables)}")

    section = doc.sections[0]
    expected = {
        "page_width": 7772400,
        "page_height": 10058400,
        "top_margin": 914400,
        "bottom_margin": 914400,
        "left_margin": 914400,
        "right_margin": 914400,
    }
    for key, value in expected.items():
        actual = getattr(section, key)
        if actual != value:
            fail(f"{key} expected {value}, found {actual}")

    for table_index, table in enumerate(doc.tables):
        tbl_pr = table._tbl.tblPr
        tbl_w = tbl_pr.find(qn("w:tblW"))
        if tbl_w is None or tbl_w.get(qn("w:type")) != "dxa":
            fail(f"table {table_index} missing fixed DXA width")
        for row in table.rows:
            for cell in row.cells:
                tc_w = cell._tc.get_or_add_tcPr().find(qn("w:tcW"))
                if tc_w is None or tc_w.get(qn("w:type")) != "dxa":
                    fail(f"table {table_index} has cell without fixed DXA width")

    full_text = "\n".join(p.text for p in doc.paragraphs)
    for placeholder in ["TODO", "TBD", "{{", "}}", "PLACEHOLDER"]:
        if placeholder in full_text:
            fail(f"placeholder marker remains: {placeholder}")

    required_phrases = [
        "UrbanFlow",
        "Bengaluru",
        "Cloudflare Worker",
        "Hugging Face",
        "SCS-CN",
        "Technical Handover",
        "2016",
    ]
    for phrase in required_phrases:
        if phrase not in full_text:
            fail(f"required phrase missing: {phrase}")

    print(
        "PASS: UrbanFlow handover structure validated "
        f"({len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables, {DOCX.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    try:
        validate()
    except Exception as exc:
        print(f"FAIL: validator raised {type(exc).__name__}: {exc}")
        sys.exit(1)

