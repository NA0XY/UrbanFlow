from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs" / "urbanflow"
OUTPUT = DOCS_DIR / "UrbanFlow_Technical_Handover.docx"

SOURCE_FILES = [
    "01_SYSTEM_OVERVIEW.md",
    "02_DATA_AND_MODEL.md",
    "03_PLATFORM_API_AND_DEPLOYMENT.md",
    "04_HISTORY_AND_DECISIONS.md",
    "05_OPERATIONS_RUNBOOK.md",
    "06_SECURITY_AND_RISK_REGISTER.md",
    "07_TRACEABILITY_MATRIX.md",
    "08_ROADMAP.md",
]

# compact_reference_guide preset
INK_BLUE = "0B2545"
HEADING_BLUE = "2E74B5"
HEADING_DARK_BLUE = "1F4D78"
MUTED = "667085"
GOLD = "7A5A00"
TABLE_FILL = "E8EEF5"
LIGHT_FILL = "F4F6F9"
WHITE = "FFFFFF"
TABLE_WIDTH_DXA = 9360
TABLE_INDENT_DXA = 120
CELL_MARGINS_DXA = {"top": 80, "bottom": 80, "start": 120, "end": 120}


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.find(qn("w:tcMar"))
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in CELL_MARGINS_DXA.items():
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[int]) -> None:
    total = sum(widths)
    tbl_pr = table._tbl.tblPr
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT

    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(total))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(TABLE_INDENT_DXA))
    tbl_ind.set(qn("w:type"), "dxa")

    grid = table._tbl.tblGrid
    grid_cols = grid.findall(qn("w:gridCol"))
    for idx, width in enumerate(widths):
        grid_cols[idx].set(qn("w:w"), str(width))

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(widths[idx]))
            tc_w.set(qn("w:type"), "dxa")
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)


def set_run_font(
    run,
    *,
    name: str = "Calibri",
    size: float = 11,
    color: str | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    return run


def set_style_font(style, name: str, size: float, color: str | None = None) -> None:
    style.font.name = name
    style._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    style._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    style.font.size = Pt(size)
    if color:
        style.font.color.rgb = RGBColor.from_string(color)


def configure_styles(doc: Document) -> None:
    styles = doc.styles

    normal = styles["Normal"]
    set_style_font(normal, "Calibri", 11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    for name, size, color, before, after in [
        ("Heading 1", 16, HEADING_BLUE, 18, 10),
        ("Heading 2", 13, HEADING_BLUE, 14, 7),
        ("Heading 3", 12, HEADING_DARK_BLUE, 10, 5),
    ]:
        style = styles[name]
        set_style_font(style, "Calibri", size, color)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.0
        style.paragraph_format.keep_with_next = True

    for name in ["List Bullet", "List Number"]:
        style = styles[name]
        set_style_font(style, "Calibri", 11)
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.188)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25

    code = styles.add_style("UrbanFlow Code", 1)
    set_style_font(code, "Consolas", 9, INK_BLUE)
    code.paragraph_format.left_indent = Inches(0.20)
    code.paragraph_format.right_indent = Inches(0.10)
    code.paragraph_format.space_before = Pt(2)
    code.paragraph_format.space_after = Pt(2)
    code.paragraph_format.line_spacing = 1.0

    caption = styles["Caption"]
    set_style_font(caption, "Calibri", 9, MUTED)
    caption.font.italic = True
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(4)


def set_page_geometry(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        section.header_distance = Inches(0.492)
        section.footer_distance = Inches(0.492)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    set_run_font(run, size=9, color=MUTED)
    fld_char_1 = OxmlElement("w:fldChar")
    fld_char_1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char_2 = OxmlElement("w:fldChar")
    fld_char_2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_1)
    run._r.append(instr_text)
    run._r.append(fld_char_2)


def add_running_furniture(doc: Document) -> None:
    for section in doc.sections:
        header = section.header
        header.is_linked_to_previous = False
        p = header.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        set_run_font(
            p.add_run("URBANFLOW  |  TECHNICAL HANDOVER"),
            size=8.5,
            color=MUTED,
            bold=True,
        )

        footer = section.footer
        footer.is_linked_to_previous = False
        p = footer.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        add_page_number(p)


def clean_inline_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("`", "")
    text = text.replace("**", "")
    return text


def add_inline_runs(paragraph, text: str) -> None:
    # Keep rendering deterministic while preserving lightweight emphasis.
    tokens = re.split(r"(`[^`]+`|\*\*[^*]+\*\*)", text)
    for token in tokens:
        if not token:
            continue
        if token.startswith("`") and token.endswith("`"):
            set_run_font(paragraph.add_run(token[1:-1]), name="Consolas", size=9.5, color=INK_BLUE)
        elif token.startswith("**") and token.endswith("**"):
            set_run_font(paragraph.add_run(token[2:-2]), bold=True)
        else:
            normalized = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", token)
            set_run_font(paragraph.add_run(normalized))


def add_callout(doc: Document, label: str, text: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [TABLE_WIDTH_DXA])
    cell = table.cell(0, 0)
    set_cell_shading(cell, LIGHT_FILL)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    set_run_font(p.add_run(f"{label}: "), bold=True, color=INK_BLUE)
    add_inline_runs(p, text)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def compute_column_widths(rows: list[list[str]]) -> list[int]:
    cols = len(rows[0])
    max_lengths = []
    for idx in range(cols):
        max_lengths.append(max(8, min(60, max(len(row[idx]) for row in rows))))
    total = sum(max_lengths)
    widths = [int(TABLE_WIDTH_DXA * length / total) for length in max_lengths]
    widths[-1] += TABLE_WIDTH_DXA - sum(widths)
    return widths


def add_markdown_table(doc: Document, rows: list[list[str]]) -> None:
    if len(rows) < 2:
        return
    rows = [[clean_inline_markdown(cell.strip()) for cell in row] for row in rows]
    if all(re.fullmatch(r":?-+:?", cell) for cell in rows[1]):
        rows = [rows[0], *rows[2:]]
    if not rows:
        return
    widths = compute_column_widths(rows)
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    set_table_geometry(table, widths)
    for ridx, row in enumerate(rows):
        for cidx, value in enumerate(row):
            cell = table.cell(ridx, cidx)
            if ridx == 0:
                set_cell_shading(cell, TABLE_FILL)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(value)
            set_run_font(run, size=8.5, bold=ridx == 0, color=INK_BLUE if ridx == 0 else None)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows = []
    idx = start
    while idx < len(lines) and lines[idx].lstrip().startswith("|"):
        rows.append([cell.strip() for cell in lines[idx].strip().strip("|").split("|")])
        idx += 1
    return rows, idx


def add_document_source(doc: Document, path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    in_code = False
    code_lines: list[str] = []
    idx = 0

    while idx < len(lines):
        raw = lines[idx]
        line = raw.rstrip()

        if line.startswith("```"):
            if in_code:
                p = doc.add_paragraph(style="UrbanFlow Code")
                p.paragraph_format.keep_together = True
                set_run_font(p.add_run("\n".join(code_lines)), name="Consolas", size=9, color=INK_BLUE)
                code_lines = []
                in_code = False
            else:
                in_code = True
            idx += 1
            continue

        if in_code:
            code_lines.append(line)
            idx += 1
            continue

        if not line:
            idx += 1
            continue

        if line.startswith("|"):
            rows, idx = parse_table(lines, idx)
            add_markdown_table(doc, rows)
            continue

        if line.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(14)
            p.paragraph_format.keep_with_next = True
            set_run_font(p.add_run(line[2:]), size=20, color=INK_BLUE, bold=True)
            idx += 1
            continue

        if line.startswith("## "):
            doc.add_heading(line[3:], level=1)
            idx += 1
            continue

        if line.startswith("### "):
            doc.add_heading(line[4:], level=2)
            idx += 1
            continue

        if line.startswith("#### "):
            doc.add_heading(line[5:], level=3)
            idx += 1
            continue

        if line.startswith("> "):
            add_callout(doc, "Note", line[2:])
            idx += 1
            continue

        if re.match(r"^\d+\.\s+", line):
            p = doc.add_paragraph(style="List Number")
            add_inline_runs(p, re.sub(r"^\d+\.\s+", "", line))
            idx += 1
            continue

        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline_runs(p, line[2:])
            idx += 1
            continue

        p = doc.add_paragraph()
        add_inline_runs(p, line)
        idx += 1


def add_cover(doc: Document) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(76)
    p.paragraph_format.space_after = Pt(10)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("GEOSPATIAL URBAN FLOOD ANALYTICS"), size=10, color=GOLD, bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("UrbanFlow"), size=30, color=INK_BLUE, bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(22)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("Technical Handover and Architecture Report"), size=15, color=HEADING_DARK_BLUE)

    table = doc.add_table(rows=5, cols=2)
    set_table_geometry(table, [2000, 7360])
    rows = [
        ("Audit baseline", "newarch at b5807b0"),
        ("Generated", "2026-06-03"),
        ("Primary city", "Bengaluru"),
        ("Document purpose", "Final-year-project submission, technical handover, architecture review, and research continuation"),
        ("Evidence policy", "Implemented, partial, scaffolded, legacy, aspirational, and unknown claims are explicitly separated"),
    ]
    for ridx, (label, value) in enumerate(rows):
        for cidx, text in enumerate([label, value]):
            cell = table.cell(ridx, cidx)
            set_cell_shading(cell, TABLE_FILL if cidx == 0 else WHITE)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            set_run_font(p.add_run(text), size=9.5, bold=cidx == 0, color=INK_BLUE if cidx == 0 else None)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(
        p.add_run(
            "Research prototype with an implemented Bengaluru workflow and an edge-oriented hosted inference architecture"
        ),
        size=10.5,
        color=MUTED,
        italic=True,
    )

    doc.add_page_break()


def add_contents(doc: Document) -> None:
    doc.add_heading("Contents", level=1)
    sections = [
        "1. UrbanFlow System Overview",
        "2. UrbanFlow Data And Model Architecture",
        "3. UrbanFlow Platform API And Deployment",
        "4. UrbanFlow History And Architecture Decisions",
        "5. UrbanFlow Operations Runbook",
        "6. UrbanFlow Security And Risk Register",
        "7. UrbanFlow Traceability Matrix",
        "8. UrbanFlow Roadmap",
    ]
    p = doc.add_paragraph()
    add_inline_runs(
        p,
        "This handover consolidates the source-controlled documents under docs/urbanflow. "
        "Use the Markdown set for maintainable updates and this Word artifact for submission and review.",
    )
    for item in sections:
        p = doc.add_paragraph(style="List Number")
        add_inline_runs(p, re.sub(r"^\d+\.\s+", "", item))
    doc.add_page_break()


def add_appendix(doc: Document) -> None:
    doc.add_page_break()
    doc.add_heading("Appendix: Documentation Baseline", level=1)
    add_callout(
        doc,
        "Scope rule",
        "This artifact documents the audited newarch branch at b5807b0. Live deployment health and the successor frontend under D:\\aib\\UrbanFlow require separate live verification.",
    )
    doc.add_heading("Generated Source Files", level=2)
    for source in SOURCE_FILES:
        p = doc.add_paragraph(style="List Bullet")
        add_inline_runs(p, f"docs/urbanflow/{source}")
    doc.add_heading("Visual QA Limitation", level=2)
    p = doc.add_paragraph()
    add_inline_runs(
        p,
        "LibreOffice was not available on the audit machine, so DOCX-to-PNG rendering could not be completed. "
        "The builder and validator apply structural checks to page geometry, styles, numbering, tables, and placeholders.",
    )


def build() -> Path:
    doc = Document()
    configure_styles(doc)
    set_page_geometry(doc)
    add_cover(doc)
    add_contents(doc)

    for idx, source in enumerate(SOURCE_FILES):
        if idx:
            doc.add_page_break()
        add_document_source(doc, DOCS_DIR / source)

    add_appendix(doc)
    set_page_geometry(doc)
    add_running_furniture(doc)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())

