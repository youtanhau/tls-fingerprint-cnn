#!/usr/bin/env python3
r"""Academic Markdown-to-Word (.docx) converter for report_tls_fingerprint.md.

Features:
- A4 page setup (2.54 cm top/bottom, 3.0 cm left/right margins) + centered footer page number.
- Strict East Asian / Western dual-font binding: SimSun (宋体) / SimHei (黑体) + Times New Roman.
- Word native Heading 1 / Heading 2 / Heading 3 styles for automatic TOC generation.
- Standalone display equation blocks ($$...$$) and complex fraction/summation formulas rendered
  via Matplotlib STIX mathtext (\displaystyle) to 450-DPI transparent PNGs with exact physical
  point scaling (preserving crisp fraction bars, summation limits, and accents in Word);
  lightweight inline variables rendered via native Word OMML (<m:oMath>).
- Academic Three-Line Tables (1.5 pt top/bottom borders, 0.75 pt header divider, no vertical
  lines, tblHeader repeat + cantSplit pagination) with centered 9 pt captions ("表 1 ~ 表 5")
  directly above each table matching figure captions ("图 1 ~ 图 6").
- Embedded high-resolution PNG figures (14.5 cm width) with centered 9 pt numbered captions.
- Built-in post-generation structural & residual-marker self-audit.
"""

from __future__ import annotations

import argparse
import io
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import latex2mathml.converter
import mathml2omml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph
from lxml import etree
from PIL import Image

OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
EQUATION_DPI = 450


# ---------------------------------------------------------------------------
# OpenXML Typography & Layout Helpers
# ---------------------------------------------------------------------------


def set_run_fonts(
    run,
    cn_font: str = "宋体",
    en_font: str = "Times New Roman",
    size_pt: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color_rgb: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Bind Western (Times New Roman) and East Asian (宋体/黑体) fonts on a run."""
    run.bold = bold
    run.italic = italic
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.font.color.rgb = RGBColor(*color_rgb)

    r_pr = run._r.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:ascii"), en_font)
    r_fonts.set(qn("w:hAnsi"), en_font)
    r_fonts.set(qn("w:cs"), en_font)
    r_fonts.set(qn("w:eastAsia"), cn_font)


def set_style_fonts(
    style,
    cn_font: str,
    en_font: str,
    size_pt: float,
    bold: bool = False,
    color_rgb: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Configure base font family, size, and color on a Word paragraph style."""
    style.font.name = en_font
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(*color_rgb)

    r_pr = style.element.get_or_add_rPr()
    color_el = r_pr.find(qn("w:color"))
    if color_el is not None:
        for attr in (qn("w:themeColor"), qn("w:themeTint"), qn("w:themeShade")):
            if attr in color_el.attrib:
                del color_el.attrib[attr]

    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in (
        qn("w:asciiTheme"),
        qn("w:hAnsiTheme"),
        qn("w:eastAsiaTheme"),
        qn("w:cstheme"),
    ):
        if attr in r_fonts.attrib:
            del r_fonts.attrib[attr]
    r_fonts.set(qn("w:ascii"), en_font)
    r_fonts.set(qn("w:hAnsi"), en_font)
    r_fonts.set(qn("w:cs"), en_font)
    r_fonts.set(qn("w:eastAsia"), cn_font)


def set_first_line_two_chars(paragraph: Paragraph, font_size_pt: float = 12.0) -> None:
    """Apply standard Chinese 2-character first-line indentation."""
    pf = paragraph.paragraph_format
    pf.first_line_indent = Pt(font_size_pt * 2.0)
    p_pr = paragraph._p.get_or_add_pPr()
    ind = p_pr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        p_pr.append(ind)
    ind.set(qn("w:firstLineChars"), "200")


def clear_paragraph_indent(paragraph: Paragraph) -> None:
    """Explicitly zero out first-line and left indentation (headings, captions, math)."""
    pf = paragraph.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.left_indent = Pt(0)
    p_pr = paragraph._p.get_or_add_pPr()
    ind = p_pr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        p_pr.append(ind)
    ind.set(qn("w:firstLine"), "0")
    ind.set(qn("w:firstLineChars"), "0")


def add_centered_footer_page_number(section) -> None:
    """Add centered dynamic Word PAGE field into the section footer."""
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    clear_paragraph_indent(p)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    run_begin = p.add_run()
    set_run_fonts(run_begin, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = p.add_run()
    set_run_fonts(run_instr, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    run_instr._r.append(instr_text)

    run_sep = p.add_run()
    set_run_fonts(run_sep, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_val = p.add_run("1")
    set_run_fonts(run_val, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)

    run_end = p.add_run()
    set_run_fonts(run_end, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def configure_document_styles_and_page(doc: Document) -> None:
    """Configure A4 margins, footer page numbering, Normal, and Heading 1-3 styles."""
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(3.0)
        section.header_distance = Cm(1.5)
        section.footer_distance = Cm(1.75)
        add_centered_footer_page_number(section)

    normal = doc.styles["Normal"]
    set_style_fonts(normal, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)

    h1 = doc.styles["Heading 1"]
    set_style_fonts(h1, cn_font="黑体", en_font="Times New Roman", size_pt=15.0, bold=True)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h1.paragraph_format.line_spacing = 1.25
    h1.paragraph_format.space_before = Pt(14)
    h1.paragraph_format.space_after = Pt(8)
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    set_style_fonts(h2, cn_font="黑体", en_font="Times New Roman", size_pt=13.5, bold=True)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.line_spacing = 1.25
    h2.paragraph_format.space_before = Pt(10)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    set_style_fonts(h3, cn_font="黑体", en_font="Times New Roman", size_pt=12.0, bold=True)
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.line_spacing = 1.25
    h3.paragraph_format.space_before = Pt(8)
    h3.paragraph_format.space_after = Pt(4)
    h3.paragraph_format.keep_with_next = True


# ---------------------------------------------------------------------------
# Equation Rendering: 450-DPI STIX Mathtext PNG (Display / Complex) + OMML (Inline)
# ---------------------------------------------------------------------------

COMPLEX_MATH_RE = re.compile(r"\\(?:frac|dfrac|tfrac|sum|prod|int|binom)")


def normalize_latex_for_mathtext(expr: str, display: bool = True) -> str:
    """Normalize LaTeX macros into Matplotlib STIX mathtext-compatible syntax."""
    s = " ".join(line.strip() for line in expr.strip().splitlines())
    s = re.sub(r"\\operatorname\{([^}]+)\}", r"\\mathrm{\1}", s)
    s = s.replace(r"\Bigl(", r"\left(").replace(r"\Bigr)", r"\right)")
    s = s.replace(r"\bigl(", r"\left(").replace(r"\bigr)", r"\right)")
    s = s.replace(r"\Bigl\{", r"\left\{").replace(r"\Bigr\}", r"\right\}")
    s = s.replace(r"\bigl\{", r"\left\{").replace(r"\bigr\}", r"\right\}")
    s = s.replace(r"\big|", "|")
    if display:
        s = re.sub(r"\\frac\b", r"\\dfrac", s)
    return s


def normalize_latex_for_mathml(expr: str) -> str:
    """Normalize simple inline LaTeX macros for clean MathML/OMML translation."""
    s = expr.strip()
    s = re.sub(
        r"\\text\{([^}]*)\}",
        lambda m: r"\mathrm{" + m.group(1).replace(r"\_", "_") + "}",
        s,
    )
    for macro in (r"\Bigl", r"\Bigr", r"\bigl", r"\bigr", r"\big"):
        s = s.replace(macro, "")
    return s


def render_latex_mathtext_png(
    expr: str,
    fontsize: float = 12.0,
    display: bool = True,
    dpi: int = EQUATION_DPI,
) -> tuple[io.BytesIO, float]:
    """Render LaTeX math via Matplotlib STIX fontset to a tight 450-DPI transparent PNG.

    Returns ``(png_stream, physical_width_cm)`` preserving exact typographic point scale.
    """
    norm = normalize_latex_for_mathtext(expr, display=display)
    math_str = f"${norm}$"

    with plt.rc_context({"mathtext.fontset": "stix", "font.family": "serif"}):
        fig = plt.figure(figsize=(11.0, 2.6), dpi=dpi)
        fig.patch.set_alpha(0.0)
        fig.text(
            0.5,
            0.5,
            math_str,
            fontsize=fontsize,
            color="#000000",
            ha="center",
            va="center",
        )
        raw_buf = io.BytesIO()
        fig.savefig(raw_buf, format="png", dpi=dpi, transparent=True)
        plt.close(fig)

    raw_buf.seek(0)
    img = Image.open(raw_buf).convert("RGBA")
    alpha = img.getchannel("A")
    bbox = alpha.getbbox()
    if bbox is None:
        raise ValueError(f"Rendered empty equation image for: {expr!r}")

    pad = 8  # ~0.45 mm transparent safety padding at 450 DPI
    left = max(0, bbox[0] - pad)
    top = max(0, bbox[1] - pad)
    right = min(img.width, bbox[2] + pad)
    bottom = min(img.height, bbox[3] + pad)
    cropped = img.crop((left, top, right, bottom))

    out_buf = io.BytesIO()
    cropped.save(out_buf, format="PNG", dpi=(dpi, dpi))
    out_buf.seek(0)

    width_cm = min(14.5, (cropped.width / float(dpi)) * 2.54)
    return out_buf, width_cm


def latex_to_inline_omml_element(expr: str) -> etree._Element | None:
    """Convert a lightweight inline LaTeX expression into an OpenXML <m:oMath> element."""
    norm = normalize_latex_for_mathml(expr)
    try:
        mml = latex2mathml.converter.convert(norm)
        omml_str = mathml2omml.convert(mml)
        if "xmlns:m=" not in omml_str:
            omml_str = omml_str.replace(
                "<m:oMath",
                f'<m:oMath xmlns:m="{OMML_NS}" xmlns:w="{W_NS}"',
                1,
            )
        return etree.fromstring(omml_str.encode("utf-8"))
    except Exception:
        return None


def append_math_to_paragraph(
    paragraph: Paragraph,
    latex_expr: str,
    display: bool = False,
    font_size_pt: float = 12.0,
) -> str:
    """Render display or fraction/summation equations as crisp STIX PNG; simple inline as OMML."""
    if display or COMPLEX_MATH_RE.search(latex_expr):
        png_buf, width_cm = render_latex_mathtext_png(
            latex_expr,
            fontsize=font_size_pt,
            display=display,
            dpi=EQUATION_DPI,
        )
        run = paragraph.add_run()
        run.add_picture(png_buf, width=Cm(width_cm))
        return "mathtext_png"

    omml_el = latex_to_inline_omml_element(latex_expr)
    if omml_el is not None:
        paragraph._p.append(omml_el)
        return "omml"

    png_buf, width_cm = render_latex_mathtext_png(
        latex_expr,
        fontsize=font_size_pt,
        display=False,
        dpi=EQUATION_DPI,
    )
    run = paragraph.add_run()
    run.add_picture(png_buf, width=Cm(width_cm))
    return "mathtext_png"


# ---------------------------------------------------------------------------
# Rich Inline Markdown Tokenizer (**bold**, *italic*, `code`, $math$)
# ---------------------------------------------------------------------------

BOLD_PATTERN = re.compile(r"\*\*(.+?)\*\*")
TOKEN_PATTERN = re.compile(r"(`[^`]+`|\$[^$]+\$|\*[^*\s][^*]*\*)")


def append_inline_rich_text(
    paragraph: Paragraph,
    text: str,
    cn_font: str = "宋体",
    en_font: str = "Times New Roman",
    size_pt: float = 12.0,
    base_bold: bool = False,
    stats: dict[str, int] | None = None,
) -> None:
    """Parse **bold**, *italic*, `code`, and $inline_math$ into native Word runs/OMML."""
    pos = 0
    for bold_match in BOLD_PATTERN.finditer(text):
        if bold_match.start() > pos:
            _append_subtokens(
                paragraph,
                text[pos : bold_match.start()],
                cn_font=cn_font,
                en_font=en_font,
                size_pt=size_pt,
                bold=base_bold,
                stats=stats,
            )
        _append_subtokens(
            paragraph,
            bold_match.group(1),
            cn_font=cn_font,
            en_font=en_font,
            size_pt=size_pt,
            bold=True,
            stats=stats,
        )
        pos = bold_match.end()

    if pos < len(text):
        _append_subtokens(
            paragraph,
            text[pos:],
            cn_font=cn_font,
            en_font=en_font,
            size_pt=size_pt,
            bold=base_bold,
            stats=stats,
        )


def _append_subtokens(
    paragraph: Paragraph,
    segment: str,
    cn_font: str,
    en_font: str,
    size_pt: float,
    bold: bool,
    stats: dict[str, int] | None,
) -> None:
    idx = 0
    for m in TOKEN_PATTERN.finditer(segment):
        if m.start() > idx:
            plain = segment[idx : m.start()]
            run = paragraph.add_run(plain)
            set_run_fonts(run, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=bold)

        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            code_str = tok[1:-1]
            run = paragraph.add_run(code_str)
            set_run_fonts(run, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=bold)
        elif tok.startswith("$") and tok.endswith("$"):
            math_expr = tok[1:-1]
            mode = append_math_to_paragraph(paragraph, math_expr, display=False, font_size_pt=size_pt)
            if stats is not None:
                stats[f"inline_{mode}"] = stats.get(f"inline_{mode}", 0) + 1
        elif tok.startswith("*") and tok.endswith("*"):
            ital_str = tok[1:-1]
            run = paragraph.add_run(ital_str)
            set_run_fonts(
                run, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=bold, italic=True
            )
        idx = m.end()

    if idx < len(segment):
        rem = segment[idx:]
        run = paragraph.add_run(rem)
        set_run_fonts(run, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=bold)


# ---------------------------------------------------------------------------
# Academic Three-Line Table & Table Caption Builder
# ---------------------------------------------------------------------------


def add_centered_table_caption(doc: Document, caption_text: str, stats: dict[str, int]) -> None:
    """Add a centered 9 pt academic table caption directly above a three-line table."""
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    clear_paragraph_indent(p_cap)
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.keep_with_next = True
    append_inline_rich_text(
        p_cap,
        caption_text,
        cn_font="宋体",
        en_font="Times New Roman",
        size_pt=9.0,
        base_bold=False,
        stats=stats,
    )
    stats["table_captions"] = stats.get("table_captions", 0) + 1


def _set_cell_margins(cell: _Cell, top: int = 70, bottom: int = 70, left: int = 90, right: int = 90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _apply_three_line_borders(table: Table) -> None:
    """Apply academic three-line table borders: 1.5pt top/bottom, 0.75pt header bottom."""
    tbl_pr = table._tbl.tblPr
    existing = tbl_pr.find(qn("w:tblBorders"))
    if existing is not None:
        tbl_pr.remove(existing)

    borders_xml = parse_xml(
        f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>
            <w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>
            <w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>
            <w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>
            <w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>
            <w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>
        </w:tblBorders>
        """
    )
    tbl_pr.append(borders_xml)

    if len(table.rows) > 0:
        for cell in table.rows[0].cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            old = tc_pr.find(qn("w:tcBorders"))
            if old is not None:
                tc_pr.remove(old)
            hdr_border = parse_xml(
                f"""
                <w:tcBorders {nsdecls("w")}>
                    <w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>
                    <w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>
                    <w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>
                    <w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>
                </w:tcBorders>
                """
            )
            tc_pr.append(hdr_border)


def _set_row_pagination_props(row, is_header: bool = False) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))
    if is_header and tr_pr.find(qn("w:tblHeader")) is None:
        tr_pr.append(OxmlElement("w:tblHeader"))


def _split_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [c.strip() for c in stripped.split("|")]


def _parse_col_alignments(sep_cells: list[str]) -> list[WD_ALIGN_PARAGRAPH]:
    aligns: list[WD_ALIGN_PARAGRAPH] = []
    for cell in sep_cells:
        s = cell.strip()
        if s.startswith(":") and s.endswith(":"):
            aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
        elif s.endswith(":"):
            aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
        else:
            aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
    return aligns


def add_markdown_three_line_table(
    doc: Document,
    table_lines: list[str],
    stats: dict[str, int],
) -> None:
    """Convert Markdown table block into a formatted Word academic three-line table."""
    if len(table_lines) < 2:
        return

    headers = _split_md_table_row(table_lines[0])
    sep_cells = _split_md_table_row(table_lines[1])
    data_rows = [_split_md_table_row(line) for line in table_lines[2:]]
    num_cols = len(headers)
    col_aligns = _parse_col_alignments(sep_cells)
    while len(col_aligns) < num_cols:
        col_aligns.append(WD_ALIGN_PARAGRAPH.LEFT)

    body_pt = 8.5 if num_cols >= 9 else 9.0
    hdr_pt = 9.0 if num_cols >= 9 else 9.5

    table = doc.add_table(rows=1 + len(data_rows), cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), "8504")
    tbl_w.set(qn("w:type"), "dxa")

    hdr_row = table.rows[0]
    _set_row_pagination_props(hdr_row, is_header=True)
    for c_idx in range(num_cols):
        cell = hdr_row.cells[c_idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_margins(cell, top=80, bottom=80, left=75, right=75)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        clear_paragraph_indent(p)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        txt = headers[c_idx] if c_idx < len(headers) else ""
        append_inline_rich_text(
            p,
            txt,
            cn_font="黑体",
            en_font="Times New Roman",
            size_pt=hdr_pt,
            base_bold=True,
            stats=stats,
        )

    for r_idx, row_vals in enumerate(data_rows):
        row = table.rows[r_idx + 1]
        _set_row_pagination_props(row, is_header=False)
        for c_idx in range(num_cols):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
            p = cell.paragraphs[0]
            p.alignment = col_aligns[c_idx]
            clear_paragraph_indent(p)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            txt = row_vals[c_idx] if c_idx < len(row_vals) else ""
            append_inline_rich_text(
                p,
                txt,
                cn_font="宋体",
                en_font="Times New Roman",
                size_pt=body_pt,
                base_bold=False,
                stats=stats,
            )

    _apply_three_line_borders(table)
    stats["tables"] = stats.get("tables", 0) + 1

    spacer = doc.add_paragraph()
    clear_paragraph_indent(spacer)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing = 1.0


# ---------------------------------------------------------------------------
# Block-Level Markdown Parser & Document Builder
# ---------------------------------------------------------------------------

IMG_LINE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
TABLE_CAP_RE = re.compile(r"^(?:\*\*)?(表\s*\d+\s+.+?)(?:\*\*)?\s*$")
ORDERED_LIST_RE = re.compile(r"^(\s*)(\d+)\.\s+(.+)$")
BULLET_LIST_RE = re.compile(r"^(\s*)[-*+]\s+(.+)$")

DEFAULT_TABLE_CAPTIONS: dict[int, str] = {
    1: "表 1  6 类加密业务接口的协议交互与载荷基准配置",
    2: "表 2  TrafficCNN1D 网络各层算子配置、维度流转与可训练参数量",
    3: "表 3  无填充基线下单/双通道特征模式的分类性能与 CPU 推理开销对照",
    4: "表 4  随机填充防御下非自适应评估与自适应重训的总体及分类别指标对比",
    5: "表 5  无填充与随机填充防御下各类别平均单流字节数与分组开销对比",
}


def _is_table_separator(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = _split_md_table_row(s)
    return len(cells) >= 2 and all(bool(re.match(r"^:?-{2,}:?$", c.strip())) for c in cells)


def convert_markdown_to_docx(md_path: Path, docx_path: Path) -> dict[str, int]:
    """Parse ``md_path`` element-by-element and build ``docx_path``."""
    raw_text = md_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    base_dir = md_path.parent

    doc = Document()
    configure_document_styles_and_page(doc)

    stats: dict[str, int] = {
        "headings": 0,
        "body_paragraphs": 0,
        "list_items": 0,
        "tables": 0,
        "table_captions": 0,
        "figures": 0,
        "display_mathtext_png": 0,
        "inline_omml": 0,
        "inline_mathtext_png": 0,
    }

    fig_counter = 0
    pending_table_caption = False
    in_header_meta = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # 1. Skip blank lines and horizontal rules
        if not stripped:
            i += 1
            continue
        if re.match(r"^-{3,}\s*$", stripped):
            in_header_meta = False
            i += 1
            continue

        # 2. Explicit Table Caption line ("表 1 ...")
        tcap_match = TABLE_CAP_RE.match(stripped)
        if tcap_match and "|" not in stripped:
            add_centered_table_caption(doc, tcap_match.group(1).strip(), stats)
            pending_table_caption = True
            i += 1
            continue

        # 3. Display equation block $$ ... $$ (single-line or multi-line) -> 450-DPI STIX PNG
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                expr = stripped[2:-2].strip()
                i += 1
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    closing = lines[i].strip()
                    math_lines.append(closing[:-2])
                    i += 1
                expr = "\n".join(math_lines).strip()

            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_paragraph_indent(p)
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.0
            mode = append_math_to_paragraph(p, expr, display=True, font_size_pt=12.0)
            stats[f"display_{mode}"] = stats.get(f"display_{mode}", 0) + 1
            continue

        # 4. Markdown Table block (auto-inserts default caption if none preceded it)
        if "|" in stripped and (i + 1 < n) and _is_table_separator(lines[i + 1]):
            if not pending_table_caption:
                next_tbl_idx = stats.get("tables", 0) + 1
                fallback_cap = DEFAULT_TABLE_CAPTIONS.get(next_tbl_idx, f"表 {next_tbl_idx}")
                add_centered_table_caption(doc, fallback_cap, stats)
            pending_table_caption = False

            tbl_lines = [lines[i], lines[i + 1]]
            i += 2
            while i < n and "|" in lines[i].strip() and lines[i].strip() != "":
                tbl_lines.append(lines[i])
                i += 1
            add_markdown_three_line_table(doc, tbl_lines, stats)
            continue

        # 5. Standalone Image line ![caption](path)
        img_match = IMG_LINE_RE.match(stripped)
        if img_match:
            alt_caption = img_match.group(1).strip()
            rel_img = img_match.group(2).strip()
            img_file = (base_dir / rel_img).resolve()
            if not img_file.exists():
                raise FileNotFoundError(f"Referenced image file not found: {img_file}")

            fig_counter += 1
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_paragraph_indent(p_img)
            p_img.paragraph_format.space_before = Pt(8)
            p_img.paragraph_format.space_after = Pt(2)
            p_img.paragraph_format.line_spacing = 1.0
            p_img.paragraph_format.keep_with_next = True
            run_img = p_img.add_run()
            run_img.add_picture(str(img_file), width=Cm(14.5))

            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_paragraph_indent(p_cap)
            p_cap.paragraph_format.space_before = Pt(2)
            p_cap.paragraph_format.space_after = Pt(8)
            p_cap.paragraph_format.line_spacing = 1.15
            cap_label = alt_caption if re.match(r"^图\s*\d+", alt_caption) else f"图 {fig_counter}  {alt_caption}"
            append_inline_rich_text(
                p_cap,
                cap_label,
                cn_font="宋体",
                en_font="Times New Roman",
                size_pt=9.0,
                base_bold=False,
                stats=stats,
            )
            stats["figures"] += 1
            i += 1
            continue

        # 6. Headings (# Document Title, ## Heading 1, ### Heading 2, #### Heading 3)
        h_match = HEADING_RE.match(stripped)
        if h_match:
            hashes, title_text = h_match.group(1), h_match.group(2).strip()
            lvl = len(hashes)
            if lvl == 1:
                p_title = doc.add_paragraph()
                p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
                clear_paragraph_indent(p_title)
                p_title.paragraph_format.space_before = Pt(4)
                p_title.paragraph_format.space_after = Pt(10)
                p_title.paragraph_format.line_spacing = 1.25
                p_title.paragraph_format.keep_with_next = True
                append_inline_rich_text(
                    p_title,
                    title_text,
                    cn_font="黑体",
                    en_font="Times New Roman",
                    size_pt=16.0,
                    base_bold=True,
                    stats=stats,
                )
                in_header_meta = True
            else:
                in_header_meta = False
                word_lvl = min(lvl - 1, 3)
                style_name = f"Heading {word_lvl}"
                size_map = {1: 15.0, 2: 13.5, 3: 12.0}
                p_h = doc.add_paragraph(style=style_name)
                p_h.alignment = WD_ALIGN_PARAGRAPH.LEFT
                clear_paragraph_indent(p_h)
                p_h.paragraph_format.keep_with_next = True
                append_inline_rich_text(
                    p_h,
                    title_text,
                    cn_font="黑体",
                    en_font="Times New Roman",
                    size_pt=size_map[word_lvl],
                    base_bold=True,
                    stats=stats,
                )
                stats["headings"] += 1
            i += 1
            continue

        # 7. Ordered or unordered list items (including nested sub-items)
        ol_match = ORDERED_LIST_RE.match(line)
        ul_match = BULLET_LIST_RE.match(line)
        if ol_match or ul_match:
            in_header_meta = False
            if ol_match:
                indent_spaces = len(ol_match.group(1))
                prefix = f"{ol_match.group(2)}. "
                item_body = ol_match.group(3).strip()
            else:
                assert ul_match is not None
                indent_spaces = len(ul_match.group(1))
                prefix = "– " if indent_spaces >= 2 else "• "
                item_body = ul_match.group(2).strip()

            i += 1
            while i < n:
                nxt = lines[i]
                nxt_s = nxt.strip()
                if (
                    not nxt_s
                    or nxt_s.startswith("$$")
                    or nxt_s.startswith("#")
                    or re.match(r"^-{3,}\s*$", nxt_s)
                    or IMG_LINE_RE.match(nxt_s)
                    or TABLE_CAP_RE.match(nxt_s)
                    or ORDERED_LIST_RE.match(nxt)
                    or BULLET_LIST_RE.match(nxt)
                    or ("|" in nxt_s and i + 1 < n and _is_table_separator(lines[i + 1]))
                ):
                    break
                if nxt.startswith("  "):
                    item_body += " " + nxt_s
                    i += 1
                else:
                    break

            p_li = doc.add_paragraph()
            p_li.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_li.paragraph_format.line_spacing = 1.25
            p_li.paragraph_format.space_before = Pt(0)
            p_li.paragraph_format.space_after = Pt(4)
            base_left_pt = 24.0 if indent_spaces >= 2 else 0.0
            p_li.paragraph_format.left_indent = Pt(base_left_pt + 18.0)
            p_li.paragraph_format.first_line_indent = Pt(-18.0)

            run_pfx = p_li.add_run(prefix)
            set_run_fonts(run_pfx, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False)
            append_inline_rich_text(
                p_li,
                item_body,
                cn_font="宋体",
                en_font="Times New Roman",
                size_pt=12.0,
                base_bold=False,
                stats=stats,
            )
            stats["list_items"] += 1
            continue

        # 8. Subtitle metadata lines right under Title (skip any directory line if present)
        if in_header_meta:
            cleaned_meta = stripped.rstrip("\\").strip()
            if "实验工程目录" in cleaned_meta:
                i += 1
                continue
            p_meta = doc.add_paragraph()
            p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clear_paragraph_indent(p_meta)
            p_meta.paragraph_format.line_spacing = 1.25
            p_meta.paragraph_format.space_before = Pt(0)
            p_meta.paragraph_format.space_after = Pt(8)
            append_inline_rich_text(
                p_meta,
                cleaned_meta,
                cn_font="宋体",
                en_font="Times New Roman",
                size_pt=11.0,
                base_bold=False,
                stats=stats,
            )
            i += 1
            continue

        # 9. Blockquote (> ...) or standard body paragraph
        is_quote = stripped.startswith(">")
        para_parts = [stripped.lstrip(">").strip() if is_quote else stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s.startswith("$$")
                or nxt_s.startswith("#")
                or re.match(r"^-{3,}\s*$", nxt_s)
                or IMG_LINE_RE.match(nxt_s)
                or TABLE_CAP_RE.match(nxt_s)
                or ORDERED_LIST_RE.match(nxt)
                or BULLET_LIST_RE.match(nxt)
                or ("|" in nxt_s and i + 1 < n and _is_table_separator(lines[i + 1]))
            ):
                break
            if is_quote and nxt_s.startswith(">"):
                para_parts.append(nxt_s.lstrip(">").strip())
                i += 1
            elif not is_quote and not nxt_s.startswith(">"):
                para_parts.append(nxt_s)
                i += 1
            else:
                break

        full_para = " ".join(para_parts)
        p_body = doc.add_paragraph()
        p_body.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_body.paragraph_format.line_spacing = 1.25
        p_body.paragraph_format.space_before = Pt(0)
        p_body.paragraph_format.space_after = Pt(6)
        set_first_line_two_chars(p_body, font_size_pt=12.0)
        append_inline_rich_text(
            p_body,
            full_para,
            cn_font="宋体",
            en_font="Times New Roman",
            size_pt=12.0,
            base_bold=False,
            stats=stats,
        )
        stats["body_paragraphs"] += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    return stats


# ---------------------------------------------------------------------------
# Post-Generation Self-Audit
# ---------------------------------------------------------------------------


def audit_generated_docx(docx_path: Path) -> dict[str, object]:
    """Re-open ``docx_path`` and verify captions, images, equations, and zero residual paths/syntax."""
    doc = Document(str(docx_path))

    blips = doc.element.xpath(".//*[local-name()='blip']")
    omath_nodes = doc.element.xpath(".//*[local-name()='oMath']")

    non_empty_paras = [
        p
        for p in doc.paragraphs
        if p.text.strip() or p._p.xpath(".//*[local-name()='oMath' or local-name()='blip']")
    ]
    heading_counts: dict[str, int] = {}
    table_caps: list[str] = []
    fig_caps: list[str] = []

    for p in doc.paragraphs:
        st_name = p.style.name if p.style else "None"
        if st_name.startswith("Heading"):
            heading_counts[st_name] = heading_counts.get(st_name, 0) + 1
        t_clean = p.text.strip()
        if re.match(r"^表\s*\d+\s+", t_clean):
            table_caps.append(t_clean)
        elif re.match(r"^图\s*\d+\s+", t_clean):
            fig_caps.append(t_clean)

    residual_hits: list[str] = []
    suspicious_patterns = [
        ("raw_**", re.compile(r"\*\*")),
        ("raw_##", re.compile(r"(?:^|\s)#{2,}\s")),
        ("raw_dollar", re.compile(r"\$")),
        ("raw_backtick", re.compile(r"`")),
        ("raw_md_img", re.compile(r"!\[[^\]]*\]\(")),
        ("project_dir_meta", re.compile(r"实验工程目录")),
        ("local_runs_path", re.compile(r"runs/|\.png\b")),
    ]

    for idx, p in enumerate(doc.paragraphs):
        txt = p.text
        for label, pat in suspicious_patterns:
            if pat.search(txt):
                residual_hits.append(f"Paragraph[{idx}] ({label}): {txt[:90]!r}")

    for t_idx, tbl in enumerate(doc.tables):
        for r_idx, row in enumerate(tbl.rows):
            for c_idx, cell in enumerate(row.cells):
                txt = cell.text
                for label, pat in suspicious_patterns:
                    if pat.search(txt):
                        residual_hits.append(
                            f"Table[{t_idx}]R[{r_idx}]C[{c_idx}] ({label}): {txt[:90]!r}"
                        )

    return {
        "file_size_bytes": docx_path.stat().st_size,
        "total_paragraphs": len(doc.paragraphs),
        "content_paragraphs": len(non_empty_paras),
        "heading_counts": heading_counts,
        "table_count": len(doc.tables),
        "table_captions": table_caps,
        "figure_captions": fig_caps,
        "embedded_image_count": len(blips),
        "inline_omml_count": len(omath_nodes),
        "residual_markers": residual_hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert report_tls_fingerprint.md into an academic Word (.docx) document."
    )
    default_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--input",
        type=str,
        default=str(default_root / "report_tls_fingerprint.md"),
        help="Input Markdown report path.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(default_root / "report_tls_fingerprint.docx"),
        help="Output Word .docx path.",
    )
    args = parser.parse_args()

    md_path = Path(args.input).resolve()
    docx_path = Path(args.output).resolve()

    build_stats = convert_markdown_to_docx(md_path, docx_path)
    audit = audit_generated_docx(docx_path)

    print("=" * 74)
    print(f"[Convert] Successfully generated: {docx_path}")
    print(f"  File Size              : {audit['file_size_bytes']:,} bytes")
    print(
        f"  Paragraphs             : {audit['content_paragraphs']} content "
        f"({audit['total_paragraphs']} total incl. table spacers)"
    )
    print(f"  Heading Styles         : {audit['heading_counts']}")
    print(
        f"  Three-Line Tables      : {audit['table_count']} "
        f"(Captions={len(audit['table_captions'])})"  # type: ignore[arg-type]
    )
    for tc in audit["table_captions"]:  # type: ignore[attr-defined]
        print(f"    - {tc}")
    print(
        f"  Experiment Figures     : {build_stats['figures']} "
        f"(Captions={len(audit['figure_captions'])})"  # type: ignore[arg-type]
    )
    for fc in audit["figure_captions"]:  # type: ignore[attr-defined]
        print(f"    - {fc}")
    print(
        f"  Display Math (450 DPI) : {build_stats['display_mathtext_png']} PNG block(s) | "
        f"Total Embedded Media = {audit['embedded_image_count']}"
    )
    print(
        f"  Inline Math            : {audit['inline_omml_count']} OMML + "
        f"{build_stats['inline_mathtext_png']} PNG"
    )
    print(f"  Residual / Path Checks : {len(audit['residual_markers'])} issue(s)")  # type: ignore[arg-type]
    if audit["residual_markers"]:
        for hit in audit["residual_markers"]:  # type: ignore[attr-defined]
            print(f"    ! {hit}")
        raise SystemExit(1)
    print("=" * 74)


if __name__ == "__main__":
    main()
