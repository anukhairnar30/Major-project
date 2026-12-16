"""
Professional Medical-Grade PDF Report Generator

DermaVision AI — Dermatological Image Analysis System
"""

from __future__ import annotations

import datetime
from io import BytesIO
from typing import Optional

from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE (Navy / Teal / Ice-Blue theme)
# ─────────────────────────────────────────────────────────────────────────────

C_NAVY         = "#4a5e6a"
C_SECTION_HDR  = "#f8fafb"
C_SECTION_TEXT = "#1e3545"
C_TEAL         = "#2980a8"
C_TEAL_LIGHT   = "#eaf4f9"
C_BLUE_ACCENT  = "#0ea5e9"
C_SILVER       = "#cfe0e9"
C_WHITE        = "#ffffff"
C_OFFWHITE     = "#f4f8fb"
C_MUTED        = "#5a7585"
C_RED          = "#dc2626"
C_GOLD         = "#d97706"


# ─────────────────────────────────────────────────────────────────────────────
# CLASS NAMES
# ─────────────────────────────────────────────────────────────────────────────

CLASS_FULL_NAMES: dict[str, str] = {
    "nv": "Melanocytic Nevi",
    "mel": "Melanoma",
    "bkl": "Benign Keratosis-like Lesions",
    "bcc": "Basal Cell Carcinoma",
    "akiec": "Actinic Keratoses / Intraepithelial Carcinoma",
    "vasc": "Vascular Lesions",
    "df": "Dermatofibroma",
}


HIGH_RISK_CLASSES = {"mel", "bcc", "akiec"}
MODERATE_RISK_CLASSES = {"vasc"}


# ─────────────────────────────────────────────────────────────────────────────
# RISK LEVEL
# ─────────────────────────────────────────────────────────────────────────────

def _risk_level(predicted_class: str) -> tuple[str, str]:
    """Return (label, colour) for the risk badge."""

    if predicted_class in HIGH_RISK_CLASSES:
        return "High Risk — Clinical Review Recommended", C_RED

    if predicted_class in MODERATE_RISK_CLASSES:
        return "Moderate Risk", C_GOLD

    return "Low Risk", C_TEAL


# ─────────────────────────────────────────────────────────────────────────────
# CREATE PDF REPORT
# ─────────────────────────────────────────────────────────────────────────────

def create_pdf_report(
    original_image: Image.Image,
    heatmap_image: Optional[Image.Image],
    predicted_class: str,
    class_name: str,
    confidence: float,
    probabilities: dict[str, float],
    age: int,
    sex: str,
    localization: str,
    patient_id: str,
    patient_name: str,
    clinical_notes: str,
) -> bytes:

    # ── ReportLab imports ─────────────────────────────────────────────────────

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch, mm

    from reportlab.platypus import (
        HRFlowable,
        Image as RLImage,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    PAGE_W, PAGE_H = A4

    MARGIN = 18 * mm
    INNER_W = PAGE_W - 2 * MARGIN


    # ─────────────────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────────────────

    def hex_color(h: str) -> colors.HexColor:
        return colors.HexColor(h)


    def pil_to_rl(
        img: Image.Image,
        width: float,
        height: float
    ) -> RLImage:

        buf = BytesIO()

        img.save(buf, format="PNG")

        buf.seek(0)

        return RLImage(
            buf,
            width=width,
            height=height
        )


    # ─────────────────────────────────────────────────────────────────────────
    # STYLES
    # ─────────────────────────────────────────────────────────────────────────

    styles = getSampleStyleSheet()


    def style(name, **kw) -> ParagraphStyle:

        base = styles.get(
            name,
            styles["Normal"]
        )

        return ParagraphStyle(
            "_" + name + str(id(kw)),
            parent=base,
            **kw
        )


    s_normal = style(
        "Normal",
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=hex_color(C_NAVY)
    )


    s_muted = style(
        "Normal",
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=hex_color(C_MUTED)
    )


    s_bold = style(
        "Normal",
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=13,
        textColor=hex_color(C_NAVY)
    )


    s_center = style(
        "Normal",
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        alignment=TA_CENTER,
        textColor=hex_color(C_NAVY)
    )


    s_section = style(
        "Heading2",
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=hex_color(C_WHITE),
        spaceBefore=0,
        spaceAfter=0,
        leftIndent=8,
    )


    s_disclaimer = style(
        "Normal",
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=11,
        textColor=hex_color(C_MUTED),
        alignment=TA_CENTER,
    )


    # ─────────────────────────────────────────────────────────────────────────
    # HEADER + FOOTER
    # ─────────────────────────────────────────────────────────────────────────

    report_date = datetime.datetime.now().strftime(
        "%d %B %Y  •  %H:%M"
    )


    def on_page(canvas, doc):

        canvas.saveState()


        # ── Top header bar ────────────────────────────────────────────────────

        canvas.setFillColor(
            hex_color(C_NAVY)
        )

        canvas.rect(
            0,
            PAGE_H - 52,
            PAGE_W,
            52,
            fill=1,
            stroke=0
        )


        # ── Logo mark ─────────────────────────────────────────────────────────

        canvas.setFillColor(
            hex_color(C_BLUE_ACCENT)
        )

        canvas.roundRect(
            MARGIN,
            PAGE_H - 40,
            24,
            24,
            4,
            fill=1,
            stroke=0
        )


        canvas.setFillColor(
            hex_color(C_WHITE)
        )

        canvas.setFont(
            "Helvetica-Bold",
            11
        )

        canvas.drawCentredString(
            MARGIN + 12,
            PAGE_H - 30,
            "DV"
        )


        # ── Product name ──────────────────────────────────────────────────────

        canvas.setFillColor(
            hex_color(C_WHITE)
        )

        canvas.setFont(
            "Helvetica-Bold",
            13
        )

        canvas.drawString(
            MARGIN + 32,
            PAGE_H - 27,
            "DermaVision AI"
        )


        canvas.setFont(
            "Helvetica",
            8
        )

        canvas.setFillColor(
            hex_color("#7ec8d8")
        )

        canvas.drawString(
            MARGIN + 32,
            PAGE_H - 38,
            "Dermatological Image Analysis System"
        )


        # ── Right side ────────────────────────────────────────────────────────

        canvas.setFont(
            "Helvetica",
            8
        )

        canvas.setFillColor(
            hex_color("#7ec8d8")
        )

        canvas.drawRightString(
            PAGE_W - MARGIN,
            PAGE_H - 24,
            f"Report Date: {report_date}"
        )

        canvas.drawRightString(
            PAGE_W - MARGIN,
            PAGE_H - 35,
            f"Patient ID: {patient_id}"
        )


        # ── Thin accent line ──────────────────────────────────────────────────

        canvas.setStrokeColor(
            hex_color(C_BLUE_ACCENT)
        )

        canvas.setLineWidth(2)

        canvas.line(
            0,
            PAGE_H - 54,
            PAGE_W,
            PAGE_H - 54
        )


        # ── Footer ────────────────────────────────────────────────────────────

        canvas.setStrokeColor(
            hex_color(C_SILVER)
        )

        canvas.setLineWidth(0.5)

        canvas.line(
            MARGIN,
            28,
            PAGE_W - MARGIN,
            28
        )


        canvas.setFont(
            "Helvetica-Oblique",
            7
        )

        canvas.setFillColor(
            hex_color(C_MUTED)
        )

        canvas.drawString(
            MARGIN,
            16,
            "CONFIDENTIAL — For research and educational purposes only. Not for clinical diagnosis."
        )


        canvas.drawRightString(
            PAGE_W - MARGIN,
            16,
            f"Page {doc.page}"
        )


        # ── Light background strip ────────────────────────────────────────────

        canvas.setFillColor(
            hex_color(C_OFFWHITE)
        )

        canvas.rect(
            0,
            35,
            PAGE_W,
            PAGE_H - 90,
            fill=1,
            stroke=0
        )


        canvas.restoreState()


    # ─────────────────────────────────────────────────────────────────────────
    # SECTION HEADER
    # ─────────────────────────────────────────────────────────────────────────

    def section_header(
        title: str,
        accent: str = C_SECTION_HDR
    ) -> Table:

        cell = Paragraph(
            title.upper(),
            style(
                "Heading2",
                fontName="Helvetica-Bold",
                fontSize=10,
                leading=14,
                textColor=hex_color(C_SECTION_TEXT),
                spaceBefore=0,
                spaceAfter=0,
                leftIndent=8,
            )
        )


        t = Table(
            [[cell]],
            colWidths=[INNER_W]
        )


        t.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, -1),
                    hex_color("#ffffff")
                ),

                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),

                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),

                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    10
                ),

                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    8
                ),

                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.6,
                    hex_color("#c8d8e0")
                ),

                (
                    "LINEBELOW",
                    (0, 0),
                    (-1, -1),
                    1.5,
                    hex_color("#9db8c6")
                ),
            ])
        )

        return t


    # ─────────────────────────────────────────────────────────────────────────
    # SPACER
    # ─────────────────────────────────────────────────────────────────────────

    def spacer(h: float = 8) -> Spacer:

        return Spacer(
            1,
            h
        )


    # ─────────────────────────────────────────────────────────────────────────
    # DIVIDER
    # ─────────────────────────────────────────────────────────────────────────

    def divider() -> HRFlowable:

        return HRFlowable(
            width="100%",
            thickness=0.5,
            color=hex_color(C_SILVER),
            spaceAfter=6,
            spaceBefore=4
        )


    # ─────────────────────────────────────────────────────────────────────────
    # DATA TABLE
    # ─────────────────────────────────────────────────────────────────────────

    def data_table(
        rows: list,
        col_widths=None,
        header=True
    ) -> Table:

        if col_widths is None:

            col_widths = [
                2.0 * inch,
                INNER_W - 2.0 * inch
            ]


        styled_rows = []


        for i, row in enumerate(rows):

            if i == 0 and header:

                styled_rows.append(
                    [
                        Paragraph(
                            str(c),
                            s_bold
                        )
                        for c in row
                    ]
                )

            else:

                styled_rows.append(
                    [
                        Paragraph(
                            str(c),
                            s_normal
                        )
                        for c in row
                    ]
                )


        t = Table(
            styled_rows,
            colWidths=col_widths
        )


        ts = [

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                hex_color(C_SILVER)
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                5
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                5
            ),

            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                8
            ),
        ]


        if header:

            ts += [

                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    hex_color("#ffffff")
                ),

                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    hex_color("#1e3545")
                ),

                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),

                (
                    "BOX",
                    (0, 0),
                    (-1, 0),
                    0.5,
                    hex_color("#c5d8e2")
                ),

                (
                    "LINEBELOW",
                    (0, 0),
                    (-1, 0),
                    0.8,
                    hex_color("#a8c4d0")
                ),
            ]


        # ── Alternating rows ──────────────────────────────────────────────────

        for r in range(
            1 if header else 0,
            len(rows),
            2
        ):

            ts.append(
                (
                    "BACKGROUND",
                    (0, r),
                    (-1, r),
                    hex_color(C_TEAL_LIGHT)
                )
            )


        t.setStyle(
            TableStyle(ts)
        )

        return t


    # ─────────────────────────────────────────────────────────────────────────
    # PROBABILITY BAR TABLE
    #
    # IMPORTANT:
    # This function stays INSIDE create_pdf_report() because it uses
    # ReportLab objects imported above and local styles/helpers.
    # ─────────────────────────────────────────────────────────────────────────

    def prob_bar_table(
        probabilities: dict[str, float]
    ) -> Table:

        """Render a clean, readable probability distribution table."""

        BAR_W = 110

        rows = []


        # ── Header ────────────────────────────────────────────────────────────

        rows.append([
            Paragraph(
                "Class",
                s_bold
            ),

            Paragraph(
                "Description",
                s_bold
            ),

            Paragraph(
                "Probability",
                s_bold
            ),

            Paragraph(
                "Distribution",
                s_bold
            ),
        ])


        # ── Sort probabilities highest → lowest ───────────────────────────────

        sorted_probs = sorted(
            probabilities.items(),
            key=lambda x: x[1],
            reverse=True
        )


        # Probability column made wider so "Probability" does not break
        # awkwardly across lines.

        col_widths_prob = [
            0.6 * inch,
            2.0 * inch,
            1.0 * inch,
            BAR_W
        ]


        # ── Build each probability row ────────────────────────────────────────

        for cls, prob in sorted_probs:

            full = CLASS_FULL_NAMES.get(
                cls,
                cls
            )


            is_top = (
                cls == predicted_class
            )


            prob_value = float(prob)


            # Keep minimum visible bar for very small probabilities.

            bar_filled = max(
                2,
                min(
                    BAR_W,
                    int(
                        BAR_W * prob_value / 100
                    )
                )
            )


            # Predicted class gets blue accent.
            # Other classes get teal.

            bar_color = (
                C_BLUE_ACCENT
                if is_top
                else C_TEAL
            )


            # ── Filled bar ────────────────────────────────────────────────────

            inner_bar = Table(
                [[" "]],
                colWidths=[bar_filled],
                rowHeights=[10],
            )


            inner_bar.setStyle(
                TableStyle([
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, -1),
                        hex_color(bar_color)
                    ),

                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        0
                    ),

                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        0
                    ),

                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        0
                    ),

                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        0
                    ),
                ])
            )


            # ── Background bar ────────────────────────────────────────────────

            bg_bar = Table(
                [[inner_bar]],
                colWidths=[BAR_W],
                rowHeights=[10],
            )


            bg_bar.setStyle(
                TableStyle([
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, -1),
                        hex_color("#e2edf3")
                    ),

                    (
                        "ALIGN",
                        (0, 0),
                        (-1, -1),
                        "LEFT"
                    ),

                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "MIDDLE"
                    ),

                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        0
                    ),

                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        0
                    ),

                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        0
                    ),

                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        0
                    ),
                ])
            )


            # ─────────────────────────────────────────────────────────────────
            # IMPORTANT FIX:
            #
            # OLD:
            # C_BLUE_ACCENT if is_top else C_SECTION_HDR
            #
            # C_SECTION_HDR = near-white (#f8fafb)
            # Therefore other class text became almost invisible.
            #
            # NEW:
            # C_BLUE_ACCENT if is_top else C_SECTION_TEXT
            #
            # This makes all non-predicted class text dark/readable.
            # ─────────────────────────────────────────────────────────────────

            row_text_color = (
                C_BLUE_ACCENT
                if is_top
                else C_SECTION_TEXT
            )


            label_style = style(
                "Normal",

                fontName=(
                    "Helvetica-Bold"
                    if is_top
                    else "Helvetica"
                ),

                fontSize=9,

                leading=12,

                textColor=hex_color(
                    row_text_color
                ),
            )


            rows.append([
                Paragraph(
                    cls.upper(),
                    label_style
                ),

                Paragraph(
                    full,
                    label_style
                ),

                Paragraph(
                    f"{prob_value:.2f}%",
                    label_style
                ),

                bg_bar,
            ])


        # ── Main table ────────────────────────────────────────────────────────

        t = Table(
            rows,
            colWidths=col_widths_prob,
            repeatRows=1,
        )


        table_style = [

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                hex_color(C_SILVER)
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                6
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                6
            ),

            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                6
            ),

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                hex_color("#eef6f9")
            ),

            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                hex_color("#1e3545")
            ),

            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),

            (
                "BOX",
                (0, 0),
                (-1, 0),
                0.6,
                hex_color("#9db8c6")
            ),

            (
                "LINEBELOW",
                (0, 0),
                (-1, 0),
                1,
                hex_color("#9db8c6")
            ),
        ]


        # ── Alternating row backgrounds ───────────────────────────────────────

        for r in range(
            1,
            len(rows)
        ):

            if r % 2 == 0:

                table_style.append(
                    (
                        "BACKGROUND",
                        (0, r),
                        (-1, r),
                        hex_color("#f8fbfc")
                    )
                )

            else:

                table_style.append(
                    (
                        "BACKGROUND",
                        (0, r),
                        (-1, r),
                        hex_color("#ffffff")
                    )
                )


        # ── Highlight predicted class ─────────────────────────────────────────

        for r, (cls, _) in enumerate(
            sorted_probs,
            start=1
        ):

            if cls == predicted_class:

                table_style.extend([

                    (
                        "BACKGROUND",
                        (0, r),
                        (-1, r),
                        hex_color("#e6f5fa")
                    ),

                    (
                        "LINEABOVE",
                        (0, r),
                        (-1, r),
                        0.8,
                        hex_color(C_BLUE_ACCENT)
                    ),

                    (
                        "LINEBELOW",
                        (0, r),
                        (-1, r),
                        0.8,
                        hex_color(C_BLUE_ACCENT)
                    ),
                ])


        t.setStyle(
            TableStyle(table_style)
        )


        return t


    # ─────────────────────────────────────────────────────────────────────────
    # RISK BADGE
    # ─────────────────────────────────────────────────────────────────────────

    risk_label, risk_color = _risk_level(
        predicted_class
    )


    def risk_badge() -> Table:

        txt = Paragraph(
            f"⬤  {risk_label}",
            style(
                "Normal",
                fontName="Helvetica-Bold",
                fontSize=9,
                textColor=hex_color(C_WHITE),
                alignment=TA_CENTER,
            )
        )


        t = Table(
            [[txt]],
            colWidths=[INNER_W]
        )


        t.setStyle(
            TableStyle([

                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, -1),
                    hex_color(risk_color)
                ),

                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    6
                ),

                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    6
                ),
            ])
        )


        return t


    # ─────────────────────────────────────────────────────────────────────────
    # BUILD STORY
    # ─────────────────────────────────────────────────────────────────────────

    output = BytesIO()


    doc = SimpleDocTemplate(
        output,
        pagesize=A4,

        rightMargin=MARGIN,
        leftMargin=MARGIN,

        topMargin=62,
        bottomMargin=38,
    )


    story: list = []


    # ─────────────────────────────────────────────────────────────────────────
    # REPORT TITLE
    # ─────────────────────────────────────────────────────────────────────────

    story.append(
        spacer(4)
    )


    story.append(
        Paragraph(
            "Dermatological Image Analysis Report",

            style(
                "Title",

                fontName="Helvetica-Bold",

                fontSize=16,

                leading=20,

                alignment=TA_CENTER,

                textColor=hex_color(C_NAVY),

                spaceBefore=0,

                spaceAfter=2
            ),
        )
    )


    story.append(
        Paragraph(
            f"Generated: {report_date}",

            style(
                "Normal",

                fontSize=8,

                alignment=TA_CENTER,

                textColor=hex_color(C_MUTED),

                spaceAfter=10
            ),
        )
    )


    story.append(
        divider()
    )


    # ─────────────────────────────────────────────────────────────────────────
    # RISK BANNER
    # ─────────────────────────────────────────────────────────────────────────

    story.append(
        risk_badge()
    )

    story.append(
        spacer(10)
    )


    # ─────────────────────────────────────────────────────────────────────────
    # 01 | PATIENT INFORMATION
    # ─────────────────────────────────────────────────────────────────────────

    story.append(
        section_header(
            "01  |  Patient Information",
            C_SECTION_HDR
        )
    )


    story.append(
        spacer(4)
    )


    story.append(
        data_table([
            [
                "Parameter",
                "Value"
            ],

            [
                "Patient ID",
                patient_id
            ],

            [
                "Patient Name",
                patient_name or "Not provided"
            ],

            [
                "Age",
                f"{age} years"
            ],

            [
                "Sex",
                sex
            ],

            [
                "Lesion Localization",
                localization.title()
            ],
        ])
    )


    story.append(
        spacer(12)
    )


    # ─────────────────────────────────────────────────────────────────────────
    # 02 | ANALYSIS RESULT
    # ─────────────────────────────────────────────────────────────────────────

    story.append(
        section_header(
            "02  |  Analysis Result",
            C_SECTION_HDR
        )
    )


    story.append(
        spacer(4)
    )


    story.append(
        data_table([
            [
                "Parameter",
                "Result"
            ],

            [
                "Predicted Class Code",
                predicted_class.upper()
            ],

            [
                "Diagnosis",
                class_name
            ],

            [
                "Confidence Score",
                f"{confidence:.2f}%"
            ],

            [
                "Analysis Date",
                report_date
            ],
        ])
    )


    story.append(
        spacer(12)
    )


    # ─────────────────────────────────────────────────────────────────────────
    # 03 | CLINICAL NOTES
    # ─────────────────────────────────────────────────────────────────────────

    story.append(
        section_header(
            "03  |  Clinical Notes",
            C_SECTION_HDR
        )
    )


    story.append(
        spacer(4)
    )


    notes_text = (
        clinical_notes.strip()
        if clinical_notes.strip()
        else "No clinical notes provided."
    )


    notes_table = Table(
        [
            [
                Paragraph(
                    notes_text,
                    s_normal
                )
            ]
        ],

        colWidths=[INNER_W],
    )


    notes_table.setStyle(
        TableStyle([

            (
                "BOX",
                (0, 0),
                (-1, -1),
                0.5,
                hex_color(C_SILVER)
            ),

            (
                "BACKGROUND",
                (0, 0),
                (-1, -1),
                hex_color(C_TEAL_LIGHT)
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                10
            ),

            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                10
            ),
        ])
    )


    story.append(
        notes_table
    )


    story.append(
        spacer(12)
    )


    # ─────────────────────────────────────────────────────────────────────────
    # 04 | VISUAL EXPLANATION
    # ─────────────────────────────────────────────────────────────────────────

    story.append(
        section_header(
            "04  |  Visual Explanation",
            C_SECTION_HDR
        )
    )


    story.append(
        spacer(6)
    )


    IMG_W = 2.5 * inch
    IMG_H = 2.5 * inch


    # ── Build image cells ─────────────────────────────────────────────────────

    img_data = []
    label_data = []


    orig_rl = pil_to_rl(
        original_image,
        IMG_W,
        IMG_H
    )


    img_data.append(
        orig_rl
    )


    label_data.append(
        Paragraph(
            "Original Image\n(with Lesion Region)",
            s_center
        )
    )


    if heatmap_image is not None:

        heat_rl = pil_to_rl(
            heatmap_image,
            IMG_W,
            IMG_H
        )


        img_data.append(
            heat_rl
        )


        label_data.append(
            Paragraph(
                "Attention Heatmap\n(AI Focus Areas)",
                s_center
            )
        )


    n_imgs = len(img_data)

    col_w = INNER_W / n_imgs


    img_table = Table(
        [img_data],
        colWidths=[col_w] * n_imgs
    )


    img_table.setStyle(
        TableStyle([

            (
                "ALIGN",
                (0, 0),
                (-1, -1),
                "CENTER"
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "BOX",
                (0, 0),
                (-1, -1),
                0.5,
                hex_color(C_SILVER)
            ),

            (
                "INNERGRID",
                (0, 0),
                (-1, -1),
                0.5,
                hex_color(C_SILVER)
            ),

            (
                "BACKGROUND",
                (0, 0),
                (-1, -1),
                hex_color(C_WHITE)
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            ),
        ])
    )


    story.append(
        img_table
    )


    # ── Image labels ──────────────────────────────────────────────────────────

    lbl_table = Table(
        [label_data],
        colWidths=[col_w] * n_imgs
    )


    lbl_table.setStyle(
        TableStyle([

            (
                "ALIGN",
                (0, 0),
                (-1, -1),
                "CENTER"
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "BACKGROUND",
                (0, 0),
                (-1, -1),
                hex_color(C_TEAL_LIGHT)
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                5
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                5
            ),

            (
                "BOX",
                (0, 0),
                (-1, -1),
                0.5,
                hex_color(C_SILVER)
            ),

            (
                "INNERGRID",
                (0, 0),
                (-1, -1),
                0.5,
                hex_color(C_SILVER)
            ),
        ])
    )


    story.append(
        lbl_table
    )


    # ── Image note ────────────────────────────────────────────────────────────

    story.append(
        spacer(4)
    )


    story.append(
        Paragraph(
            "Left: Original image with detected lesion region highlighted. "
            "Right: Attention heatmap showing model focus areas "
            "(warm colours = high attention).",
            s_muted,
        )
    )


    story.append(
        spacer(12)
    )


    # ─────────────────────────────────────────────────────────────────────────
    # 05 | CLASS PROBABILITIES
    # ─────────────────────────────────────────────────────────────────────────

    story.append(
        section_header(
            "05  |  Class Probability Distribution",
            C_SECTION_HDR
        )
    )


    story.append(
        spacer(4)
    )


    story.append(
        prob_bar_table(
            probabilities
        )
    )


    story.append(
        spacer(14)
    )


    # ─────────────────────────────────────────────────────────────────────────
    # DISCLAIMER
    # ─────────────────────────────────────────────────────────────────────────

    disclaimer_text = (
        "<b>IMPORTANT NOTICE</b><br/>"
        "This report is generated by an AI-assisted research tool and is intended "
        "solely for research and educational purposes. It does <b>not</b> constitute "
        "a clinical diagnosis. All findings must be reviewed and confirmed by a "
        "qualified dermatologist or medical professional before any clinical "
        "decisions are made."
    )


    disc_table = Table(
        [
            [
                Paragraph(
                    disclaimer_text,
                    s_disclaimer
                )
            ]
        ],

        colWidths=[INNER_W],
    )


    disc_table.setStyle(
        TableStyle([

            (
                "BOX",
                (0, 0),
                (-1, -1),
                1,
                hex_color(C_GOLD)
            ),

            (
                "BACKGROUND",
                (0, 0),
                (-1, -1),
                hex_color("#fffbeb")
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                10
            ),

            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                10
            ),
        ])
    )


    story.append(
        disc_table
    )


    # ─────────────────────────────────────────────────────────────────────────
    # RENDER PDF
    # ─────────────────────────────────────────────────────────────────────────

    doc.build(
        story,
        onFirstPage=on_page,
        onLaterPages=on_page
    )


    return output.getvalue()