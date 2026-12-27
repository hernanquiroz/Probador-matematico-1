"""
Genera un PDF de reporte con los resultados de la evaluación.
"""

from __future__ import annotations

import datetime
import io

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _esc(text: str | None) -> str:
    if not text:
        return ""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def build_results_pdf(
    results: list[dict],
    problems: list[dict],
    stats: dict,
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="Reporte de corrección matemática",
        author="Math Proof Checker",
    )

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontSize=18, spaceAfter=12
    )
    style_h2 = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"], spaceBefore=10, spaceAfter=6
    )
    style_body = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontSize=10,
        leading=13,
        alignment=TA_LEFT,
    )

    story: list = []

    story.append(Paragraph("Reporte de corrección de demostraciones matemáticas", style_title))
    story.append(
        Paragraph(
            f"Fecha: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
            style_body,
        )
    )
    story.append(Spacer(1, 0.4 * cm))

    # ---- Resumen ----
    story.append(Paragraph("Resumen", style_h2))
    summary_data = [
        ["Total de problemas", str(stats.get("total", len(results)))],
        ["Correctos", str(stats.get("correctos", 0))],
        ["Incorrectos", str(stats.get("incorrectos", 0))],
        ["Incompletos", str(stats.get("incompletos", 0))],
        ["Errores de evaluación", str(stats.get("errores", 0))],
    ]
    t = Table(summary_data, colWidths=[7 * cm, 4 * cm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f2f4f7")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 0.6 * cm))

    # ---- Detalle ----
    story.append(Paragraph("Detalle por problema", style_h2))
    problems_map = {p["id"]: p for p in problems}

    for res in results:
        pid = res.get("id", "?")
        veredicto = res.get("veredicto", "desconocido")
        color = {
            "correcto": "#1a7f37",
            "incorrecto": "#b42318",
            "incompleto": "#92400e",
        }.get(veredicto, "#475467")

        story.append(
            Paragraph(
                f'<font color="{color}"><b>Problema {pid} — {veredicto.upper()}</b></font>',
                style_body,
            )
        )

        if res.get("linea_error"):
            story.append(
                Paragraph(f"<b>Línea/paso del error:</b> {_esc(res['linea_error'])}", style_body)
            )
        if res.get("explicacion"):
            story.append(
                Paragraph(f"<b>Explicación:</b> {_esc(res['explicacion'])}", style_body)
            )
        if res.get("correccion"):
            story.append(
                Paragraph(f"<b>Corrección sugerida:</b> {_esc(res['correccion'])}", style_body)
            )
        if res.get("confianza") is not None:
            try:
                conf_pct = int(float(res["confianza"]) * 100)
                story.append(
                    Paragraph(f"<i>Confianza del evaluador: {conf_pct}%</i>", style_body)
                )
            except (TypeError, ValueError):
                pass

        original = problems_map.get(pid, {}).get("content", "")
        if original:
            snippet = original.strip().replace("\n", " ")[:400]
            story.append(
                Paragraph(f"<i>Extracto original:</i> {_esc(snippet)}…", style_body)
            )

        story.append(Spacer(1, 0.35 * cm))

    doc.build(story)
    return buffer.getvalue()
