import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

RAIZ = Path(__file__).resolve().parent
ORIGEN = RAIZ / "Informe_Tecnico_Final_Grupo3.md"
DESTINO = RAIZ / "Informe_Tecnico_Final_Grupo3.pdf"

estilos = getSampleStyleSheet()
titulo = ParagraphStyle(
    "Titulo",
    parent=estilos["Title"],
    fontName="Helvetica-Bold",
    fontSize=18,
    leading=22,
    spaceAfter=12,
    textColor=colors.HexColor("#0F172A"),
)
seccion = ParagraphStyle(
    "Seccion",
    parent=estilos["Heading2"],
    fontName="Helvetica-Bold",
    fontSize=13,
    leading=16,
    spaceBefore=12,
    spaceAfter=6,
    textColor=colors.HexColor("#1E3A8A"),
)
subseccion = ParagraphStyle(
    "Subseccion",
    parent=estilos["Heading3"],
    fontName="Helvetica-Bold",
    fontSize=11,
    leading=14,
    spaceBefore=8,
    spaceAfter=4,
    textColor=colors.HexColor("#334155"),
)
cuerpo = ParagraphStyle(
    "Cuerpo",
    parent=estilos["BodyText"],
    fontName="Helvetica",
    fontSize=9,
    leading=12.5,
    alignment=TA_LEFT,
    spaceAfter=5,
)
lista = ParagraphStyle(
    "Lista",
    parent=cuerpo,
    leftIndent=12,
    bulletIndent=2,
    spaceAfter=3,
)
codigo = ParagraphStyle(
    "Codigo",
    parent=estilos["Code"],
    fontName="Courier",
    fontSize=8,
    leading=10.5,
    backColor=colors.HexColor("#F1F5F9"),
    borderPadding=5,
    spaceBefore=4,
    spaceAfter=6,
)


def limpiar(texto):
    return texto.replace("**", "").replace("*", "").replace("`", "").strip()


def construir_tabla(filas):
    celdas = []
    for fila in filas:
        if re.fullmatch(r"[\s:\-]+", "|".join(fila)):
            continue
        celdas.append(
            [
                Paragraph(limpiar(celda), ParagraphStyle("Celda", parent=cuerpo, fontSize=8, leading=10))
                for celda in fila
            ]
        )
    if not celdas:
        return None
    ancho = 17 * cm / len(celdas[0])
    tabla = Table(celdas, colWidths=[ancho] * len(celdas[0]), repeatRows=1)
    tabla.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return tabla


lineas = ORIGEN.read_text(encoding="utf-8").splitlines()
elementos = []
i = 0
while i < len(lineas):
    linea_cruda = lineas[i]
    linea = linea_cruda.rstrip()
    if not linea.strip():
        i += 1
        continue
    if linea.startswith("```"):
        bloque = []
        i += 1
        while i < len(lineas) and not lineas[i].startswith("```"):
            bloque.append(lineas[i])
            i += 1
        i += 1
        elementos.append(Preformatted("\n".join(bloque), codigo))
        continue
    if linea.strip() == "---":
        elementos.append(HRFlowable(width="100%", color=colors.HexColor("#CBD5E1"), spaceBefore=6, spaceAfter=6))
        i += 1
        continue
    if linea.startswith("# "):
        elementos.append(Paragraph(limpiar(linea[2:]), titulo))
        i += 1
        continue
    if linea.startswith("## "):
        elementos.append(Paragraph(limpiar(linea[3:]), seccion))
        i += 1
        continue
    if linea.startswith("### "):
        elementos.append(Paragraph(limpiar(linea[4:]), subseccion))
        i += 1
        continue
    if linea.lstrip().startswith("|") and i + 1 < len(lineas) and lineas[i + 1].lstrip().startswith("|"):
        filas = []
        while i < len(lineas) and lineas[i].lstrip().startswith("|"):
            filas.append([celda.strip() for celda in lineas[i].strip().strip("|").split("|")])
            i += 1
        tabla = construir_tabla(filas)
        if tabla:
            elementos.append(tabla)
            elementos.append(Spacer(1, 6))
        continue
    if re.match(r"^\s*[-*]\s+", linea):
        elementos.append(Paragraph(limpiar(re.sub(r"^\s*[-*]\s+", "", linea)), lista, bulletText="•"))
        i += 1
        continue
    if re.match(r"^\s*\d+\.\s+", linea):
        elementos.append(Paragraph(limpiar(re.sub(r"^\s*\d+\.\s+", "", linea)), lista, bulletText="•"))
        i += 1
        continue
    bloque_texto = [limpiar(linea) + ("<br/>" if linea_cruda.endswith("  ") else "")]
    i += 1
    while i < len(lineas):
        siguiente_cruda = lineas[i]
        siguiente = siguiente_cruda.rstrip()
        if (
            not siguiente.strip()
            or siguiente.startswith("#")
            or siguiente.startswith("```")
            or siguiente.strip() == "---"
            or siguiente.lstrip().startswith("|")
            or re.match(r"^\s*[-*]\s+", siguiente)
            or re.match(r"^\s*\d+\.\s+", siguiente)
        ):
            break
        bloque_texto.append(limpiar(siguiente) + ("<br/>" if siguiente_cruda.endswith("  ") else ""))
        i += 1
    elementos.append(Paragraph(" ".join(bloque_texto), cuerpo))

documento = SimpleDocTemplate(
    str(DESTINO),
    pagesize=A4,
    leftMargin=2 * cm,
    rightMargin=2 * cm,
    topMargin=2 * cm,
    bottomMargin=2 * cm,
    title="Informe Tecnico Final - Grupo 3",
    author="Grupo 3",
)
documento.build(elementos)
print(f"PDF generado: {DESTINO}")
