from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

RAIZ = Path(__file__).resolve().parent
DESTINO = RAIZ / "Presentacion_Defensa_Grupo3.pdf"

AZUL = colors.HexColor("#1E3A8A")
GRIS = colors.HexColor("#334155")
FONDO = colors.HexColor("#F8FAFC")

titulo = ParagraphStyle(
    "Titulo",
    fontName="Helvetica-Bold",
    fontSize=28,
    leading=34,
    alignment=TA_CENTER,
    textColor=AZUL,
    spaceAfter=10,
)
subtitulo = ParagraphStyle(
    "Subtitulo",
    fontName="Helvetica",
    fontSize=14,
    leading=18,
    alignment=TA_CENTER,
    textColor=GRIS,
)
encabezado = ParagraphStyle(
    "Encabezado",
    fontName="Helvetica-Bold",
    fontSize=20,
    leading=24,
    textColor=AZUL,
    spaceAfter=10,
)
cuerpo = ParagraphStyle(
    "Cuerpo",
    fontName="Helvetica",
    fontSize=13,
    leading=17,
    textColor=GRIS,
    spaceAfter=6,
)
celda = ParagraphStyle(
    "Celda",
    fontName="Helvetica",
    fontSize=11,
    leading=14,
    textColor=GRIS,
)
celda_encabezado = ParagraphStyle(
    "CeldaEncabezado",
    fontName="Helvetica-Bold",
    fontSize=11,
    leading=14,
    textColor=colors.white,
)


def bloque(texto, estilo=cuerpo):
    return Paragraph(texto, estilo)


def tabla(datos, anchos):
    filas = [[Paragraph(str(v), celda_encabezado) for v in datos[0]]]
    filas += [[Paragraph(str(v), celda) for v in fila] for fila in datos[1:]]
    t = Table(filas, colWidths=anchos, hAlign="CENTER")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), AZUL),
                ("BACKGROUND", (0, 1), (-1, -1), FONDO),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return t


historias = []
historias.append(Spacer(1, 4 * cm))
historias.append(bloque("Segmentación y predicción de la transición tecnológica", titulo))
historias.append(bloque("Internet fijo en Argentina · 2014–2026", subtitulo))
historias.append(Spacer(1, 1.2 * cm))
historias.append(bloque("Trabajo Final de Minería de Datos — Grupo 3", subtitulo))
historias.append(PageBreak())

historias.append(bloque("Problema y corrección", encabezado))
historias.append(bloque("• El flujo original repetía un perfil estático por provincia en 49 trimestres.", cuerpo))
historias.append(bloque("• El modelo predecía el cluster del mismo trimestre: filtrado de identidad.", cuerpo))
historias.append(bloque("• La validación temporal estaba invertida y Orange usaba sampler aleatorio.", cuerpo))
historias.append(Spacer(1, 0.4 * cm))
historias.append(HRFlowable(width="100%", color=colors.HexColor("#CBD5E1")))
historias.append(Spacer(1, 0.4 * cm))
historias.append(bloque("SEGUNDA VERSIÓN", encabezado))
historias.append(bloque("• Una fila real por provincia-trimestre y target Cluster_Future = Cluster[t+4].", cuerpo))
historias.append(bloque("• Train 2014–2023 (960 filas) → Test 2024–2025 T1 (120 filas).", cuerpo))
historias.append(bloque("• Orange y Python comparten archivos, features, hiperparámetros y semilla.", cuerpo))
historias.append(PageBreak())

historias.append(bloque("Metodología", encabezado))
historias.append(
    tabla(
        [
            ["Etapa", "Acción", "Resultado"],
            ["1. Preprocesamiento", "Mezcla tecnológica, cambios interanuales y penetración censal", "1.176 filas, 0 nulos"],
            ["2. Clustering", "k-Means K=4, n_init=10, estandarización", "Silhouette 0.2485"],
            ["3. Target t+4", "Shift de 4 trimestres por provincia", "1.080 filas etiquetadas"],
            ["4. Modelado", "DT, RF, LR y XGBoost con folds expansivos", "Métricas prospectivas"],
        ],
        [4.2 * cm, 15 * cm, 6.5 * cm],
    )
)
historias.append(Spacer(1, 0.6 * cm))
historias.append(bloque("Features: 5 porcentajes tecnológicos, 3 cambios históricos y penetración total. Sin Silhouette como predictor.", cuerpo))
historias.append(PageBreak())

historias.append(bloque("Resultados Python — test t+4", encabezado))
historias.append(
    tabla(
        [
            ["Modelo", "Accuracy", "F1 macro", "ROC AUC"],
            ["Decision Tree", "0.8083", "0.5581", "0.7210"],
            ["Random Forest", "0.8417", "0.6409", "0.7990"],
            ["Logistic Regression", "0.7583", "0.4842", "0.7389"],
            ["XGBoost", "0.7917", "0.4971", "0.7246"],
        ],
        [8 * cm, 4 * cm, 4 * cm, 4 * cm],
    )
)
historias.append(Spacer(1, 0.6 * cm))
historias.append(bloque("Mejor modelo: Random Forest. C1 no aparece en test; C4 tiene solo 10 casos.", cuerpo))
historias.append(bloque("Importancias: ADSL y Cablemódem lideran RF; SHAP prioriza Fibra y ADSL (Spearman 0.8833).", cuerpo))
historias.append(PageBreak())

historias.append(bloque("Orange 3 vs Python", encabezado))
historias.append(
    tabla(
        [
            ["Modelo", "Acc. Orange", "Acc. Python", "F1 Orange", "F1 Python", "AUC Orange", "AUC Python"],
            ["Decision Tree", "0.8000", "0.8000", "0.5482", "0.5482", "0.7109", "0.7109"],
            ["Random Forest", "0.7750", "0.7750", "0.4837", "0.4837", "0.7944", "0.7944"],
            ["Reg. Logística", "0.7583", "0.7583", "0.4842", "0.4842", "0.7608", "0.7588"],
        ],
        [4.6 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm],
    )
)
historias.append(Spacer(1, 0.6 * cm))
historias.append(bloque("Mismo split, mismas features y mismos hiperparámetros. Sin Data Sampler ni fuga de Silhouette.", cuerpo))
historias.append(bloque("La única diferencia material es el preprocesamiento interno de Orange en regresión logística.", cuerpo))
historias.append(PageBreak())

historias.append(bloque("Dashboard del proyecto", encabezado))
historias.append(bloque("• Mapa 3D con pydeck: cluster real, baseline y métrica seleccionada por provincia.", cuerpo))
historias.append(bloque("• Series 2014 T1–2026 T1 de la mezcla tecnológica, apiladas o por líneas.", cuerpo))
historias.append(bloque("• Ranking con punto actual y horizonte t+4; matriz de confusión y asimetría predicha por Random Forest.", cuerpo))
historias.append(bloque("• Proyectado vs. esperado a 4 trimestres: puntos porcentuales para porcentajes y % relativo para penetración.", cuerpo))
historias.append(PageBreak())

historias.append(bloque("Conclusiones", encabezado))
historias.append(bloque("1. Las métricas ya no reconstruyen el presente: anticipan 4 trimestres.", cuerpo))
historias.append(bloque("2. Random Forest es el mejor modelo Python (Accuracy 0.8417, F1 macro 0.6409).", cuerpo))
historias.append(bloque("3. Orange y Python coinciden en Accuracy y F1 cuando se alinea el experimento.", cuerpo))
historias.append(bloque("4. C4 requiere monitoreo específico o ponderación de clases.", cuerpo))
historias.append(bloque("5. La taxonomía es descriptiva: congelarla en 2014–2023 degenera el target; walk-forward da resultados cercanos al azar.", cuerpo))
historias.append(Spacer(1, 0.6 * cm))
historias.append(bloque("Preguntas", subtitulo))

documento = SimpleDocTemplate(
    str(DESTINO),
    pagesize=landscape(A4),
    leftMargin=1.6 * cm,
    rightMargin=1.6 * cm,
    topMargin=1.4 * cm,
    bottomMargin=1.4 * cm,
    title="Presentacion Defensa - Grupo 3",
    author="Grupo 3",
)
documento.build(historias)
print(f"Presentacion generada: {DESTINO}")
