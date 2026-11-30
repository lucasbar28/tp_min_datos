import ast
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RAIZ = Path(__file__).resolve().parent
SALIDA = RAIZ / "evidencias_orange"
FLUJOS = [
    ("limpiezaorangenosupervisadoK-Means.ows", "canvas_clustering_kmeans.png", "Flujo no supervisado — k-Means"),
    ("flujo_supervisado_orange.ows", "canvas_supervisado_test_score.png", "Flujo supervisado — Test on test t+4"),
]


def posicion(texto):
    return ast.literal_eval(texto)


def dibujar(ows, png, titulo):
    import xml.etree.ElementTree as ET

    raiz = ET.parse(RAIZ / ows).getroot()
    nodos = {
        n.attrib["id"]: (n.attrib["title"], posicion(n.attrib["position"]))
        for n in raiz.find("nodes")
    }
    enlaces = [
        (l.get("source_node_id"), l.get("sink_node_id"))
        for l in raiz.find("links")
    ]

    xs = [p[0] for _, p in nodos.values()]
    ys = [p[1] for _, p in nodos.values()]
    ancho = max(220, max(xs) - min(xs) + 240)
    alto = max(240, max(ys) - min(ys) + 200)

    fig, ax = plt.subplots(figsize=(14, 7), facecolor="#0B0F19")
    ax.set_facecolor("#0B0F19")
    ax.set_xlim(min(xs) - 100, min(xs) + ancho)
    ax.set_ylim(max(ys) + 80, min(ys) - 80)
    ax.axis("off")

    for origen, destino in enlaces:
        _, po = nodos[origen]
        _, pd = nodos[destino]
        ax.annotate(
            "",
            xy=pd,
            xytext=po,
            arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.4, shrinkA=55, shrinkB=55),
        )

    for _, (titulo_nodo, (x, y)) in nodos.items():
        caja = FancyBboxPatch(
            (x - 62, y - 20),
            124,
            40,
            boxstyle="round,pad=0.02,rounding_size=6",
            linewidth=1.2,
            edgecolor="#38BDF8",
            facecolor="#1E293B",
        )
        ax.add_patch(caja)
        ax.text(x, y, titulo_nodo, ha="center", va="center", fontsize=7.5, color="#F8FAFC")

    ax.set_title(titulo + "\n(diagrama generado desde el archivo .ows)", color="#E2E8F0", fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(SALIDA / png, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


SALIDA.mkdir(exist_ok=True)
for ows, png, titulo in FLUJOS:
    dibujar(ows, png, titulo)
    print(f"Evidencia generada: {SALIDA / png}")
