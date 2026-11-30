from importlib.metadata import entry_points
from pathlib import Path

from orangewidget.utils.filedialogs import RecentPath
from orangewidget.workflow.discovery import WidgetDiscovery
from orangecanvas.registry import WidgetRegistry
from orangecanvas.scheme import Scheme, SchemeLink, SchemeNode
from orangecanvas.scheme.readwrite import scheme_to_ows_stream

RAIZ = Path(__file__).resolve().parent
SALIDA = RAIZ / "flujo_supervisado_orange.ows"

registro = WidgetRegistry()
WidgetDiscovery(registro).run(entry_points(group="orange.widgets"))
descripciones = {widget.id: widget for widget in registro.widgets()}


def crear_nodo(id_widget, titulo, posicion, propiedades=None):
    return SchemeNode(
        descripciones[id_widget],
        title=titulo,
        position=posicion,
        properties=propiedades or {"controlAreaVisible": True},
    )


def ruta_reciente(ruta):
    return RecentPath(str(ruta), None, None, "", "", None)


nodo_train = crear_nodo(
    "orange.widgets.data.file",
    "Train t+4",
    (40.0, 260.0),
    {
        "controlAreaVisible": True,
        "active_path": ruta_reciente(RAIZ / "dataset_supervisado_train.csv"),
        "source": 0,
        "sheet_names": {},
        "url": "",
    },
)
nodo_test = crear_nodo(
    "orange.widgets.data.file",
    "Test t+4",
    (40.0, 430.0),
    {
        "controlAreaVisible": True,
        "active_path": ruta_reciente(RAIZ / "dataset_supervisado_test.csv"),
        "source": 0,
        "sheet_names": {},
        "url": "",
    },
)
nodo_tree = crear_nodo("Orange.widgets.model.owtree", "Decision Tree", (340.0, 80.0))
nodo_rf = crear_nodo(
    "Orange.widgets.model.owrandomforest",
    "Random Forest",
    (340.0, 190.0),
    {"controlAreaVisible": True, "n_estimators": 100, "use_random_state": True},
)
nodo_lr = crear_nodo(
    "Orange.widgets.model.owlogisticregression",
    "Logistic Regression",
    (340.0, 300.0),
    {"controlAreaVisible": True, "penalty_type": 1, "C_index": 61, "class_weight": False},
)
nodo_score = crear_nodo(
    "Orange.widgets.evaluate.owtestandscore",
    "Test & Score",
    (620.0, 260.0),
    {
        "controlAreaVisible": True,
        "resampling": 5,
        "fold_feature_selected": False,
        "class_selection": None,
    },
)
nodo_cm = crear_nodo("Orange.widgets.evaluate.owconfusionmatrix", "Confusion Matrix", (880.0, 160.0))
nodo_roc = crear_nodo("Orange.widgets.evaluate.owrocanalysis", "ROC Analysis", (880.0, 380.0))

esquema = Scheme(
    title="Evaluacion supervisada t+4 - Orange3",
    description="Split canonico: features 2014-2023 vs 2024-2025 T1; target Cluster_Future",
)
for nodo in [
    nodo_train,
    nodo_test,
    nodo_tree,
    nodo_rf,
    nodo_lr,
    nodo_score,
    nodo_cm,
    nodo_roc,
]:
    esquema.add_node(nodo)


def conectar(origen, señal_origen, destino, señal_destino):
    salida = next(s for s in origen.description.outputs if s.name == señal_origen)
    entrada = next(s for s in destino.description.inputs if s.name == señal_destino)
    esquema.add_link(SchemeLink(origen, salida, destino, entrada))


conectar(nodo_train, "Data", nodo_score, "Data")
conectar(nodo_test, "Data", nodo_score, "Test Data")
conectar(nodo_tree, "Learner", nodo_score, "Learner")
conectar(nodo_rf, "Learner", nodo_score, "Learner")
conectar(nodo_lr, "Learner", nodo_score, "Learner")
conectar(nodo_score, "Evaluation Results", nodo_cm, "Evaluation Results")
conectar(nodo_score, "Evaluation Results", nodo_roc, "Evaluation Results")

with SALIDA.open("wb") as archivo:
    scheme_to_ows_stream(esquema, archivo, pretty=True, pickle_fallback=True)

print(f"Flujo generado: {SALIDA}")
