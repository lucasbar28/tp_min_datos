import warnings

import numpy as np
import pandas as pd
from Orange.classification import LogisticRegressionLearner, RandomForestLearner, SklTreeLearner
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.evaluation import AUC, CA, F1, Results, TestOnTestData
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preparar_datos import FEATURES, load_supervised_split

warnings.filterwarnings("ignore", category=FutureWarning)

RAIZ = __import__("pathlib").Path(__file__).resolve().parent
ARCHIVO_CSV = RAIZ / "comparacion_orange_python.csv"
ARCHIVO_MD = RAIZ / "comparacion_orange_python.md"

df, train_df, test_df = load_supervised_split()
clases = sorted(df["Cluster_Future"].unique())
clases_cluster = sorted(df["Cluster"].unique())

dominio = Domain(
    [ContinuousVariable(columna) for columna in FEATURES],
    DiscreteVariable("Cluster_Future", values=clases),
    metas=[
        StringVariable("Provincia"),
        ContinuousVariable("Año"),
        ContinuousVariable("Trimestre"),
        ContinuousVariable("Periodo"),
        DiscreteVariable("Cluster", values=clases_cluster),
    ],
)


def crear_tabla(datos):
    X = datos[FEATURES].to_numpy(dtype=float)
    y = np.array([clases.index(valor) for valor in datos["Cluster_Future"]], dtype=float).reshape(-1, 1)
    metadatos = np.empty((len(datos), 5), dtype=object)
    metadatos[:, 0] = datos["Provincia"].to_numpy(dtype=object)
    metadatos[:, 1] = datos["Año"].to_numpy(dtype=float)
    metadatos[:, 2] = datos["Trimestre"].to_numpy(dtype=float)
    metadatos[:, 3] = datos["Periodo"].to_numpy(dtype=float)
    metadatos[:, 4] = np.array([clases_cluster.index(valor) for valor in datos["Cluster"]], dtype=float)
    return Table.from_numpy(dominio, X, y, metadatos)


entrenamiento_orange = crear_tabla(train_df)
prueba_orange = crear_tabla(test_df)

nombres = ["Decision Tree", "Random Forest", "Logistic Regression"]
learners_orange = [
    SklTreeLearner(random_state=0),
    RandomForestLearner(n_estimators=100, random_state=0),
    LogisticRegressionLearner(max_iter=10000, random_state=0),
]
resultados_orange = TestOnTestData(entrenamiento_orange, prueba_orange, learners_orange)

modelos_python = [
    DecisionTreeClassifier(random_state=0),
    RandomForestClassifier(n_estimators=100, random_state=0),
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000, random_state=0)),
]

X_train = train_df[FEATURES]
y_train = train_df["Cluster_Future"]
X_test = test_df[FEATURES]
y_test = test_df["Cluster_Future"]
codificador = LabelEncoder().fit(clases)

predicciones = []
probabilidades = []
for modelo in modelos_python:
    modelo.fit(X_train, y_train)
    predicciones.append(codificador.transform(modelo.predict(X_test)))
    probabilidades.append(modelo.predict_proba(X_test))

resultados_python = Results(
    nmethods=len(modelos_python),
    nrows=len(test_df),
    nclasses=len(clases),
)
resultados_python.domain = dominio
resultados_python.actual = codificador.transform(y_test)
resultados_python.predicted = np.array(predicciones)
resultados_python.probabilities = np.array(probabilidades)

filas = []
for indice, nombre in enumerate(nombres):
    filas.append(
        {
            "modelo": nombre,
            "orange_accuracy": CA(resultados_orange)[indice],
            "python_accuracy": CA(resultados_python)[indice],
            "orange_f1_macro": F1(resultados_orange, average="macro")[indice],
            "python_f1_macro": F1(resultados_python, average="macro")[indice],
            "orange_auc_macro": AUC(resultados_orange)[indice],
            "python_auc_macro": AUC(resultados_python)[indice],
        }
    )

comparacion = pd.DataFrame(filas)
for columna in ["accuracy", "f1_macro", "auc_macro"]:
    comparacion[f"diferencia_{columna}"] = (
        comparacion[f"orange_{columna}"] - comparacion[f"python_{columna}"]
    )
comparacion.to_csv(ARCHIVO_CSV, index=False, encoding="utf-8")

lineas = [
    "# Comparación Orange 3 vs Python",
    "",
    "Mismo split canónico, mismas 9 variables y mismo target `Cluster_Future` (4 trimestres adelante).",
    "Train: 960 filas (features 2014–2023). Test: 120 filas (features 2024–2025 T1).",
    "",
    "| Modelo | Orange Accuracy | Python Accuracy | Orange F1 macro | Python F1 macro | Orange AUC | Python AUC |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for _, fila in comparacion.iterrows():
    lineas.append(
        f"| {fila['modelo']} | {fila['orange_accuracy']:.4f} | {fila['python_accuracy']:.4f} | "
        f"{fila['orange_f1_macro']:.4f} | {fila['python_f1_macro']:.4f} | "
        f"{fila['orange_auc_macro']:.4f} | {fila['python_auc_macro']:.4f} |"
    )
lineas.extend(
    [
        "",
        "Notas:",
        "- Orange usa sus learners sobre `Orange.data.Table`; Python usa scikit-learn con los mismos hiperparámetros y semilla 0.",
        "- Para que la comparación sea pareja, Orange usa `SklTreeLearner`; el widget `Tree` del canvas usa el árbol propio de Orange y puede diferir.",
        "- La regresión logística de Orange aplica su preprocesamiento por defecto; Python usa `StandardScaler`.",
        "- `C1` está ausente en el test `t+4`; las métricas macro se calculan sobre las clases presentes.",
        "- AUC de Orange se obtiene con `Orange.evaluation.AUC`; Python se evalúa con el mismo scoring mediante `Orange.evaluation.Results`.",
    ]
)
ARCHIVO_MD.write_text("\n".join(lineas) + "\n", encoding="utf-8")

print(comparacion.to_string(index=False))
print(f"\nTabla guardada en: {ARCHIVO_CSV}")
print(f"Markdown guardado en: {ARCHIVO_MD}")
