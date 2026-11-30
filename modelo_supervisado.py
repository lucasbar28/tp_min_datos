from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preparar_datos import FEATURES, load_supervised_split

RAIZ = Path(__file__).resolve().parent
PLOTS_DIR = RAIZ / "plots"
RESULTADOS_CSV = RAIZ / "resultados_modelos.csv"

df, train_df, test_df = load_supervised_split()

X_train = train_df[FEATURES]
y_train = train_df["Cluster_Future"]
X_test = test_df[FEATURES]
y_test = test_df["Cluster_Future"]

label_encoder = LabelEncoder()
label_encoder.fit(df["Cluster_Future"])
clases = label_encoder.classes_
y_train_encoded = label_encoder.transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

print(f"Registros totales con target t+4: {len(df)}")
print(f"Registros de entrenamiento (features 2014-2023): {len(X_train)}")
print(f"Registros de prueba (features 2024-2025 Q1): {len(X_test)}")
print(f"Clases: {list(clases)}")
print(f"Clases en test: {y_test.value_counts().sort_index().to_dict()}")

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    ),
    "XGBoost": XGBClassifier(
        random_state=42,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="mlogloss",
    ),
}


def expanding_folds(data):
    folds = []
    for anio in range(2018, 2023):
        entrenamiento = data.index[data["Año"] <= anio].to_numpy()
        validacion = data.index[data["Año"] == anio + 1].to_numpy()
        if len(entrenamiento) and len(validacion):
            folds.append((entrenamiento, validacion))
    return folds


cv = expanding_folds(train_df)
print(f"Folds temporales expansivos: {len(cv)}")

resultados = []
for nombre, modelo in models.items():
    usa_codificadas = nombre == "XGBoost"
    objetivo_entrenamiento = y_train_encoded if usa_codificadas else y_train
    modelo.fit(X_train, objetivo_entrenamiento)
    prediccion = modelo.predict(X_test)
    y_pred = label_encoder.inverse_transform(prediccion) if usa_codificadas else prediccion

    probabilidades = modelo.predict_proba(X_test)
    clases_modelo = label_encoder.classes_ if usa_codificadas else modelo.classes_
    presentes = np.isin(clases_modelo, np.unique(y_test))
    probabilidades = probabilidades[:, presentes]
    clases_presentes = clases_modelo[presentes]
    objetivo_binario = label_binarize(y_test, classes=clases_presentes)
    auc = roc_auc_score(objetivo_binario, probabilidades, average="macro", multi_class="ovr")

    fila = {
        "modelo": nombre,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "roc_auc_macro": auc,
        "cv_f1_macro": None,
    }
    resultados.append(fila)

    print(f"\n--- {nombre} ---")
    print(f"Accuracy: {fila['accuracy']:.4f}")
    print(f"F1 macro: {fila['f1_macro']:.4f}")
    print(f"ROC AUC macro: {fila['roc_auc_macro']:.4f}")
    print(classification_report(y_test, y_pred, labels=clases, zero_division=0))

    if nombre == "Random Forest":
        rf_modelo = modelo
        rf_prediccion = y_pred

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

matriz_fig, matriz_ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_prediccion,
    labels=clases,
    display_labels=clases,
    cmap="Blues",
    values_format="d",
    colorbar=False,
    ax=matriz_ax,
)
matriz_ax.set_title("Matriz de confusión - Random Forest (Target t+4)")
matriz_fig.tight_layout()
matriz_fig.savefig(PLOTS_DIR / "matriz_confusion_random_forest.png", dpi=300)
plt.close(matriz_fig)

importancias = rf_modelo.feature_importances_
orden_importancias = np.argsort(importancias)
importancia_fig, importancia_ax = plt.subplots(figsize=(8, 6))
importancia_ax.barh(
    range(len(orden_importancias)),
    importancias[orden_importancias],
    align="center",
    color="#3B82F6",
)
importancia_ax.set_yticks(range(len(orden_importancias)))
importancia_ax.set_yticklabels([FEATURES[i] for i in orden_importancias])
importancia_ax.set_xlabel("Importancia relativa")
importancia_ax.set_title("Feature Importance - Random Forest")
importancia_fig.tight_layout()
importancia_fig.savefig(PLOTS_DIR / "feature_importance_random_forest.png", dpi=300)
plt.close(importancia_fig)

search_specs = {
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {
            "n_estimators": [100, 200],
            "max_depth": [None, 5],
            "min_samples_leaf": [1, 2],
        },
    ),
    "XGBoost": (
        XGBClassifier(random_state=42, eval_metric="mlogloss"),
        {
            "n_estimators": [100, 200],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1],
        },
    ),
}

modelos_ajustados = {}
for nombre, (estimador, grilla) in search_specs.items():
    usa_codificadas = nombre == "XGBoost"
    objetivo_entrenamiento = y_train_encoded if usa_codificadas else y_train
    busqueda = GridSearchCV(
        estimador,
        grilla,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
        refit=True,
    )
    busqueda.fit(X_train, objetivo_entrenamiento)
    prediccion = busqueda.predict(X_test)
    y_pred = label_encoder.inverse_transform(prediccion) if usa_codificadas else prediccion
    mejor_modelo = busqueda.best_estimator_

    probabilidades = mejor_modelo.predict_proba(X_test)
    clases_modelo = label_encoder.classes_ if usa_codificadas else mejor_modelo.classes_
    presentes = np.isin(clases_modelo, np.unique(y_test))
    probabilidades = probabilidades[:, presentes]
    clases_presentes = clases_modelo[presentes]
    objetivo_binario = label_binarize(y_test, classes=clases_presentes)
    auc = roc_auc_score(objetivo_binario, probabilidades, average="macro", multi_class="ovr")

    modelos_ajustados[nombre] = {
        "modelo": mejor_modelo,
        "y_pred": y_pred,
        "cv_f1": busqueda.best_score_,
    }
    for fila in resultados:
        if fila["modelo"] == nombre:
            fila["cv_f1_macro"] = busqueda.best_score_
            fila["mejores_parametros"] = str(busqueda.best_params_)
            fila["accuracy_ajustado"] = accuracy_score(y_test, y_pred)
            fila["f1_macro_ajustado"] = f1_score(y_test, y_pred, average="macro", zero_division=0)
            fila["roc_auc_macro_ajustado"] = auc

    print(f"\n--- {nombre} (GridSearchCV + folds expansivos) ---")
    print(f"Mejores hiperparámetros: {busqueda.best_params_}")
    print(f"F1 macro en validación temporal: {busqueda.best_score_:.4f}")
    print(f"Accuracy en test t+4: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, labels=clases, zero_division=0))

mejor_rf = modelos_ajustados["Random Forest"]["modelo"]
clases_rf = mejor_rf.classes_
probabilidades_rf = mejor_rf.predict_proba(X_test)
presentes_rf = np.isin(clases_rf, np.unique(y_test))
clases_rf = clases_rf[presentes_rf]
probabilidades_rf = probabilidades_rf[:, presentes_rf]
objetivo_binario_rf = label_binarize(y_test, classes=clases_rf)

roc_fig, roc_ax = plt.subplots(figsize=(7, 6))
for indice, cluster in enumerate(clases_rf):
    tasa_falsos, tasa_verdaderos, _ = roc_curve(
        objetivo_binario_rf[:, indice],
        probabilidades_rf[:, indice],
    )
    auc_cluster = roc_auc_score(
        objetivo_binario_rf[:, indice],
        probabilidades_rf[:, indice],
    )
    roc_ax.plot(
        tasa_falsos,
        tasa_verdaderos,
        label=f"{cluster} (AUC = {auc_cluster:.3f})",
    )
roc_ax.plot([0, 1], [0, 1], "k--", linewidth=1)
roc_ax.grid(alpha=0.3)
roc_ax.set_xlim([-0.02, 1.02])
roc_ax.set_ylim([-0.02, 1.02])
roc_ax.set_xlabel("False Positive Rate")
roc_ax.set_ylabel("True Positive Rate")
roc_ax.set_title("ROC One-vs-Rest - Random Forest ajustado (t+4)")
roc_ax.legend(loc="lower right")
roc_fig.tight_layout()
roc_fig.savefig(PLOTS_DIR / "roc_curves_random_forest.png", dpi=300)
plt.close(roc_fig)

explicador = shap.TreeExplainer(mejor_rf)
valores_shap = explicador(X_test)
importancia_shap = np.abs(valores_shap.values).mean(axis=(0, 2))
orden_shap = np.argsort(importancia_shap)
shap_fig, shap_ax = plt.subplots(figsize=(8, 6))
shap_ax.barh(
    range(len(orden_shap)),
    importancia_shap[orden_shap],
    align="center",
    color="#10B981",
)
shap_ax.set_yticks(range(len(orden_shap)))
shap_ax.set_yticklabels([FEATURES[index] for index in orden_shap])
shap_ax.set_xlabel("Mean |SHAP value|")
shap_ax.set_title("Importancia global SHAP - Random Forest ajustado (t+4)")
shap_fig.tight_layout()
shap_fig.savefig(PLOTS_DIR / "shap_importance_random_forest.png", dpi=300)
plt.close(shap_fig)

resultados_df = pd.DataFrame(resultados)
resultados_df.to_csv(RESULTADOS_CSV, index=False, encoding="utf-8")
print(f"\nResultados guardados en: {RESULTADOS_CSV}")
print(f"Gráficos guardados en: {PLOTS_DIR}")
