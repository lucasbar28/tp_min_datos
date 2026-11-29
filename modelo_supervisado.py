from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize

# 1. Cargar el dataset etiquetado
file_path = 'datasetEtiquetado.csv'
df = pd.read_csv(file_path, skiprows=[1, 2])

print("Dimensiones:", df.shape)
print("Columnas:", df.columns.tolist())

# Limpiar columnas numéricas por si acaso
num_cols = ['ADSL', 'Cablemodem', 'Fibra Optica', 'Wireless', 'Otros', 'Total', 
            'Penetracion_Total_Actual', 'Pct_Fibra_Actual', 'Pct_Cablemodem_Actual', 
            'Pct_ADSL_Actual', 'Cambio_Historico_Fibra', 'Cambio_Historico_Cablemodem', 
            'Cambio_Historico_ADSL', 'Pct_Wireless_Actual', 'Cambio_Historico_Wireless', 
            'Pct_Otros_Actual', 'Cambio_Historico_Otros', 'Silhouette']

for col in num_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Definir características (X) y variable objetivo (y)
feature_cols = [
    'Pct_Fibra_Actual', 'Pct_Cablemodem_Actual', 'Pct_ADSL_Actual', 
    'Pct_Wireless_Actual', 'Pct_Otros_Actual', 
    'Cambio_Historico_Fibra', 'Cambio_Historico_Cablemodem', 'Cambio_Historico_ADSL',
    'Penetracion_Total_Actual'
]

# Filtrar nulos si los hay
df_model = df.dropna(subset=feature_cols + ['Cluster', 'Año']).copy()

# División temporal según el plan de trabajo: Train (2014-2023), Test (2024-2026)
train_df = df_model[df_model['Año'] <= 2023]
test_df = df_model[df_model['Año'] >= 2024]

X_train = train_df[feature_cols]
y_train = train_df['Cluster']

X_test = test_df[feature_cols]
y_test = test_df['Cluster']

label_encoder = LabelEncoder()
label_encoder.fit(df_model['Cluster'])
y_train_encoded = label_encoder.transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

print(f"Registros de entrenamiento (2014-2023): {len(X_train)}")
print(f"Registros de prueba (2024-2026): {len(X_test)}")

# 2. Entrenar modelos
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

results = {}
for name, model in models.items():
    uses_encoded_labels = name == "XGBoost"
    fit_target = y_train_encoded if uses_encoded_labels else y_train
    model.fit(X_train, fit_target)
    predicted = model.predict(X_test)
    y_pred = label_encoder.inverse_transform(predicted) if uses_encoded_labels else predicted
    acc = accuracy_score(y_test, y_pred)
    results[name] = {
        "accuracy": acc,
        "model": model,
        "y_pred": y_pred,
        "uses_encoded_labels": uses_encoded_labels,
    }
    print(f"\n--- {name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

plots_dir = Path(__file__).resolve().parent / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)

rf_result = results["Random Forest"]
rf_model = rf_result["model"]

cm_figure, cm_axes = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(
    y_test,
    rf_result["y_pred"],
    labels=sorted(df_model["Cluster"].unique()),
    display_labels=sorted(df_model["Cluster"].unique()),
    cmap="Blues",
    values_format="d",
    colorbar=False,
    ax=cm_axes,
)
cm_axes.set_title("Matriz de confusión - Random Forest (Test 2024-2026)")
cm_figure.tight_layout()
cm_figure.savefig(plots_dir / "matriz_confusion_random_forest.png", dpi=300)
plt.close(cm_figure)

importances = rf_model.feature_importances_
sorted_indices = np.argsort(importances)
importance_figure, importance_axes = plt.subplots(figsize=(8, 6))
importance_axes.barh(
    range(len(sorted_indices)),
    importances[sorted_indices],
    align="center",
    color="#3B82F6",
)
importance_axes.set_yticks(range(len(sorted_indices)))
importance_axes.set_yticklabels([feature_cols[i] for i in sorted_indices])
importance_axes.set_xlabel("Importancia relativa")
importance_axes.set_title("Feature Importance - Random Forest")
importance_figure.tight_layout()
importance_figure.savefig(plots_dir / "feature_importance_random_forest.png", dpi=300)
plt.close(importance_figure)

print(f"\nGráficos guardados en: {plots_dir}")

tscv = TimeSeriesSplit(n_splits=5)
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

tuned_models = {}
for name, (estimator, param_grid) in search_specs.items():
    uses_encoded_labels = name == "XGBoost"
    fit_target = y_train_encoded if uses_encoded_labels else y_train
    search = GridSearchCV(
        estimator,
        param_grid,
        cv=tscv,
        scoring="f1_macro",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, fit_target)
    predicted = search.predict(X_test)
    y_pred = label_encoder.inverse_transform(predicted) if uses_encoded_labels else predicted
    tuned_models[name] = {
        "search": search,
        "model": search.best_estimator_,
        "y_pred": y_pred,
        "cv_f1": search.best_score_,
        "accuracy": accuracy_score(y_test, y_pred),
        "uses_encoded_labels": uses_encoded_labels,
    }
    print(f"\n--- {name} (GridSearchCV + TimeSeriesSplit) ---")
    print(f"Mejores hiperparámetros: {search.best_params_}")
    print(f"F1 macro en validación temporal: {search.best_score_:.4f}")
    print(f"Accuracy en test 2024-2026: {tuned_models[name]['accuracy']:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))


def roc_auc_macro(model, features, target, uses_encoded_labels):
    probability_classes = label_encoder.classes_ if uses_encoded_labels else model.classes_
    probabilities = model.predict_proba(features)
    present = np.isin(probability_classes, np.unique(target))
    probability_classes = probability_classes[present]
    probabilities = probabilities[:, present]
    target_binary = label_binarize(target, classes=probability_classes)
    return roc_auc_score(
        target_binary,
        probabilities,
        average="macro",
        multi_class="ovr",
    )


print("\n--- ROC AUC (One-vs-Rest, macro) ---")
roc_scores = {}
for name, result in results.items():
    roc_scores[name] = roc_auc_macro(
        result["model"],
        X_test,
        y_test,
        result["uses_encoded_labels"],
    )
    print(f"{name}: {roc_scores[name]:.4f}")
for name, result in tuned_models.items():
    roc_scores[f"{name} ajustado"] = roc_auc_macro(
        result["model"],
        X_test,
        y_test,
        result["uses_encoded_labels"],
    )
    print(f"{name} ajustado: {roc_scores[f'{name} ajustado']:.4f}")

best_rf = tuned_models["Random Forest"]["model"]
best_classes = best_rf.classes_
best_probabilities = best_rf.predict_proba(X_test)
present = np.isin(best_classes, np.unique(y_test))
best_classes = best_classes[present]
best_probabilities = best_probabilities[:, present]
best_target_binary = label_binarize(y_test, classes=best_classes)

roc_figure, roc_axes = plt.subplots(figsize=(7, 6))
for index, cluster in enumerate(best_classes):
    false_positive_rate, true_positive_rate, _ = roc_curve(
        best_target_binary[:, index],
        best_probabilities[:, index],
    )
    cluster_auc = roc_auc_score(
        best_target_binary[:, index],
        best_probabilities[:, index],
    )
    roc_axes.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"{cluster} (AUC = {cluster_auc:.3f})",
    )
roc_axes.plot([0, 1], [0, 1], "k--", linewidth=1)
roc_axes.grid(alpha=0.3)
roc_axes.set_xlim([-0.02, 1.02])
roc_axes.set_ylim([-0.02, 1.02])
roc_axes.set_xlabel("False Positive Rate")
roc_axes.set_ylabel("True Positive Rate")
roc_axes.set_title("ROC One-vs-Rest - Random Forest ajustado")
roc_axes.legend(loc="lower right")
roc_figure.tight_layout()
roc_figure.savefig(plots_dir / "roc_curves_random_forest.png", dpi=300)
plt.close(roc_figure)

explainer = shap.TreeExplainer(best_rf)
shap_values = explainer(X_test)
shap_importance = np.abs(shap_values.values).mean(axis=(0, 2))
shap_indices = np.argsort(shap_importance)
shap_figure, shap_axes = plt.subplots(figsize=(8, 6))
shap_axes.barh(
    range(len(shap_indices)),
    shap_importance[shap_indices],
    align="center",
    color="#10B981",
)
shap_axes.set_yticks(range(len(shap_indices)))
shap_axes.set_yticklabels([feature_cols[index] for index in shap_indices])
shap_axes.set_xlabel("Mean |SHAP value|")
shap_axes.set_title("Importancia global SHAP - Random Forest ajustado")
shap_figure.tight_layout()
shap_figure.savefig(plots_dir / "shap_importance_random_forest.png", dpi=300)
plt.close(shap_figure)

print(f"\nGráficos avanzados guardados en: {plots_dir}")
