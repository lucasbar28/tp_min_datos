import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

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

print(f"Registros de entrenamiento (2014-2023): {len(X_train)}")
print(f"Registros de prueba (2024-2026): {len(X_test)}")

# 2. Entrenar modelos
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {
        "accuracy": acc,
        "model": model,
        "y_pred": y_pred
    }
    print(f"\n--- {name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))