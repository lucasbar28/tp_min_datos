# Comparación Orange 3 vs Python

Mismo split canónico, mismas 9 variables y mismo target `Cluster_Future` (4 trimestres adelante).
Train: 960 filas (features 2014–2023). Test: 120 filas (features 2024–2025 T1).

| Modelo | Orange Accuracy | Python Accuracy | Orange F1 macro | Python F1 macro | Orange AUC | Python AUC |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.8000 | 0.8000 | 0.5482 | 0.5482 | 0.7109 | 0.7109 |
| Random Forest | 0.7750 | 0.7750 | 0.4837 | 0.4837 | 0.7944 | 0.7944 |
| Logistic Regression | 0.7583 | 0.7583 | 0.4842 | 0.4842 | 0.7608 | 0.7588 |

Notas:
- Orange usa sus learners sobre `Orange.data.Table`; Python usa scikit-learn con los mismos hiperparámetros y semilla 0.
- Para que la comparación sea pareja, Orange usa `SklTreeLearner`; el widget `Tree` del canvas usa el árbol propio de Orange y puede diferir.
- La regresión logística de Orange aplica su preprocesamiento por defecto; Python usa `StandardScaler`.
- `C1` está ausente en el test `t+4`; las métricas macro se calculan sobre las clases presentes.
- AUC de Orange se obtiene con `Orange.evaluation.AUC`; Python se evalúa con el mismo scoring mediante `Orange.evaluation.Results`.
