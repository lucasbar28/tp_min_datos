# tp_min_datos — Segmentación y predicción de la transición tecnológica de internet fijo en Argentina

Proyecto final de Minería de Datos — **Grupo 3**.

El objetivo es transformar los accesos de internet fijo por provincia y trimestre en perfiles tecnológicos y comparar modelos de **Orange 3** y **Python** que predicen el perfil tecnológico **4 trimestres adelante** (`Cluster_Future`) usando solo variables disponibles en el trimestre de origen.

> **Nota de integridad:** la versión anterior tenía dos fallas conceptuales: (1) el preprocesamiento resumía cada provincia en un perfil estático y lo repetía en 49 trimestres; (2) el modelo supervisado predecía el cluster del **mismo** trimestre que usaba como entrada. Ambas fueron corregidas. Los resultados actuales son **t+4** y ya no son reconstrucción del presente. No usar métricas anteriores (Accuracy 0.9352, AUC 0.9918, etc.).

---

## 1. Estructura del repositorio

```text
tp_min_datos/
├── README.md
├── Informe_Tecnico_Final_Grupo3.md / .pdf
├── Informe_app_py.md
├── Presentacion_Defensa_Grupo3.pdf
├── Plan_Trabajo_Grupo3.pdf
├── INFORMACION_DATASETS_DOCENTE.html
│
├── Internet Accesos Tecnologias Provincias .csv
├── c2022_tp_c_resumen.csv
├── datasetEtiquetado.csv
├── dataset_supervisado.csv
├── dataset_supervisado_train.csv
├── dataset_supervisado_test.csv
│
├── limpiezaorangenosupervisadoK-Means.ows
├── arreglar_flujo_no_supervisado.py
├── flujo_supervisado_orange.ows
├── generar_flujo_orange.py
│
├── preparar_datos.py
├── modelo_supervisado.py
├── comparar_modelos.py
├── comparacion_orange_python.csv / .md
├── resultados_modelos.csv
├── generar_informe_pdf.py
├── generar_presentacion.py
├── generar_evidencias.py
├── app.py
├── mapa_3d_modelos.py
├── mapa_3d_modelos_argentina.html
│
├── evidencias_orange/
└── plots/
```

### Datasets

| Archivo | Contenido |
| :--- | :--- |
| `Internet Accesos Tecnologias Provincias .csv` | Serie original separada por `;`: 1.176 registros, 24 provincias × 49 trimestres (2014 T1–2026 T1). |
| `c2022_tp_c_resumen.csv` | Población por provincia del Censo 2022, usada para la penetración por 100 habitantes. |
| `datasetEtiquetado.csv` | Salida del flujo no supervisado: 1.176 filas × 22 columnas, con `Silhouette` y `Cluster` (C1–C4). |
| `dataset_supervisado.csv` | 1.080 filas con target `Cluster_Future` = cluster 4 trimestres después, por provincia. |
| `dataset_supervisado_train.csv` | 960 filas, features de 2014–2023. |
| `dataset_supervisado_test.csv` | 120 filas, features de 2024–2025 T1 (no hay 2027 para etiquetar 2026 T1). |
| `mapa_3d_modelos.py` / `mapa_3d_modelos_argentina.html` | Visualización 3D adicional del proyecto, generada por `mapa_3d_modelos.py`. |

### Flujos y código

| Archivo | Descripción |
| :--- | :--- |
| `limpiezaorangenosupervisadoK-Means.ows` | Canvas 1: `Python Script → Select Columns → Preprocess → Distances → Hierarchical/k-Means → Silhouette/MDS → Merge Data → Save Data`. 16 nodos, 16 enlaces. |
| `arreglar_flujo_no_supervisado.py` | Fija el `scriptText` activo del nodo 13 (antes era un perfil estático) y actualiza las rutas de los `File` al directorio del proyecto. |
| `flujo_supervisado_orange.ows` | Canvas 2 regenerado: dos `File` (train/test), tres learners, `Test & Score` en modo *Test on test*, `Confusion Matrix` y `ROC Analysis`. 8 nodos, 7 enlaces. Sin `Data Sampler` ni `Silhouette` como predictor. |
| `generar_flujo_orange.py` | Regenera el `.ows` supervisado de forma reproducible. |
| `preparar_datos.py` | Genera el target `t+4` y los tres CSV canónicos. |
| `modelo_supervisado.py` | Entrena DT, RF, LR y XGBoost; validación con folds expansivos; ROC, SHAP y `resultados_modelos.csv`. |
| `comparar_modelos.py` | Evalúa los mismos modelos en Orange y Python con split/features idénticos; escribe `comparacion_orange_python.csv/.md`. |
| `generar_informe_pdf.py` | Convierte `Informe_Tecnico_Final_Grupo3.md` a PDF con tablas y código formateados. |
| `generar_presentacion.py` | Regenera `Presentacion_Defensa_Grupo3.pdf` con 7 diapositivas y métricas `t+4`. |
| `generar_evidencias.py` | Dibuja los diagramas de `evidencias_orange/` directamente desde los `.ows`. |
| `app.py` | Dashboard Streamlit **Evolución del Internet en Argentina - 3D**: mapa pydeck, series tecnológicas t+4, diagnóstico del Random Forest y comparación proyectado vs. esperado. |

---

## 2. Metodología

### Fase 1 — Preprocesamiento

Para cada provincia y trimestre:

```text
Pct_Tecnologia_Actual = Accesos_Tecnologia / Total × 100
Penetracion_Total_Actual = Total / Población_Censo_2022 × 100
Cambio_Historico_Tecnologia = Pct_Actual − Pct_mismo_trimestre_año_anterior
```

El cambio interanual usa `diff(4)` dentro de cada provincia; el primer año se inicializa en 0. Verificación: 0 nulos, sin duplicados provincia-trimestre y suma de tecnologías ≈ 100.

### Fase 2 — Clustering no supervisado

- Estandarización de variables numéricas.
- `k-Means (K=4, n_init=10, max_iter=60)` más clustering jerárquico de apoyo.
- *Silhouette* promedio: **0.2485**.
- Salida: `datasetEtiquetado.csv`.

Los centroides se usan como **taxonomía descriptiva fija** para definir etiquetas.

### Fase 3 — Modelado supervisado `t+4`

```text
Cluster_Future = Cluster desplazado 4 trimestres hacia adelante dentro de cada provincia

Train: features 2014–2023 → 960 filas
Test:  features 2024–2025 T1 → 120 filas
```

- 9 features, sin `Silhouette`, sin accesos crudos y sin `Cluster` contemporáneo.
- Orden cronológico ascendente antes de cualquier validación.
- `Test & Score` de Orange usa los mismos dos archivos; no hay partición aleatoria 80/20.

### Fase 4 — Evaluación avanzada

- `GridSearchCV` con 5 folds **expansivos hacia adelante** (entrena ≤ 2018…≤ 2022, valida 2019…2023) y *F1 macro*.
- ROC AUC One-vs-Rest, *Feature Importance* y SHAP.
- Tabla comparativa Orange vs Python con hiperparámetros y semilla alineados.

---

## 3. Resultados

### Métricas Python en test `t+4`

| Modelo | Accuracy | F1 macro | ROC AUC macro |
| :--- | ---: | ---: | ---: |
| Decision Tree | 0.8083 | 0.5581 | 0.7210 |
| Random Forest | **0.8417** | **0.6409** | **0.7990** |
| Logistic Regression | 0.7583 | 0.4842 | 0.7389 |
| XGBoost | 0.7917 | 0.4971 | 0.7246 |

### Optimización temporal

| Modelo | Mejores parámetros | F1 macro CV | Accuracy test |
| :--- | :--- | ---: | ---: |
| Random Forest | `max_depth=None`, `min_samples_leaf=1`, `n_estimators=200` | 0.5738 | 0.8333 |
| XGBoost | `learning_rate=0.1`, `max_depth=5`, `n_estimators=200` | 0.5764 | 0.8167 |

### Comparación Orange 3 vs Python

| Modelo | Orange Accuracy | Python Accuracy | Orange F1 | Python F1 | Orange AUC | Python AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.8000 | 0.8000 | 0.5482 | 0.5482 | 0.7109 | 0.7109 |
| Random Forest | 0.7750 | 0.7750 | 0.4837 | 0.4837 | 0.7944 | 0.7944 |
| Logistic Regression | 0.7583 | 0.7583 | 0.4842 | 0.4842 | 0.7608 | 0.7588 |

Detalle completo en `comparacion_orange_python.md` y `comparacion_orange_python.csv`.

### Variables más influyentes

- *Feature Importance* (RF ajustado): `Pct_ADSL_Actual`, `Pct_Cablemodem_Actual`, `Pct_Fibra_Actual`, `Penetracion_Total_Actual`, `Cambio_Historico_Fibra`.
- SHAP global: `Pct_Fibra_Actual`, `Pct_ADSL_Actual`, `Pct_Cablemodem_Actual`, `Cambio_Historico_Fibra`, `Penetracion_Total_Actual`.
- Correlación de Spearman entre rankings: **0.8833**.

### Dashboard (`app.py`)

- Mapa 3D con pydeck: cluster real por provincia, columna blanca de baseline y columna roja de la métrica seleccionada, con filtros de año, trimestre y provincia.
- Evolución trimestral 2014 T1–2026 T1 de las cinco tecnologías, en vista apilada o de líneas, para el promedio nacional o una provincia.
- Ranking provincial con punto actual y trayectoria al horizonte `t+4`; matriz de confusión y lectura del Random Forest en el test prospectivo.
- Asimetría anual `Cluster` real vs. `Pred_Cluster_Future` (predicción del Random Forest) y gráfico *proyectado vs. esperado* a 4 trimestres, gobernado por el selector de métrica: puntos porcentuales para porcentajes y % relativo para `Penetración total`.
- Detalle técnico y de uso en `Informe_app_py.md`. `mapa_3d_modelos.py` y `mapa_3d_modelos_argentina.html` permanecen como visualización 3D adicional.

---

## 4. Reproducción

### Dependencias

```text
Python 3.14
streamlit==1.67.0
pydeck==0.9.3
pandas==3.0.6
numpy==2.5.3
plotly==7.1.0
scikit-learn==1.9.1
orange3==3.41.0
xgboost==3.4.1
shap==0.54.1
PyQt6==6.12.1
```

```powershell
python -m pip install -r requirements.txt
python -m pip install orange3==3.41.0 xgboost==3.4.1 shap==0.54.1 PyQt6==6.12.1
```

### Orden recomendado

```powershell
python arreglar_flujo_no_supervisado.py
python preparar_datos.py
python generar_flujo_orange.py
python comparar_modelos.py
python modelo_supervisado.py
python generar_informe_pdf.py
python generar_presentacion.py
python generar_evidencias.py
```

Para inspeccionar los Canvas:

```powershell
python -m Orange.canvas "limpiezaorangenosupervisadoK-Means.ows"
python -m Orange.canvas "flujo_supervisado_orange.ows"
```

Para abrir el dashboard:

```powershell
streamlit run app.py
```

---

## 5. Evidencias generadas

| Archivo | Contenido |
| :--- | :--- |
| `resultados_modelos.csv` | Métricas Python por modelo, incluidas las versiones ajustadas. |
| `comparacion_orange_python.csv/.md` | Tabla comparativa Orange vs Python. |
| `plots/matriz_confusion_random_forest.png` | Matriz de confusión en el test `t+4`. |
| `plots/feature_importance_random_forest.png` | Importancia relativa de Random Forest. |
| `plots/roc_curves_random_forest.png` | Curvas ROC One-vs-Rest del Random Forest ajustado. |
| `plots/shap_importance_random_forest.png` | Importancia global SHAP. |
| `mapa_3d_modelos_argentina.html` | Visualización 3D original generada por `mapa_3d_modelos.py`. |
| `evidencias_orange/` | Diagramas generados desde los `.ows` con nodos, títulos y enlaces actuales. |

---

## 6. Limitaciones y decisiones técnicas

1. **Taxonomía descriptiva:** los centroides se definen con todo el histórico. Esto evita un target degenerado (centroides congelados en 2014–2023 clasifican todo el test como C2) pero significa que la definición de clases no es estrictamente *walk-forward*. La alternativa walk-forward dio resultados ≈ azar y se descartó.
2. **Clases ausentes y desbalance:** `C1` no aparece en el test `t+4` y `C4` tiene 10 casos. Las métricas macro bajas reflejan ese desbalance real.
3. **RF en la tabla comparativa:** se usa semilla 0 para igualar Orange GUI; `modelo_supervisado.py` usa semilla 42, por lo que sus cifras difieren levemente.
4. **Tree en Orange GUI:** el widget `Tree` usa el árbol propio de Orange; la tabla comparativa usa `SklTreeLearner` para que la comparación con scikit-learn sea pareja.
5. **Ventana de test:** con target `t+4`, 2026 T1 queda sin etiqueta observable, por eso el test termina en 2025 T1. El dashboard completa ese horizonte con `Pred_Cluster_Future`, generado por el Random Forest.
6. **Capturas y entregables:** informe, presentación y diagramas se regeneran con `generar_informe_pdf.py`, `generar_presentacion.py` y `generar_evidencias.py`; el plan de trabajo sigue pendiente de actualización.
7. **Mapas:** `app.py` contiene el mapa pydeck del dashboard y `mapa_3d_modelos.py` genera `mapa_3d_modelos_argentina.html` como visualización adicional.

---

## 7. Estado verificado

- Dataset etiquetado: 1.176 filas, 22 columnas, 0 nulos.
- Dataset supervisado: 1.080 filas, 960 train / 120 test, target `Cluster_Future`.
- Flujos Orange: 16 nodos/16 enlaces (no supervisado) y 8 nodos/7 enlaces (supervisado), ambos con XML válido.
- `python -m py_compile` sin errores para todos los `.py`; `app.py` actual importado sin errores.
- Comparación Orange/Python exportada en CSV y Markdown.
- Asserts del dataset: 1.176 filas, 24 provincias, 49 trimestres, conteos `429/247/452/48` y `C1 == 0` en test.
- `app.py` y `Informe_app_py.md` actualizados con el dashboard vigente; `mapa_3d_modelos.py` y `mapa_3d_modelos_argentina.html` conservados como visualización adicional.
- Gráficos regenerados con el nuevo target; dependencias de `requirements.txt` fijadas.

---

**Grupo 3 — TP de Minería de Datos.**
