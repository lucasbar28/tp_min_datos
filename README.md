# tp_min_datos — Segmentación y predicción de la transición tecnológica de internet fijo en Argentina

Proyecto final de Minería de Datos — **Grupo 3**.

El objetivo es transformar los accesos de internet fijo por provincia y trimestre en perfiles tecnológicos, segmentarlos sin supervisión y evaluar modelos supervisados capaces de clasificar trimestres futuros. El flujo es híbrido: **Orange 3** para preparación/clustering y evaluación visual, y **Python** para modelado temporal, optimización y explicabilidad.

> **Nota de integridad:** durante la verificación final se detectó que la versión anterior del preprocesamiento resumía cada provincia en un perfil estático y lo repetía en los 49 trimestres, generando filtrado de identidad y métricas artificialmente perfectas. El dataset, los clusters, los modelos y el informe fueron regenerados con variables **por provincia-trimestre**. No utilice resultados anteriores de Accuracy/AUC = 1.0000.

---

## 1. Estructura del repositorio

```text
tp_min_datos/
├── README.md
├── Informe_Tecnico_Final_Grupo3.md
├── Informe_Tecnico_Final_Grupo3.pdf
├── Presentacion_Defensa_Grupo3.pdf
├── Plan_Trabajo_Grupo3.pdf
├── Estado del Proyecto y Tareas Pendientes - Grupo 3.pdf
├── INFORMACION_DATASETS_DOCENTE.html
├── datasetredes.rar
│
├── Internet Accesos Tecnologias Provincias .csv
├── c2022_tp_c_resumen.csv
├── datasetEtiquetado.csv
│
├── limpiezaorangenosupervisadoK-Means.ows
├── flujo_supervisado_orange.ows
├── modelo_supervisado.py
│
├── evidencias_orange/
│   ├── .gitkeep
│   ├── canvas_clustering_kmeans.png
│   └── canvas_supervisado_test_score.png
│
└── plots/
    ├── .gitkeep
    ├── matriz_confusion_random_forest.png
    ├── feature_importance_random_forest.png
    ├── roc_curves_random_forest.png
    └── shap_importance_random_forest.png
```

### Datasets

| Archivo | Contenido |
| :--- | :--- |
| `Internet Accesos Tecnologias Provincias .csv` | Serie original separada por `;`: 1.176 registros válidos, 24 provincias × 49 trimestres (2014–2026), con accesos ADSL, Cablemódem, Fibra, Wireless, Otros y Total. |
| `c2022_tp_c_resumen.csv` | Población por provincia del Censo 2022, usada para calcular penetración por cada 100 habitantes. |
| `datasetEtiquetado.csv` | Salida del flujo no supervisado. Incluye indicadores por provincia-trimestre, `Silhouette` y etiqueta `Cluster` (C1–C4). 1.176 filas, 22 columnas. |
| `datasetredes.rar` | Respaldo comprimido del material original del proyecto. |

### Flujos y código

| Archivo | Descripción |
| :--- | :--- |
| `limpiezaorangenosupervisadoK-Means.ows` | Canvas 1: `File → Python Script → Select Columns → Preprocess → Distances → Hierarchical/k-Means → Silhouette/MDS → Merge Data → Save Data`. 16 nodos, 16 conexiones. |
| `flujo_supervisado_orange.ows` | Canvas 2: `File → Edit Domain → Data Sampler → Test & Score → Confusion Matrix / ROC Analysis`. 9 nodos, 9 conexiones; `Cluster` es el target. |
| `modelo_supervisado.py` | Entrena Decision Tree, Random Forest, Logistic Regression y XGBoost; aplica `GridSearchCV + TimeSeriesSplit`, ROC AUC y SHAP; guarda los PNG en `plots/`. |

### Documentación y evidencias

- `Informe_Tecnico_Final_Grupo3.md`: informe consolidado de las Fases 1–4; `Informe_Tecnico_Final_Grupo3.pdf`: versión formal de 9 páginas con tablas, código y anexo de figuras.
- `Presentacion_Defensa_Grupo3.pdf`: presentación de defensa de 12 diapositivas en formato apaisado.
- `Plan_Trabajo_Grupo3.pdf` y `Estado del Proyecto y Tareas Pendientes - Grupo 3.pdf`: plan original y estado de cierre.
- `INFORMACION_DATASETS_DOCENTE.html`: documentación de los datasets de la cátedra.
- `evidencias_orange/`: renders automáticos de ambos Canvas. Las capturas nítidas tomadas manualmente quedan diferidas para otro momento, por decisión del grupo.
- `plots/`: gráficos generados por Python a 300 dpi.

---

## 2. Metodología

### Fase 1 — Preprocesamiento

Para cada provincia y trimestre:

```text
Pct_Tecnologia_Actual = Accesos_Tecnologia / Total × 100
Penetracion_Total_Actual = Total / Población_Censo_2022 × 100
Cambio_Historico_Tecnologia = Pct_Actual − Pct_mismo_trimestre_año_anterior
```

El cambio interanual usa `diff(4)` dentro de cada provincia; el primer año se inicializa en 0. Las variables se calculan en el widget `Python Script` del Canvas 1. Verificación: cada provincia posee 49 valores distintos en las variables de mezcla y cobertura.

### Fase 2 — Clustering no supervisado

- Preprocesamiento: estandarización de variables numéricas.
- Algoritmos: `k-Means (K=4, n_init=10, max_iter=60)` y clustering jerárquico de apoyo.
- Métrica: *Silhouette* promedio **0.2485**.
- Salida: `datasetEtiquetado.csv`.

### Fase 3 — Modelado supervisado

Partición temporal estricta:

```text
Train 2014–2023: 960 registros
Test  2024–2026: 216 registros
```

Modelos: Decision Tree, Random Forest, Logistic Regression (con estandarización interna) y XGBoost (con etiquetas codificadas).

### Fase 4 — Evaluación avanzada

- `GridSearchCV` con `TimeSeriesSplit(n_splits=5)` y *F1 macro*.
- ROC AUC One-vs-Rest.
- *Feature Importance* y explicabilidad SHAP.

---

## 3. Resultados

### Perfiles provinciales

| Cluster | Registros | Penetración (×100 hab) | Fibra % | Cable % | ADSL % | Wireless % | Otros % | Interpretación |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| C1 | 429 | 9.05 | 1.49 | 19.76 | 72.26 | 4.17 | 2.33 | Legado cobre, baja cobertura |
| C2 | 247 | 20.30 | 45.69 | 29.27 | 11.01 | 9.34 | 4.69 | Transición acelerada a fibra |
| C3 | 452 | 21.37 | 11.02 | 54.60 | 24.88 | 6.73 | 2.77 | Mercado maduro HFC |
| C4 | 48 | 18.31 | 10.00 | 21.77 | 21.42 | 25.97 | 20.83 | Perfil atípico inalámbrico |

### Métricas en test 2024–2026

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | ROC AUC macro |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.8889 | 0.89 | 0.66 | 0.64 | 0.8034 |
| Random Forest | 0.9213 | 0.61 | 0.66 | 0.63 | 0.9918 |
| Logistic Regression | **0.9352** | 0.62 | 0.66 | 0.64 | 0.9881 |
| XGBoost | 0.9213 | **0.93** | **0.73** | **0.76** | 0.9841 |

### Optimización temporal

| Modelo | Mejores parámetros | F1 macro CV | Accuracy test |
| :--- | :--- | ---: | ---: |
| Random Forest | `max_depth=None`, `min_samples_leaf=1`, `n_estimators=100` | 0.8946 | 0.9213 |
| XGBoost | `learning_rate=0.1`, `max_depth=5`, `n_estimators=200` | 0.8982 | 0.9028 |

### Variables más influyentes

- *Feature Importance* (Random Forest): `Pct_ADSL_Actual`, `Pct_Cablemodem_Actual`, `Pct_Fibra_Actual`, `Cambio_Historico_Fibra`, `Penetracion_Total_Actual`.
- SHAP global: `Pct_Fibra_Actual`, `Pct_ADSL_Actual`, `Pct_Cablemodem_Actual`, `Cambio_Historico_Fibra`, `Cambio_Historico_Cablemodem`.
- Correlación de Spearman entre ambos rankings: **0.900**.

---

## 4. Reproducción

### Dependencias

Versiones instaladas y verificadas en el entorno de trabajo:

```text
Python 3.14
orange3     3.41.0
xgboost     3.4.1
shap        0.54.1
PyQt6       6.12.1
pandas, numpy, scikit-learn, matplotlib, seaborn
```

Instalación sugerida:

```powershell
python -m pip install orange3 xgboost shap PyQt6 pandas numpy scikit-learn matplotlib seaborn
```

### Paso 1 — Regenerar el dataset etiquetado con Orange 3

```powershell
python -m Orange.canvas "limpiezaorangenosupervisadoK-Means.ows"
```

En el Canvas 1:

1. Ejecutar el flujo completo.
2. El widget `Python Script` calcula indicadores por provincia-trimestre.
3. `k-Means` asigna `Cluster`.
4. `Save Data` escribe `datasetEtiquetado.csv` en el directorio del proyecto.

Si el archivo CSV no se carga automáticamente al abrir el `.ows` en otra máquina, seleccionar manualmente `Internet Accesos Tecnologias Provincias .csv`, `c2022_tp_c_resumen.csv` y el archivo de población resultante del cruce. Las rutas guardadas corresponden al directorio original `C:/Users/Marcelo/Desktop/tp_min_datos`.

### Paso 2 — Evaluar en Orange 3

```powershell
python -m Orange.canvas "flujo_supervisado_orange.ows"
```

Verificar que `File` apunte a `datasetEtiquetado.csv`, que `Edit Domain` tenga `Cluster` como *Target*, que `Data Sampler` use 80/20 y que `Test & Score` conecte los tres learners con `Confusion Matrix` y `ROC Analysis`.

### Paso 3 — Reproducir los resultados de Python

Desde la raíz del proyecto:

```powershell
python modelo_supervisado.py
```

El script imprime las métricas y sobrescribe los cuatro PNG dentro de `plots/`.

---

## 5. Evidencias generadas

| Archivo | Contenido |
| :--- | :--- |
| `plots/matriz_confusion_random_forest.png` | Matriz de confusión en el test temporal. |
| `plots/feature_importance_random_forest.png` | Importancia relativa de Random Forest. |
| `plots/roc_curves_random_forest.png` | Curvas ROC One-vs-Rest del Random Forest ajustado. |
| `plots/shap_importance_random_forest.png` | Importancia global SHAP promedio sobre las cuatro clases. |
| `evidencias_orange/canvas_clustering_kmeans.png` | Render del Canvas 1. |
| `evidencias_orange/canvas_supervisado_test_score.png` | Render del Canvas 2. |

---

## 6. Limitaciones y decisiones técnicas

1. **Clases ausentes y desbalance:** C1 no aparece en el test 2024–2026 (429 en train / 0 en test) y C4 tiene solo 12 casos en test. Las métricas macro son bajas por esta razón, no por un error de cálculo.
2. **ROC:** las curvas son casi perfectas para C2/C3 pero no degeneradas; C4 concentra la confusión.
3. **Orange vs Python:** Orange usa muestreo aleatorio 80/20 para exploración; Python usa partición temporal para las cifras reportadas.
4. **Capturas manuales:** los PNG en `evidencias_orange/` son renders generados automáticamente. Deben reemplazarse por capturas nítidas de los Canvas abiertos en Orange antes de la entrega final.
5. **Capturas diferidas:** los PDF finales ya están generados; las capturas manuales de Orange se incorporarán en otro momento sin alterar datos, modelos ni métricas.

---

## 7. Estado verificado

- Datasets: 1.176 filas, 22 columnas, 0 nulos en las 9 variables del modelo.
- Unicidad temporal: 49 valores distintos por provincia en variables de mezcla/cobertura.
- Flujos Orange: 16 nodos/16 enlaces (no supervisado) y 9 nodos/9 enlaces (supervisado), ambos con XML válido.
- Código: `python -m py_compile modelo_supervisado.py` sin errores.
- Gráficos: 6 PNG válidos, todos con cabecera PNG correcta y resolución ≥ 1800 px.
- Informe: `Informe_Tecnico_Final_Grupo3.md` contiene la corrección de agregación, Fases 1–4, métricas reales e interpretación C1–C4.
- Entregables PDF: `Informe_Tecnico_Final_Grupo3.pdf` (9 páginas) y `Presentacion_Defensa_Grupo3.pdf` (12 diapositivas apaisadas) generados y verificados con `pypdf`.

---

**Grupo 3 — TP de Minería de Datos.**
