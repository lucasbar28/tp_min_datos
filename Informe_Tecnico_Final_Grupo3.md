# Informe Técnico Final — Grupo 3

**Proyecto:** Segmentación y Predicción de la Transición Tecnológica de Internet Fijo en Argentina (2014–2026)  
**Período evaluado:** 49 trimestres, 24 provincias, 1.176 registros provincia-trimestre  
**Objetivo:** comparar modelos de Orange 3 y Python capaces de anticipar el cluster tecnológico **4 trimestres adelante**  
**Archivos principales:** `preparar_datos.py`, `modelo_supervisado.py`, `comparar_modelos.py`, `dataset_supervisado_train.csv`, `dataset_supervisado_test.csv`, `flujo_supervisado_orange.ows`, `app.py`, `mapa_3d_modelos.py`

---

## Resumen Ejecutivo

Se construyó un flujo integral que convierte accesos jurisdiccionales de internet fijo en perfiles tecnológicos trimestrales, los segmenta en cuatro clusters y evalúa modelos supervisados para predecir el perfil de un trimestre futuro. Durante la revisión se detectaron dos fallas conceptuales: el preprocesamiento original resumía cada provincia en un perfil estático repetido en 49 trimestres, y el modelo supervisado predecía el cluster del **mismo** trimestre que usaba como entrada.

Ambas fueron corregidas. El dataset se regeneró con variación real por provincia-trimestre y el target pasó a ser `Cluster_Future = Cluster[t+4]`, calculado dentro de cada provincia con las 9 variables observables en `t`. La comparación Orange vs Python se realizó sobre el mismo split, las mismas variables y los mismos hiperparámetros.

El mejor modelo Python por Accuracy y F1 macro es Random Forest (**0.8417** y **0.6409**), seguido por XGBoost (0.7917) y Regresión Logística (0.7583). La clase C4 sigue siendo la más difícil por desbalance.

---

## 1. Fase 1 — Preprocesamiento e Ingeniería de Atributos

### 1.1. Fuente y limpieza

La fuente original `Internet Accesos Tecnologias Provincias .csv` contiene 1.177 filas, de las cuales 1.176 son válidas: 24 provincias × 49 trimestres entre 2014 T1 y 2026 T1. El archivo usa separador `;`, codificación latina y una fila vacía final que se descarta.

Se realizó:

- Normalización de nombres de provincia y conversión a numérico de año, trimestre y cantidades.
- Ordenamiento por `Provincia`, `Año` y `Trimestre`.
- Cruce con `c2022_tp_c_resumen.csv` para incorporar población censal y calcular:

```text
Penetracion_Total_Actual = Total / Población_Censo_2022 × 100
```

### 1.2. Variables derivadas

Para cada provincia y trimestre:

```text
Pct_Tecnologia_Actual = Accesos_Tecnologia / Total × 100
Cambio_Historico_Tecnologia = Pct_Actual - Pct_mismo_trimestre_año_anterior
```

El cambio interanual se calcula con `diff(4)` dentro de cada provincia. En el primer año observado se asigna 0 por no existir referencia previa.

Las 9 variables usadas por los modelos son:

- Mezcla tecnológica: `Pct_Fibra_Actual`, `Pct_Cablemodem_Actual`, `Pct_ADSL_Actual`, `Pct_Wireless_Actual`, `Pct_Otros_Actual`.
- Dinámica histórica: `Cambio_Historico_Fibra`, `Cambio_Historico_Cablemodem`, `Cambio_Historico_ADSL`.
- Cobertura: `Penetracion_Total_Actual`.

### 1.3. Corrección aplicada

La implementación anterior generaba un único perfil por provincia con el primer y último trimestre y luego lo repetía en las 49 observaciones. Esa versión fue reemplazada por el script activo del nodo `Python Script` en `limpiezaorangenosupervisadoK-Means.ows`, que ahora devuelve **una fila por provincia-trimestre**. `arreglar_flujo_no_supervisado.py` sincroniza `scriptText` con la versión corregida que estaba solo en `scriptLibrary`.

Verificación: 0 nulos, sin duplicados provincia-trimestre y suma de tecnologías ≈ 100.

---

## 2. Fase 2 — Clustering No Supervisado en Orange 3

### 2.1. Arquitectura del flujo

El flujo `limpiezaorangenosupervisadoK-Means.ows` sigue la secuencia:

```text
File → Python Script → Select Columns → Preprocess → Distances
     → Hierarchical Clustering / k-Means → Silhouette Plot / MDS
     → Merge Data → Save Data (datasetEtiquetado.csv)
```

La configuración utiliza `Preprocess` con estandarización, `k-Means` con `K=4`, `n_init=10` y `max_iter=60`, complementada con clustering jerárquico y visualización MDS/Silhouette.

### 2.2. Resultados del clustering

El *Silhouette score* promedio es **0.2485**, coherente con un dataset que conserva variación trimestral real.

| Cluster | Registros | Participación | Perfil dominante |
| :--- | ---: | ---: | :--- |
| **C1** | 429 | 36.5% | ADSL elevado, baja fibra, penetración baja |
| **C2** | 247 | 21.0% | Fibra alta y crecimiento interanual fuerte |
| **C3** | 452 | 38.4% | Cablemódem dominante y mayor penetración |
| **C4** | 48 | 4.1% | Wireless y “Otros” atípicos, alta variación |

| Cluster | Penetración (×100 hab) | Fibra % | Cable % | ADSL % | Wireless % | Otros % | Δ Fibra (p.p.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 9.05 | 1.49 | 19.76 | 72.26 | 4.17 | 2.33 | 0.24 |
| C2 | 20.30 | 45.69 | 29.27 | 11.01 | 9.34 | 4.69 | 11.04 |
| C3 | 21.37 | 11.02 | 54.60 | 24.88 | 6.73 | 2.77 | 3.50 |
| C4 | 18.31 | 10.00 | 21.77 | 21.42 | 25.97 | 20.83 | -0.16 |

Estos clusters se usan como **taxonomía descriptiva fija**. No se reajustan en cada origen temporal.

---

## 3. Fase 3 — Modelado Predictivo Supervisado `t+4`

### 3.1. Construcción del target

```text
Cluster_Future = Cluster desplazado 4 trimestres hacia adelante dentro de cada provincia
```

De las 1.176 filas originales, 96 quedan sin etiqueta futura observable. El dataset canónico `dataset_supervisado.csv` tiene 1.080 filas.

### 3.2. División temporal

```text
TRAIN: features 2014–2023 → 960 registros
TEST:  features 2024–2025 T1 → 120 registros
```

2026 T1 queda fuera del test porque no existe 2027 T1 para etiquetarlo.

| Clase target | Train | Test |
| :--- | ---: | ---: |
| C1 | 341 | 0 |
| C2 | 151 | 96 |
| C3 | 430 | 14 |
| C4 | 38 | 10 |

La ausencia de C1 y la escasez de C4 son parte del problema real y explican las métricas macro bajas.

### 3.3. Comparación de modelos Python

| Modelo | Accuracy | F1 macro | ROC AUC macro |
| :--- | ---: | ---: | ---: |
| Decision Tree | 0.8083 | 0.5581 | 0.7210 |
| Random Forest | **0.8417** | **0.6409** | **0.7990** |
| Logistic Regression | 0.7583 | 0.4842 | 0.7389 |
| XGBoost | 0.7917 | 0.4971 | 0.7246 |

### 3.4. Matriz de confusión — Random Forest

```text
                  PREDICCIÓN
               C1    C2    C3    C4
        C1 |    0     0     0     0
 REAL   C2 |    0    86    10     0
        C3 |    0     1    13     0
        C4 |    0     7     1     2
```

Random Forest reconoce la mayor parte de C2, pero confunde C3 con C2 y casi no detecta C4.

---

## 4. Fase 4 — Evaluación Avanzada

### 4.1. Optimización temporal

Se usaron 5 folds **expansivos hacia adelante**, entrenando con años ≤ 2018, ≤ 2019, ≤ 2020, ≤ 2021 y ≤ 2022, y validando en el año siguiente. Se eligió ese esquema porque `TimeSeriesSplit` estándar comenzaba con fold de entrenamiento sin las cuatro clases.

| Modelo | Mejores hiperparámetros | F1 macro CV | Accuracy test |
| :--- | :--- | ---: | ---: |
| Random Forest | `max_depth=None`, `min_samples_leaf=1`, `n_estimators=200` | 0.5738 | 0.8333 |
| XGBoost | `learning_rate=0.1`, `max_depth=5`, `n_estimators=200` | 0.5764 | 0.8167 |

### 4.2. ROC y explicabilidad

ROC AUC macro: Decision Tree 0.7210, Random Forest 0.7990, Logistic Regression 0.7389, XGBoost 0.7246.

Ambos rankings de importancia coinciden en gran medida (Spearman **0.8833**).

*Feature Importance* de Random Forest:

1. `Pct_ADSL_Actual` (0.2706)
2. `Pct_Cablemodem_Actual` (0.1968)
3. `Pct_Fibra_Actual` (0.1477)
4. `Penetracion_Total_Actual` (0.1052)
5. `Cambio_Historico_Fibra` (0.1005)

SHAP global:

1. `Pct_Fibra_Actual` (0.1329)
2. `Pct_ADSL_Actual` (0.0862)
3. `Pct_Cablemodem_Actual` (0.0843)
4. `Cambio_Historico_Fibra` (0.0445)
5. `Penetracion_Total_Actual` (0.0265)

### 4.3. Comparación Python vs Orange 3

El flujo `flujo_supervisado_orange.ows` fue regenerado por `generar_flujo_orange.py`. Usa dos widgets `File` (`dataset_supervisado_train.csv` y `dataset_supervisado_test.csv`), tres learners y `Test & Score` en modo *Test on test*. No hay `Data Sampler` aleatorio ni `Silhouette` como predictor.

`comparar_modelos.py` ejecuta la misma evaluación desde la API de Orange y desde scikit-learn, con hiperparámetros y semilla alineados. Resultados:

| Modelo | Orange Accuracy | Python Accuracy | Orange F1 macro | Python F1 macro | Orange AUC | Python AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.8000 | 0.8000 | 0.5482 | 0.5482 | 0.7109 | 0.7109 |
| Random Forest | 0.7750 | 0.7750 | 0.4837 | 0.4837 | 0.7944 | 0.7944 |
| Logistic Regression | 0.7583 | 0.7583 | 0.4842 | 0.4842 | 0.7608 | 0.7588 |

Las diferencias son despreciables; la pequeña divergencia en AUC de regresión logística proviene del preprocesamiento interno de Orange frente a `StandardScaler` en Python.

---

## 5. Conclusiones y Recomendaciones

1. **Validez:** ya no existe filtrado por provincia ni reconstrucción del cluster presente; el target es 4 trimestres posterior a las features.
2. **Mejor modelo:** Random Forest, con Accuracy 0.8417 y F1 macro 0.6409 en el test `t+4`.
3. **Comparación:** Orange y Python coinciden en Accuracy y F1 cuando comparten split, features e hiperparámetros. La comparación cualitativa anterior fue reemplazada por una tabla reproducible.
4. **Riesgo principal:** C4 tiene 10 casos en test y su recall es bajo; conviene ponderación de clases o más ejemplos antes de operacionalizar.
5. **Taxonomía:** los centroides se definen con todo el histórico. Congelarlos en 2014–2023 vuelve el target constante (toda la muestra futura cae en C2) y el esquema walk-forward produce resultados cercanos al azar; la taxonomía descriptiva fija es el compromiso documentado.
6. **Dashboard:** `app.py` muestra el mapa 3D con pydeck, la evolución trimestral 2014 T1–2026 T1 de la mezcla tecnológica, el ranking provincial con trayectoria `t → t+4`, la matriz de confusión del Random Forest y la asimetría anual entre el cluster real y el cluster predicho. El gráfico *proyectado vs. esperado* compara la métrica seleccionada en `t` contra su valor en `t+4`, en puntos porcentuales o % relativo según corresponda. Las métricas prospectivas `t+4` se mantienen en los scripts y tablas del informe: Random Forest accuracy 0.8417, F1 macro 0.6409; C1 sin casos en test se informa, no se imputa.
7. **Evidencia:** los diagramas de `evidencias_orange/` se generan desde los `.ows` con `generar_evidencias.py`; los gráficos Python están en `plots/`.

---

*Informe técnico consolidado — Grupo 3.*
