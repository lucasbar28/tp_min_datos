# Informe Técnico Final — Grupo 3

**Proyecto:** Segmentación y Predicción de la Transición Tecnológica de Internet Fijo en Argentina (2014–2026)  
**Período evaluado:** 49 trimestres, 24 provincias, 1.176 registros provincia-trimestre  
**Flujo híbrido:** Orange 3 (preprocesamiento y clustering) + Python (modelado supervisado y explicabilidad)  
**Archivos principales:** `Internet Accesos Tecnologias Provincias .csv`, `c2022_tp_c_resumen.csv`, `limpiezaorangenosupervisadoK-Means.ows`, `datasetEtiquetado.csv`, `flujo_supervisado_orange.ows`, `modelo_supervisado.py`

---

## Resumen Ejecutivo

Se construyó un flujo integral que convierte accesos jurisdiccionales de internet fijo en perfiles tecnológicos trimestrales, segmenta esos perfiles en cuatro clusters y evalúa si es posible anticipar la categoría de un trimestre futuro. Durante la revisión final se detectó y corrigió un problema de agregación: la versión anterior del preprocesamiento resumía cada provincia en un único perfil estático y replicaba ese valor en los 49 trimestres, lo que producía filtrado de identidad y métricas artificialmente perfectas. El dataset fue regenerado con variables realmente variables por provincia y trimestre, se recalculó el clustering y se reentrenaron todos los modelos.

El resultado final es más austero pero válido: la regresión logística alcanza el mayor *Accuracy* (0.9352), Random Forest el mejor *ROC AUC* macro (0.9918) y XGBoost el mejor *F1 macro* entre los modelos con recall significativo para las clases minoritarias. La clase C4 (perfiles atípicos con alta participación inalámbrica/otros) sigue siendo la más difícil por fuerte desbalance.

---

## 1. Fase 1 — Preprocesamiento e Ingeniería de Atributos

### 1.1. Fuente y limpieza

La fuente original `Internet Accesos Tecnologias Provincias .csv` contiene 1.177 filas, de las cuales 1.176 son válidas: 24 provincias × 49 trimestres entre 2014 y 2026. El archivo usa separador `;`, codificación latina y una fila vacía final que se descarta. Las columnas originales son `Año`, `Trimestre`, `Provincia`, `ADSL`, `Cablemodem`, `Fibra Optica`, `Wireless`, `Otros` y `Total`.

Se realizó:

- Normalización de nombres de provincia y conversión a numérico de año, trimestre y cantidades.
- Ordenamiento por `Provincia`, `Año` y `Trimestre` para respetar la cronología.
- Cruce con `c2022_tp_c_resumen.csv` para incorporar población censal y calcular:

```text
Penetracion_Total_Actual = Total / Población_Censo_2022 × 100
```

### 1.2. Variables derivadas

Para cada provincia y trimestre:

```text
Pct_Tecnologia_Actual = Accesos_Tecnologia / Total × 100
Cambio_Historico_Tecnologia = Pct_Actual - Pct_Mismo_Trimestre_Año_Anterior
```

El cambio interanual se calcula con `diff(4)` dentro de cada provincia. En el primer año observado se asigna 0 por no existir referencia previa.

Las variables finales usadas por los modelos son:

- Mezcla tecnológica: `Pct_Fibra_Actual`, `Pct_Cablemodem_Actual`, `Pct_ADSL_Actual`, `Pct_Wireless_Actual`, `Pct_Otros_Actual`.
- Dinámica histórica: `Cambio_Historico_Fibra`, `Cambio_Historico_Cablemodem`, `Cambio_Historico_ADSL`.
- Cobertura: `Penetracion_Total_Actual`.

### 1.3. Corrección aplicada

La implementación anterior generaba un único perfil por provincia con el primer y último trimestre, y luego lo repetía en las 49 observaciones. Como consecuencia, cada provincia tenía un solo valor de cada variable y un solo cluster. Esa versión fue reemplazada: el widget `Python Script` dentro de `limpiezaorangenosupervisadoK-Means.ows` ahora devuelve **una fila por provincia-trimestre**. Verificación posterior: cada provincia tiene 49 valores distintos en las variables de mezcla y penetración, y 46 en los cambios interanuales.

---

## 2. Fase 2 — Clustering No Supervisado en Orange 3

### 2.1. Arquitectura del flujo

El flujo `limpiezaorangenosupervisadoK-Means.ows` sigue la secuencia:

```text
File → Python Script → Select Columns → Preprocess → Distances
     → Hierarchical Clustering / k-Means → Silhouette Plot / MDS
     → Merge Data → Save Data (datasetEtiquetado.csv)
```

La configuración final utiliza `Preprocess` con estandarización, `k-Means` con `K=4`, `n_init=10` y `max_iter=60`, complementada con clustering jerárquico y visualización MDS/Silhouette.

### 2.2. Resultados del clustering

El *Silhouette score* promedio es **0.2485**. Este valor es menor que el de la versión anterior (~0.58), pero es comparable solo con el dataset corregido: la nueva segmentación refleja variación trimestral real en lugar de repetir un perfil provincial estático.

Distribución de registros:

| Cluster | Registros | Participación | Perfil dominante |
| :--- | ---: | ---: | :--- |
| **C1** | 429 | 36.5% | ADSL elevado, baja fibra, penetración baja |
| **C2** | 247 | 21.0% | Fibra alta y crecimiento interanual fuerte |
| **C3** | 452 | 38.4% | Cablemódem dominante y mayor penetración |
| **C4** | 48 | 4.1% | Wireless y “Otros” atípicos, alta variación |

### 2.3. Interpretación de perfiles

Valores promedio por cluster en unidades originales:

| Cluster | Penetración (×100 hab) | Fibra % | Cable % | ADSL % | Wireless % | Otros % | Δ Fibra (p.p.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 9.05 | 1.49 | 19.76 | 72.26 | 4.17 | 2.33 | 0.24 |
| C2 | 20.30 | 45.69 | 29.27 | 11.01 | 9.34 | 4.69 | 11.04 |
| C3 | 21.37 | 11.02 | 54.60 | 24.88 | 6.73 | 2.77 | 3.50 |
| C4 | 18.31 | 10.00 | 21.77 | 21.42 | 25.97 | 20.83 | -0.16 |

- **C1 — Legado cobre / baja cobertura:** ADSL medio del 72.26% y penetración de 9.05 accesos por cada 100 habitantes. Corresponde al rezago tecnológico histórico; en el test 2024–2026 ya no aparece, lo que indica que este perfil se disolvió antes del horizonte predictivo.
- **C2 — Transición acelerada a fibra:** Fibra media del 45.69% y cambio interanual de +11.04 puntos porcentuales. Es el perfil de modernización activa y el más presente en el test (154 de 216 registros).
- **C3 — Mercado maduro HFC:** Cablemódem medio del 54.60% con la mayor penetración (21.37). Representa estructuras comerciales consolidadas, con foco en servicios *bundle* y velocidad más que en despliegue nuevo.
- **C4 — Perfil atípico inalámbrico:** Wireless 25.97% y Otros 20.83%, con caída ADSL de -13.80 p.p. Es minoritario y heterogéneo; su baja frecuencia explica parte de las dificultades predictivas.

En el corte 2026-Q1, 17 provincias están en C2, 2 en C3 y 5 en C4; ninguna permanece en C1.

---

## 3. Fase 3 — Modelado Predictivo Supervisado

### 3.1. División temporal

Se aplicó una partición estricta por año:

```text
TRAIN 2014–2023: 960 registros
TEST  2024–2026: 216 registros
```

Distribución por clase:

| Clase | Train | Test |
| :--- | ---: | ---: |
| C1 | 429 | 0 |
| C2 | 93 | 154 |
| C3 | 402 | 50 |
| C4 | 36 | 12 |

La ausencia de C1 en test y el desbalance de C4 son parte del problema real y explican que las métricas ya no sean perfectas.

### 3.2. Comparación de modelos

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | ROC AUC macro |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.8889 | 0.89 | 0.66 | 0.64 | 0.8034 |
| Random Forest | 0.9213 | 0.61 | 0.66 | 0.63 | 0.9918 |
| Logistic Regression | **0.9352** | 0.62 | 0.66 | 0.64 | 0.9881 |
| XGBoost | 0.9213 | **0.93** | **0.73** | **0.76** | 0.9841 |

### 3.3. Matriz de confusión — Random Forest

```text
                 PREDICCIÓN
              C1    C2    C3    C4
       C1 |    0     0     0     0
REAL   C2 |    0   149     5     0
       C3 |    0     0    50     0
       C4 |    0    11     1     0
```

Random Forest clasifica correctamente todo C2 salvo 5 casos y todo C3, pero no reconoce ningún caso de C4: 11 se asignan a C2 y 1 a C3. Este comportamiento se repite en Regresión Logística y refleja la escasez de ejemplos atípicos en el conjunto de entrenamiento.

---

## 4. Fase 4 — Evaluación Avanzada

### 4.1. Optimización con GridSearchCV + TimeSeriesSplit

Se usó `TimeSeriesSplit(n_splits=5)` y *F1 macro* sobre el bloque de entrenamiento, sin exponer el test prospectivo durante la búsqueda.

| Modelo | Mejores hiperparámetros | F1 macro CV | Accuracy test |
| :--- | :--- | ---: | ---: |
| Random Forest | `max_depth=None`, `min_samples_leaf=1`, `n_estimators=100` | 0.8946 | 0.9213 |
| XGBoost | `learning_rate=0.1`, `max_depth=5`, `n_estimators=200` | 0.8982 | 0.9028 |

### 4.2. ROC y explicabilidad

ROC AUC macro: Decision Tree 0.8034, Random Forest 0.9918, Logistic Regression 0.9881, XGBoost 0.9841, Random Forest ajustado 0.9918 y XGBoost ajustado 0.9869. A diferencia de la versión anterior, las curvas ya no son una “L” degenerada: ahora muestran discriminación alta pero no perfecta.

Ambos rankings de importancia coinciden en gran medida (Spearman 0.900). *Feature Importance* de Random Forest:

1. `Pct_ADSL_Actual` (0.3523)
2. `Pct_Cablemodem_Actual` (0.2294)
3. `Pct_Fibra_Actual` (0.1209)
4. `Cambio_Historico_Fibra` (0.0975)
5. `Penetracion_Total_Actual` (0.0691)

SHAP global:

1. `Pct_Fibra_Actual` (0.1291)
2. `Pct_ADSL_Actual` (0.1289)
3. `Pct_Cablemodem_Actual` (0.1031)
4. `Cambio_Historico_Fibra` (0.0551)
5. `Cambio_Historico_Cablemodem` (0.0399)

La fibra recupera el primer lugar en SHAP al trabajar con datos trimestrales reales. Que ADSL lidere la *Feature Importance* del bosque refleja que la variable tradicionalmente dominante en el periodo de entrenamiento es el mejor separador de C1 frente al resto.

### 4.3. Comparación Python vs Orange 3

El Canvas supervisado `flujo_supervisado_orange.ows` usa `Edit Domain` para definir `Cluster` como target, `Data Sampler` 80/20 y los widgets `Test & Score`, `Confusion Matrix` y `ROC Analysis`. Orange realiza una partición aleatoria con fines de exploración; Python realiza la partición temporal que sostiene las cifras de este informe. Ambos flujos parten del mismo `datasetEtiquetado.csv` corregido y coinciden en la dirección cualitativa de los resultados.

---

## 5. Conclusiones y Recomendaciones

1. **Validez:** la corrección de Fase 1 elimina el filtrado por provincia. Las métricas actuales son inferiores pero interpretables.
2. **Mejor modelo por Accuracy:** Regresión Logística (0.9352). **Mejor por ROC AUC:** Random Forest (0.9918). **Mejor equilibrio macro:** XGBoost (F1 0.76).
3. **Riesgo principal:** C4 tiene solo 48 registros y su recall es bajo; conviene aumentar su representatividad o usar ponderación de clases antes de operacionalizar el modelo.
4. **Lectura de negocio:** C2 concentra la transición a fibra en el horizonte reciente; C3 representa mercados maduros; C1 desaparece en el test y C4 requiere monitoreo específico por su naturaleza atípica.
5. **Evidencia:** capturas de Orange en `evidencias_orange/` y gráficos Python en `plots/`.

---

*Informe técnico consolidado — Grupo 3.*
