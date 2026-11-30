# Documentación Técnica y Funcional — `app.py`

## 1. Descripción General
`app.py` es una aplicación interactiva de **Streamlit** que combina **pydeck** (mapa 3D satelital) y **Plotly** (gráficos analíticos) para visualizar la transición tecnológica del Internet fijo en las 24 jurisdicciones argentinas entre 2014 T1 y 2026 T1.

El tablero organiza la información en cuatro bloques: filtros y resumen general, mapa 3D con la provincia destacada, evolución tecnológica y asimetría provincial, y diagnóstico del modelo predictivo `t → t+4`.

---

## 2. Origen y Estructura de los Datos

### Fuentes
* `datasetEtiquetado.csv`: 1.176 filas (24 provincias × 49 trimestres). Se omiten las dos filas de metadatos con `skiprows=[1, 2]` a través de `baseline.cargar_dataset_completo()`.
* `provincias_argentina.geojson`: polígonos y centroides de las 24 jurisdicciones, con mapeo de nombres al dataset (`CABA`, `Santiago Del Estero`, `Tierra Del Fuego`).

### Variables utilizadas
* **Identificadores:** `Provincia`, `Año`, `Trimestre`.
* **Mezcla tecnológica:** `Pct_Fibra_Actual`, `Pct_Cablemodem_Actual`, `Pct_ADSL_Actual`, `Pct_Wireless_Actual`, `Pct_Otros_Actual` (suman 100 por provincia-trimestre).
* **Cambios interanuales:** `Cambio_Historico_Fibra`, `Cambio_Historico_Cablemodem`, `Cambio_Historico_ADSL`.
* **Penetración:** `Penetracion_Total_Actual` (accesos cada 100 habitantes).
* **Segmentación:** `Cluster` (K-Means, C1–C4) y `Silhouette`.
* **Target prospectivo:** `Cluster_Future = Cluster[t+4]`, calculado con `shift(-4)` dentro de cada provincia.

---

## 3. Arquitectura y Funcionamiento Interno

### A. Carga y modelos (`load_and_train`, `@st.cache_data`)
Se usan las 9 variables observables en `t`: cinco porcentajes tecnológicos, tres cambios históricos y la penetración total.

1. **Modelo descriptivo del presente:** `StandardScaler()` + `LogisticRegression(max_iter=1000, random_state=42)` entrenado con registros hasta 2023 para predecir el `Cluster` del propio trimestre. Genera `Pred_Supervisado` y `Acierto_Supervisado` (0 o 100) para la tabla resumen y los KPIs.
2. **Modelo predictivo `t+4`:** `RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=1, random_state=42)`, entrenado con `Cluster_Future` de 2014–2023 y evaluado en 2024–2025 T1. Produce:
   * `Pred_Cluster_Future` para **todas** las filas, incluido 2026 T1, que no tiene etiqueta observable.
   * La matriz de confusión mostrada en el panel de diagnóstico.
3. **Baseline prospectivo (`baseline.agregar_baseline`):** para cada provincia toma el último valor histórico (anterior a 2026) como `Baseline` y calcula `Valor`, `Delta` y el indicador de período proyectado para la métrica elegida en el mapa.

### B. Mapa 3D (`build_3d_map`)
Escena `pdk.Deck` con tres capas:
* `TileLayer` de Esri World Imagery como base satelital.
* `GeoJsonLayer` con relleno por cluster real (C1–C4) y contorno por provincia.
* `ColumnLayer` con dos columnas por provincia: blanca = `Baseline`, roja = métrica seleccionada. El tooltip muestra cluster, baseline, valor y delta.

El mapa siempre muestra el último período presente en los filtros. Una leyenda HTML indica cuántas provincias tiene cada cluster y si el período es proyectado.

### C. Gráficos analíticos (Plotly)
* `build_tecnologia_chart`: 49 trimestres (2014 T1–2026 T1) de las cinco tecnologías, en modo **apilado** o **líneas**, para el promedio nacional o una provincia.
* `build_transicion_chart`: ranking de provincias por fibra promedio; círculo = punto actual, triángulo = valor observado en `t+4`, línea punteada = trayectoria. El hover informa el delta en puntos porcentuales.
* `build_confusion_chart`: matriz de confusión del Random Forest en el test `t+4`, junto a una lectura de accuracy, errores C2→C3 y C4→C2, y la ausencia de C1 en test.
* `build_asimetria_chart`: para el año elegido, compara el `Cluster` real en `t` contra `Pred_Cluster_Future` del Random Forest; muestra estables/cambiantes y el detalle provincia por provincia.
* `build_proyeccion_chart`: compara el valor de la métrica seleccionada en `t` (2025 T1) contra el valor del dataset en `t+4` (2026 T1). Expresa la diferencia en **puntos porcentuales** para métricas porcentuales (Fibra, Cablemódem, ADSL, Wireless, Otros) y en **% relativo** para `Penetración total`; el hover muestra ambas formas.

---

## 4. Componentes de la Interfaz de Usuario

### Barra lateral
* **Año de evaluación** y **trimestre de evaluación**: filtros temporales del tablero (por defecto, todos).
* **Métrica del mapa**: una de seis opciones (`Penetración total`, `Fibra Óptica`, `Cablemódem`, `ADSL`, `Wireless`, `Otros`). También gobierna el gráfico *Proyectado vs. esperado*.
* **Filtrar provincias específicas** y **Provincia destacada**.
* **Resumen general**: provincias, cluster predominante, accuracy promedio y silhouette promedio.

### Franja superior
KPIs de período, modelos comparados, cobertura provincial y accuracy promedio.

### Panel principal
* Mapa 3D con la leyenda de clusters y la tarjeta de la provincia destacada (métrica, baseline, delta, penetración, silhouette, cluster real y predicho).
* Fila inferior: evolución tecnológica y ranking de asimetría provincial.
* Diagnóstico: matriz de confusión, lectura del modelo, asimetría `t → t+4` por año y comparación proyectado vs. esperado.
* Tabla resumen desplegable con cluster real/predicho, fibra, penetración, silhouette y accuracy por provincia.

---

## 5. Requisitos y Ejecución

1. **Dependencias (`requirements.txt`):** `streamlit`, `pandas`, `numpy`, `plotly`, `scikit-learn`, `pydeck`.
2. **Archivos requeridos en la raíz:** `datasetEtiquetado.csv` y `provincias_argentina.geojson`.
3. **Comando de ejecución:**

```powershell
streamlit run app.py
```
