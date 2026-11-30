# Documentación Técnica y Funcional — `app.py`

## 1. Descripción General
`app.py` es una aplicación web interactiva desarrollada en **Streamlit** y **Plotly** para visualizar y comparar el desempeño de modelos de aprendizaje automático (*Machine Learning*) aplicados a la evolución de la conectividad a Internet en las 24 jurisdicciones de la República Argentina.

La interfaz combina un **mapa coroplético extruido en 3D** con barras comparativas por provincia, filtros dinámicos en barra lateral y una tabla resumen desplegable.

---

## 2. Origen y Estructura de los Datos
La aplicación consume el archivo `datasetEtiquetado.csv` (ignorando las filas de metadatos `1` y `2` mediante `skiprows=[1, 2]`), el cual contiene series trimestrales por provincia con métricas de acceso y segmentación previa por clústeres:

* **Identificadores temporales y geográficos:** `Provincia`, `Año`, `Trimestre`.
* **Composición tecnológica (variables actuales e históricas):**
  * `Pct_Fibra_Actual` y `Cambio_Historico_Fibra` (Fibra Óptica)
  * `Pct_Cablemodem_Actual` y `Cambio_Historico_Cablemodem` (Cablemódem)
  * `Pct_ADSL_Actual` y `Cambio_Historico_ADSL` (ADSL)
  * `Pct_Wireless_Actual` y `Cambio_Historico_Wireless` (Inalámbrico)
  * `Pct_Otros_Actual` y `Cambio_Historico_Otros` (Otras tecnologías)
* **Penetración y segmentación:**
  * `Penetracion_Total_Actual`: nivel general de acceso a Internet.
  * `Cluster`: etiqueta de grupo asignada previamente mediante agrupamiento no supervisado (**K-Means**).
  * `Silhouette`: coeficiente de cohesión y separación del clúster asignado a cada observación.

---

## 3. Arquitectura y Funcionamiento Interno

### A. Carga, Limpieza y Modelado (`load_and_train`)
Esta función está decorada con `@st.cache_data` para almacenar en caché el entrenamiento y evitar recálculos innecesarios al interactuar con los filtros:

1. **Conversión numérica:** Convierte explícitamente las columnas de métricas (`num_cols`) a tipo numérico con `pd.to_numeric(..., errors="coerce")`.
2. **Partición temporal (*Train / Test Split*):**
   * **Entrenamiento (`train_df`):** registros históricos hasta el año **2023** (`Año <= 2023`).
   * **Evaluación (`test_df`):** registros recientes desde **2024 en adelante** (`Año >= 2024`).
3. **Modelo Supervisado:**
   * Se construye un *pipeline* con `StandardScaler()` + `LogisticRegression(max_iter=1000, random_state=42)` utilizando las 9 variables tecnológicas y de penetración (`feature_cols`) para predecir el `Cluster` de cada provincia.
   * Se calcula `Pred_Supervisado` (clúster predicho) y `Acierto_Supervisado` (`100.0` si coincide con el clúster real, `0.0` en caso contrario).

### B. Construcción del Mapa 3D (`build_3d_map`)
También optimizada con `@st.cache_data`, genera una escena interactiva `go.Figure()` en Plotly:

1. **Base geográfica extruida (`add_extruded_province`):**
   * Dibuja los polígonos simplificados de las 24 jurisdicciones (`prov_polygons`) como mallas 3D (`go.Mesh3d`) con volumen vertical entre `z = -2.4` y `z = 0.0`, acompañados por sus contornos superiores e inferiores (`go.Scatter3d`) sobre una grilla de coordenadas de fondo.
2. **Barras comparativas por provincia (`add_3d_bar`):**
   * Sobre las coordenadas centrales de cada provincia (`bar_anchors`), se elevan dos prismas rectangulares 3D escalados a una altura máxima de `28` unidades:
     * **Barra blanca/gris claro (`#F1F5F9` — izquierda):** representa el **Modelo Supervisado (Regresión Logística)**, mostrando el porcentaje promedio de acierto (*Accuracy Test %*) en el período evaluado y el clúster predicho para el 1T 2026.
     * **Barra roja (`#EF4444` — derecha):** representa el **Modelo No Supervisado (K-Means)**, mostrando el porcentaje de participación de **Fibra Óptica (`Pct_Fibra_Actual`)**, el clúster asignado y el índice *Silhouette* promedio.
3. **Etiquetas e interactividad:**
   * Muestra el nombre de cada jurisdicción al pie de sus barras y despliega información detallada al pasar el cursor (*hover*). Permite rotar, hacer zoom y desplazar la cámara libremente.

---

## 4. Componentes de la Interfaz de Usuario
* **Barra lateral (`st.sidebar`):**
  * *Filtrar provincias específicas:* casilla de verificación que habilita un selector múltiple (`st.multiselect`) para aislar jurisdicciones puntuales; por defecto muestra las 24 provincias.
  * *Período de evaluación (Test):* selector (`st.selectbox`) para visualizar el promedio acumulado (`Todos (2024–2026)`) o filtrar un año específico del conjunto de prueba.
* **Panel principal:**
  * Renderiza el mapa 3D ocupando el ancho completo (`width="stretch"`) sobre una paleta oscura uniforme (`#0B0F19`).
  * Incluye un panel desplegable (`📊 Ver tabla resumen por provincia`) con el detalle tabular redondeado a 2 decimales de clúster real, clúster predicho, % de fibra óptica, penetración total, índice *Silhouette* y *Accuracy* del test.

---

## 5. Requisitos y Ejecución
1. **Dependencias (`requirements.txt`):**
   * `streamlit`, `pandas`, `numpy`, `plotly`, `scikit-learn`
2. **Archivo de datos requerido en la raíz:**
   * `datasetEtiquetado.csv`
3. **Comando de ejecución desde la terminal:**
   ```bash
   streamlit run app.py
   ```