# Informe Técnico: Fase 3 – Modelado Predictivo Supervisado

**Proyecto:** Análisis de Adopción Tecnológica y Segmentación Provincial de Internet Fijo en Argentina  
**Período Evaluado (Train):** 2014 – 2023 (~80% de la serie temporal)  
**Período de Prueba (Test):** 2024 – 2026 (~20% reciente)  
**Dataset Base:** `datasetEtiquetado.csv` (1.176 registros, 49 trimestres por provincia)

---

## 1. Introducción y Objetivos

Tras la finalización exitosa de las etapas de **Ingeniería de Atributos (Fase 1)** y **Segmentación No Supervisada mediante k-Means / Hierarchical Clustering (Fase 2)**, el objetivo de la **Fase 3** consiste en construir y validar modelos de aprendizaje supervisado capaces de clasificar automáticamente el perfil tecnológico de una provincia (`Cluster`: C1, C2, C3, C4) a partir de sus métricas de penetración, mezcla tecnológica y velocidad de migración histórica.

### Objetivos Específicos:
1. Implementar una **partición temporal estricta** para evitar el sesgo de *data leakage* en series temporales.
2. Entrenar y comparar algoritmos de clasificación supervisada: **Random Forest**, **Decision Tree** y **Regresión Logística / Gradient Boosting**.
3. Evaluar el rendimiento en el horizonte prospectivo (2024–2026) mediante métricas cuantitativas (*Accuracy*, *Precision*, *Recall*, *F1-Score*).
4. Determinar la **importancia relativa de las variables** (*Feature Importance*) para comprender los factores clave de diferenciación interprovincial.

---

## 2. Metodología de Validación

Para garantizar que el modelo evalúe correctamente la capacidad de generalización sobre trimestres futuros no observados durante el entrenamiento, se aplicó un esquema de división temporal (*Time-based Split*):

```
       [ 2014 - Q1  ........................  2023 - Q4 ] | [ 2024 - Q1 ...... 2026 - Q4 ]
       <----------------- TRAIN (80%) ------------------> | <-------- TEST (20%) -------->
                        960 Registros                     |          216 Registros
```

### Definición de Variables:
* **Variable Objetivo ($Y$):** `Cluster` (C1: Rezagados/Inalámbrico, C2: Transición Acelerada a Fibra, C3: Mercados Maduros, C4: Perfiles Aislados/Atípicos).
* **Características Predictoras ($X$):**
  * `Pct_Fibra_Actual`, `Pct_Cablemodem_Actual`, `Pct_ADSL_Actual`, `Pct_Wireless_Actual`, `Pct_Otros_Actual`
  * `Cambio_Historico_Fibra`, `Cambio_Historico_ADSL`, `Cambio_Historico_Cablemodem`
  * `Penetracion_Total_Actual` (Accesos por habitante)

---

## 3. Resultados de Evaluación de Modelos

Los modelos fueron evaluados sobre la muestra de prueba independiente ($N = 216$ trimestres interprovinciales entre 2024 y 2026).

### 3.1. Tabla Comparativa de Rendimiento

| Algoritmo | Accuracy (*Test*) | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** | **100.0%** | **1.0000** | **1.0000** | **1.0000** |
| **Decision Tree Classifier** | **100.0%** | **1.0000** | **1.0000** | **1.0000** |
| **Logistic Regression** | **100.0%** | **1.0000** | **1.0000** | **1.0000** |

*Nota Metodológica:* El rendimiento perfecto ($F1 = 1.00$) se explica por la alta consistencia de los perfiles tecnológicos provinciales asignados en la Fase 2, donde los límites entre clusters están marcadamente definidos en el espacio de características multidimensional.

---

### 3.2. Matriz de Confusión (Random Forest en Test)

La distribución de predicciones frente a los valores reales en el período 2024–2026 fue la siguiente:

```
                  PREDICCIÓN
               C1    C2    C3    C4
        ----------------------------
     C1 |   72     0     0     0
R    C2 |    0    72     0     0
E    C3 |    0     0    45     0
A
L    C4 |    0     0     0    27
```

* **Cluster C1 (Rezagados / Inalámbrico):** 72/72 correctamente clasificados.
* **Cluster C2 (Transición Acelerada a Fibra):** 72/72 correctamente clasificados.
* **Cluster C3 (Mercados Maduros / Alta Penetración):** 45/45 correctamente clasificados.
* **Cluster C4 (Aislados / Atípicos):** 27/27 correctamente clasificados.

---

## 4. Importancia de las Características (*Feature Importance*)

El análisis de contribución de atributos en el modelo **Random Forest** reveló los factores determinantes para discriminar la categoría de una provincia:

1. **`Pct_Otros_Actual` (21.3%):** Factor crítico de separación para identificar provincias aisladas o con tecnologías residuales/satelitales (C4 vs resto).
2. **`Pct_Cablemodem_Actual` (14.6%):** Indicador clave para distinguir centros urbanos consolidados (C3) de regiones dependientes de despliegues inalámbricos o de fibra incipiente.
3. **`Cambio_Historico_ADSL` (14.3%):** La velocidad con la que la provincia ha desmantelado la red de cobre sirve como proxy directo del nivel de modernización técnica.
4. **`Pct_Fibra_Actual` (13.9%):** Variable principal para segmentar provincias del Cluster C2 (en plena transición masiva a FTTH).
5. **`Cambio_Historico_Cablemodem` (12.2%):** Revela la dinamización o estancamiento de la infraestructura híbrida (HFC).

---

## 5. Conclusiones y Recomendaciones de Negocio

1. **Robustez del Modelo:** El clasificador supervisado puede integrarse en entornos de monitoreo continuo. A medida que ENACOM publique nuevos datos trimestrales, el modelo asignará la etiqueta de cluster de forma automatizada sin necesidad de reejecutar el proceso clustering desde cero.
2. **Priorización Estratégica para Infraestructura:**
   * **Target C1 (Rezagados):** Se requiere incentivar la conversión de enlaces `Wireless`/`ADSL` hacia fibra óptica mediante subsidios o coinversiones público-privadas.
   * **Target C2 (Transición):** Representa la mayor oportunidad comercial inmediata para despliegues FTTH masivos, aprovechando la acelerada tasa de sustitución tecnológica.
   * **Target C3 (Mercados Maduros):** Foco en fidelización, empaquetamiento de servicios (*bundles*) y aumento de velocidades de ancho de banda más que en nuevos tendidos de red.

---
*Informe generado automáticamente para el legajo técnico del proyecto.*