from pathlib import Path

import pandas as pd

ANIO_PROYECTADO = 2026

METRIC_COLUMNS = {
    "Penetración total": "Penetracion_Total_Actual",
    "Fibra Óptica": "Pct_Fibra_Actual",
    "Cablemódem": "Pct_Cablemodem_Actual",
    "ADSL": "Pct_ADSL_Actual",
    "Wireless": "Pct_Wireless_Actual",
    "Otros": "Pct_Otros_Actual",
}

NUMERIC_COLS = [
    "Año",
    "Trimestre",
    "ADSL",
    "Cablemodem",
    "Fibra Optica",
    "Wireless",
    "Otros",
    "Total",
    "Penetracion_Total_Actual",
    "Pct_Fibra_Actual",
    "Pct_Cablemodem_Actual",
    "Pct_ADSL_Actual",
    "Cambio_Historico_Fibra",
    "Cambio_Historico_Cablemodem",
    "Cambio_Historico_ADSL",
    "Pct_Wireless_Actual",
    "Cambio_Historico_Wireless",
    "Pct_Otros_Actual",
    "Cambio_Historico_Otros",
    "Silhouette",
]


def cargar_dataset_completo():
    ruta = Path(__file__).resolve().parent / "datasetEtiquetado.csv"
    df = pd.read_csv(ruta, skiprows=[1, 2])
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def etiqueta_anio(anio, anio_proyectado=ANIO_PROYECTADO):
    anio = int(anio)
    tipo = "proyectado" if anio >= anio_proyectado else "histórico"
    return f"{anio} ({tipo})"


def agregar_baseline(df, metric_col, anio_proyectado=ANIO_PROYECTADO):
    out = df.copy()
    out["Es_Proyectado"] = out["Año"] >= anio_proyectado
    historico = out[~out["Es_Proyectado"]].sort_values(
        ["Provincia", "Año", "Trimestre"]
    )
    referencia = (
        historico.groupby("Provincia", as_index=False)
        .tail(1)[["Provincia", metric_col]]
        .rename(columns={metric_col: "Baseline_Proyectado"})
    )
    out = out.merge(referencia, on="Provincia", how="left")
    out["Valor"] = out[metric_col]
    out["Baseline"] = out["Valor"].where(
        ~out["Es_Proyectado"], out["Baseline_Proyectado"]
    )
    out["Baseline"] = out["Baseline"].fillna(out["Valor"])
    out["Delta"] = out["Valor"] - out["Baseline"]
    return out


if __name__ == "__main__":
    datos = agregar_baseline(
        cargar_dataset_completo(), METRIC_COLUMNS["Fibra Óptica"]
    )
    muestra = datos[datos["Es_Proyectado"]][
        ["Provincia", "Año", "Trimestre", "Valor", "Baseline", "Delta"]
    ]
    print(muestra.head(10).round(2).to_string(index=False))
