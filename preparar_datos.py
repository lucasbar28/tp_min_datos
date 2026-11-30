from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent
ARCHIVO_ORIGINAL = RAIZ / "datasetEtiquetado.csv"
ARCHIVO_CANONICO = RAIZ / "dataset_supervisado.csv"
ARCHIVO_TRAIN = RAIZ / "dataset_supervisado_train.csv"
ARCHIVO_TEST = RAIZ / "dataset_supervisado_test.csv"
CONTEOS_CLUSTER = {"C1": 429, "C2": 247, "C3": 452, "C4": 48}

FEATURES = [
    "Pct_Fibra_Actual",
    "Pct_Cablemodem_Actual",
    "Pct_ADSL_Actual",
    "Pct_Wireless_Actual",
    "Pct_Otros_Actual",
    "Cambio_Historico_Fibra",
    "Cambio_Historico_Cablemodem",
    "Cambio_Historico_ADSL",
    "Penetracion_Total_Actual",
]

NUMERICAS = [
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

COLUMNAS_SALIDA = [
    "Provincia",
    "Año",
    "Trimestre",
    "Periodo",
    "Cluster",
    "Cluster_Future",
    "Silhouette",
    *FEATURES,
]


def periodo_a_texto(periodo):
    periodo = int(periodo)
    return f"{periodo // 4}T{periodo % 4 + 1}"


def cargar_dataset_completo():
    df = pd.read_csv(ARCHIVO_ORIGINAL, skiprows=[1, 2])
    for columna in NUMERICAS:
        if columna in df.columns:
            df[columna] = pd.to_numeric(df[columna], errors="coerce")
    df = df.sort_values(["Provincia", "Año", "Trimestre"]).reset_index(drop=True)
    df["Cluster_Future"] = df.groupby("Provincia")["Cluster"].shift(-4)
    df["Periodo"] = df["Año"].astype(int) * 4 + (df["Trimestre"].astype(int) - 1)
    return df


def cargar_dataset():
    df = cargar_dataset_completo()
    return df.dropna(subset=FEATURES + ["Cluster_Future", "Año"]).copy()


def load_supervised_split():
    df = cargar_dataset()
    train = df[df["Año"] <= 2023].sort_values(["Año", "Trimestre", "Provincia"]).reset_index(drop=True)
    test = df[df["Año"] >= 2024].sort_values(["Año", "Trimestre", "Provincia"]).reset_index(drop=True)
    return df, train, test


def validar_integridad(completo=None, train=None, test=None):
    if completo is None:
        completo = cargar_dataset_completo()
    if train is None or test is None:
        _, train, test = load_supervised_split()

    assert len(completo) == 1176, "El dataset etiquetado debe tener 1.176 filas"
    assert completo["Provincia"].nunique() == 24, "Deben haber 24 jurisdicciones"
    assert completo["Periodo"].nunique() == 49, "Deben haber 49 trimestres"
    assert completo["Cluster"].value_counts().sort_index().to_dict() == CONTEOS_CLUSTER, (
        "Los conteos por cluster no coinciden con el dataset etiquetado"
    )
    assert (test["Cluster_Future"] == "C1").sum() == 0, "C1 no debe tener casos en el test t+4"


def exportar_csv():
    df, train, test = load_supervised_split()
    validar_integridad(cargar_dataset_completo(), train, test)
    for destino, datos in [
        (ARCHIVO_CANONICO, df),
        (ARCHIVO_TRAIN, train),
        (ARCHIVO_TEST, test),
    ]:
        datos[COLUMNAS_SALIDA].to_csv(destino, index=False, encoding="utf-8")
    print(f"Dataset canónico: {len(df)} filas; train: {len(train)}; test: {len(test)}")
    print(f"Columnas: {COLUMNAS_SALIDA}")
    print(f"Clases en train: {train['Cluster_Future'].value_counts().sort_index().to_dict()}")
    print(f"Clases en test: {test['Cluster_Future'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    exportar_csv()
