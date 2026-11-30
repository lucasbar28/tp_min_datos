import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import (
    ANIO_PROYECTADO,
    METRIC_COLUMNS,
    agregar_baseline,
    cargar_dataset_completo,
    etiqueta_anio,
)

TODOS_ANIOS = "Todos los años"
CLUSTERS = ["C1", "C2", "C3", "C4"]
CLUSTER_COLORS = {
    "C1": "#94A3B8",
    "C2": "#22C55E",
    "C3": "#F59E0B",
    "C4": "#A78BFA",
}
CLUSTER_COLORS_RGB = {
    "C1": [148, 163, 184],
    "C2": [34, 197, 94],
    "C3": [245, 158, 11],
    "C4": [167, 139, 250],
}

# Configuración de página
st.set_page_config(
    page_title="Evolución del Internet en Argentina - 3D",
    page_icon="🌐",
    layout="wide",
)

# Estilos oscuros inspirados en el tablero de ProHuerta (sin navbar)
st.markdown(
    """
    <style>
    .stApp, [data-testid="stHeader"], [data-testid="stSidebar"] {
        background-color: #090E1A !important;
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] {
        background-color: #0D1424 !important;
        border-right: 1px solid rgba(148, 163, 184, 0.16) !important;
    }
    .block-container {
        padding-top: 3.6rem !important;
        padding-bottom: 2rem !important;
        max-width: 98% !important;
    }
    .dash-card {
        background-color: #11192C;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 14px;
    }
    .kpi-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        background-color: #11192C;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 12px 20px;
        margin-bottom: 16px;
        align-items: center;
        justify-content: space-between;
    }
    .kpi-item {
        display: flex;
        align-items: center;
        gap: 10px;
        min-width: 170px;
    }
    .kpi-label {
        font-size: 11px;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 16px;
        font-weight: 700;
        color: #F8FAFC;
    }
    .card-title {
        font-size: 16px;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 2px 0;
    }
    .card-sub {
        font-size: 12px;
        color: #94A3B8;
        margin: 0 0 12px 0;
    }
    .badge-cluster {
        display: inline-block;
        background-color: rgba(59, 130, 246, 0.18);
        border: 1px solid rgba(96, 165, 250, 0.45);
        color: #93C5FD;
        font-size: 12px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 12px;
    }
    .metric-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 7px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
        font-size: 13px;
    }
    .metric-row:last-child {
        border-bottom: none;
    }
    .metric-name {
        color: #94A3B8;
    }
    .metric-val {
        font-weight: 700;
        color: #F8FAFC;
        font-size: 14px;
    }
    .sidebar-stat {
        padding: 8px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    }
    .sidebar-stat:last-child {
        border-bottom: none;
    }
    .sidebar-stat-label {
        font-size: 12px;
        color: #94A3B8;
    }
    .sidebar-stat-num {
        font-size: 20px;
        font-weight: 700;
        color: #F8FAFC;
    }
    .sidebar-stat-sub {
        font-size: 11px;
        color: #64748B;
    }
    [data-testid="stExpander"] {
        background-color: #11192C !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_and_train():
    df = cargar_dataset_completo()
    feature_cols = [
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

    df_model = df.dropna(subset=feature_cols + ["Cluster", "Año"]).copy()
    train_df = df_model[df_model["Año"] <= ANIO_PROYECTADO - 3]

    clf = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    )
    clf.fit(train_df[feature_cols], train_df["Cluster"])
    df_model["Pred_Supervisado"] = clf.predict(df_model[feature_cols])
    df_model["Acierto_Supervisado"] = (
        df_model["Pred_Supervisado"] == df_model["Cluster"]
    ).astype(float) * 100.0

    df_model = df_model.sort_values(["Provincia", "Año", "Trimestre"]).copy()
    df_model["Cluster_Future"] = df_model.groupby("Provincia")["Cluster"].shift(-4)
    df_future = df_model.dropna(subset=["Cluster_Future"]).copy()
    clases = sorted(df_future["Cluster_Future"].unique())
    train_future = df_future[df_future["Año"] <= 2023]
    test_future = df_future[df_future["Año"] >= 2024]

    rf = RandomForestClassifier(
        random_state=42, n_estimators=200, max_depth=None, min_samples_leaf=1
    )
    rf.fit(train_future[feature_cols], train_future["Cluster_Future"])
    df_model["Pred_Cluster_Future"] = rf.predict(df_model[feature_cols])
    predicciones = rf.predict(test_future[feature_cols])
    matriz = confusion_matrix(
        test_future["Cluster_Future"], predicciones, labels=clases
    )
    matriz_df = pd.DataFrame(matriz, index=clases, columns=clases)

    return df_model, matriz_df


@st.cache_data
def load_provincias_geojson():
    geo_path = Path(__file__).resolve().parent / "provincias_argentina.geojson"
    with geo_path.open("r", encoding="utf-8") as f:
        geojson = json.load(f)

    name_map = {
        "Ciudad Autónoma de Buenos Aires": "CABA",
        "Santiago del Estero": "Santiago Del Estero",
        "Tierra del Fuego, Antártida e Islas del Atlántico Sur": "Tierra Del Fuego",
    }
    for feature in geojson.get("features", []):
        props = feature.setdefault("properties", {})
        nombre = props.get("nombre", "")
        props["nombre_dataset"] = name_map.get(nombre, nombre)
    return geojson


def build_3d_map(cache_key, periodo_df, metrica_label, periodo_mapa_proyectado):
    geojson = load_provincias_geojson()
    map_df = periodo_df.copy()
    map_df["Cluster_Real"] = map_df["Cluster"].astype(str)
    map_df = map_df.sort_values("Provincia")

    by_prov = {
        str(row["Provincia"]): {
            "cluster": row["Cluster_Real"],
            "valor": float(row["Valor"]),
            "baseline": float(row["Baseline"]),
            "delta": float(row["Delta"]),
        }
        for _, row in map_df.iterrows()
    }

    features = []
    for feature in geojson.get("features", []):
        props = dict(feature.get("properties", {}))
        prov = props.get("nombre_dataset")
        info = by_prov.get(prov)
        cluster = info["cluster"] if info else "—"
        rgb = CLUSTER_COLORS_RGB.get(cluster, [100, 116, 139])
        props["cluster"] = cluster
        props["fill_color"] = [*rgb, 120 if info else 25]
        props["detalle"] = (
            f"{prov} · {cluster} · {metrica_label} {info['valor']:.1f} · "
            f"Baseline {info['baseline']:.1f} · Delta {info['delta']:+.1f}"
            if info
            else f"{prov} · sin datos"
        )
        item = dict(feature)
        item["properties"] = props
        features.append(item)

    tile_layer = pdk.Layer(
        "TileLayer",
        data=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        tile_size=256,
        min_zoom=0,
        max_zoom=19,
        max_requests=-1,
        attribution="Tiles © Esri",
    )
    geo_layer = pdk.Layer(
        "GeoJsonLayer",
        data=features,
        stroked=True,
        filled=True,
        get_fill_color="properties.fill_color",
        get_line_color=[248, 250, 252, 150],
        line_width_min_pixels=1,
        get_line_width=1,
        opacity=0.75,
        pickable=True,
        auto_highlight=True,
    )

    centers = {}
    for feature in geojson.get("features", []):
        props = feature.get("properties", {})
        prov = props.get("nombre_dataset")
        centroid = props.get("centroide", {})
        if prov and "lon" in centroid and "lat" in centroid:
            centers[prov] = (float(centroid["lon"]), float(centroid["lat"]))

    label_offsets = {
        "CABA": (1.8, 0.4),
        "Buenos Aires": (1.0, 0.0),
        "Tierra Del Fuego": (3.5, 1.0),
        "Santa Cruz": (0.5, 0.0),
    }
    columns = []
    for _, row in map_df.iterrows():
        prov = str(row["Provincia"])
        if prov not in centers:
            continue
        lon, lat = centers[prov]
        off_lon, off_lat = label_offsets.get(prov, (0.0, 0.0))
        lon += off_lon
        lat += off_lat
        gap = 0.45 if prov != "CABA" else 0.18
        baseline = float(row["Baseline"])
        valor = float(row["Valor"])
        delta = float(row["Delta"])
        columns.append(
            {
                "provincia": prov,
                "lon": lon - gap,
                "lat": lat,
                "altura": baseline,
                "color": [248, 250, 252, 235],
                "detalle": f"{prov} · Baseline {baseline:.1f} · Delta {delta:+.1f}",
            }
        )
        columns.append(
            {
                "provincia": prov,
                "lon": lon + gap,
                "lat": lat,
                "altura": valor,
                "color": [239, 68, 68, 235],
                "detalle": (
                    f"{prov} · {metrica_label} {valor:.1f} · "
                    f"Baseline {baseline:.1f} · Delta {delta:+.1f}"
                ),
            }
        )

    column_layer = pdk.Layer(
        "ColumnLayer",
        data=columns,
        get_position="[lon, lat]",
        get_elevation="altura",
        elevation_scale=6000,
        radius=22000,
        disk_resolution=12,
        coverage=0.9,
        extruded=True,
        get_fill_color="color",
        pickable=True,
        auto_highlight=True,
    )

    return pdk.Deck(
        layers=[tile_layer, geo_layer, column_layer],
        initial_view_state=pdk.ViewState(
            latitude=-38.5,
            longitude=-63.5,
            zoom=3.15,
            pitch=45,
            bearing=0,
        ),
        map_style=None,
        tooltip={"text": "{detalle}"},
    )


def cluster_legend_html(map_df, periodo_mapa_proyectado):
    anio = int(map_df["Año"].iloc[0]) if not map_df.empty else None
    periodo_sufijo = (
        f"en {anio} (proyectado)"
        if periodo_mapa_proyectado and anio is not None
        else "en este año"
    )
    items = []
    for cluster in CLUSTERS:
        count = int((map_df["Cluster"].astype(str) == cluster).sum())
        suffix = "provincia" if count == 1 else "provincias"
        color = CLUSTER_COLORS[cluster]
        items.append(
            '<div style="display:flex;align-items:center;gap:7px;margin:3px 0;'
            'font-size:11px;color:#F8FAFC;">'
            f'<span style="width:10px;height:10px;background:{color};'
            'border-radius:2px;display:inline-block;"></span>'
            f"{cluster} · {count} {suffix} {periodo_sufijo}</div>"
        )
    return (
        '<div style="background:rgba(15,23,42,0.88);border:1px solid '
        'rgba(148,163,184,0.35);border-radius:8px;padding:8px 10px;">'
        + "".join(items)
        + "</div>"
    )


def periodo_unico_para_mapa(df):
    if df.empty:
        return df.copy(), "—", False
    periodos = (
        df[["Año", "Trimestre"]].drop_duplicates().sort_values(["Año", "Trimestre"])
    )
    fila = periodos.iloc[-1]
    periodo_df = df[
        (df["Año"] == fila["Año"]) & (df["Trimestre"] == fila["Trimestre"])
    ].copy()
    etiqueta = f"{int(fila['Trimestre'])}T {etiqueta_anio(fila['Año'])}"
    return periodo_df, etiqueta, bool(fila["Año"] >= ANIO_PROYECTADO)


TECNOLOGIAS = [
    ("Fibra Óptica", "Pct_Fibra_Actual", "#38BDF8"),
    ("Cablemódem", "Pct_Cablemodem_Actual", "#F59E0B"),
    ("ADSL", "Pct_ADSL_Actual", "#94A3B8"),
    ("Wireless", "Pct_Wireless_Actual", "#34D399"),
    ("Otros", "Pct_Otros_Actual", "#A78BFA"),
]
AGREGADO_NACIONAL = "Promedio nacional"


def serie_tecnologias(df):
    return (
        df.groupby(["Año", "Trimestre"], as_index=False)
        .agg({columna: "mean" for _, columna, _ in TECNOLOGIAS})
        .sort_values(["Año", "Trimestre"])
    )


def etiqueta_periodo(fila):
    return f"{int(fila['Trimestre'])}T {int(fila['Año'])}"


def build_tecnologia_chart(df_tecnologia, modo="apilado"):
    grafico = go.Figure()
    periodos = [etiqueta_periodo(fila) for _, fila in df_tecnologia.iterrows()]

    if modo == "apilado":
        for nombre, columna, color in TECNOLOGIAS:
            grafico.add_trace(
                go.Scatter(
                    x=periodos,
                    y=df_tecnologia[columna],
                    mode="lines",
                    stackgroup="mix",
                    line=dict(color=color, width=0.5),
                    name=nombre,
                    hovertemplate="%{x}<br>" + nombre + ": %{y:.1f}%<extra></extra>",
                )
            )
        titulo_y = "Participación (%)"
    else:
        for nombre, columna, color in TECNOLOGIAS:
            grafico.add_trace(
                go.Scatter(
                    x=periodos,
                    y=df_tecnologia[columna],
                    mode="lines+markers" if len(periodos) <= 12 else "lines",
                    line=dict(color=color, width=2.5 if nombre == "Fibra Óptica" else 2),
                    marker=dict(size=4),
                    name=nombre,
                    hovertemplate="%{x}<br>" + nombre + ": %{y:.1f}%<extra></extra>",
                )
            )
        titulo_y = "Participación (%)"

    grafico.update_layout(
        barmode="stack",
        paper_bgcolor="#11192C",
        plot_bgcolor="#11192C",
        height=230,
        margin=dict(l=8, r=8, t=26, b=8),
        legend=dict(
            orientation="h",
            y=1.15,
            x=0,
            font=dict(color="#CBD5E1", size=11),
        ),
        xaxis=dict(
            tickfont=dict(color="#94A3B8", size=10),
            showgrid=False,
            nticks=8 if len(periodos) > 20 else len(periodos),
        ),
        yaxis=dict(
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(148, 163, 184, 0.12)",
            title=titulo_y,
            range=[0, 100],
        ),
        hovermode="x unified",
    )
    return grafico


def build_confusion_chart(matriz_df):
    clases = list(matriz_df.columns)
    matriz = matriz_df.to_numpy()
    texto = [
        [f"{clases[i]} → {clases[j]}<br>{matriz[i, j]} filas" for j in range(len(clases))]
        for i in range(len(clases))
    ]
    grafico = go.Figure(
        go.Heatmap(
            z=matriz,
            x=[f"Predicho {c}" for c in clases],
            y=[f"Real {c}" for c in clases],
            text=texto,
            texttemplate="%{z}",
            hovertemplate="%{text}<extra></extra>",
            colorscale="Blues",
            showscale=True,
            colorbar=dict(tickfont=dict(color="#94A3B8", size=10)),
        )
    )
    grafico.update_layout(
        paper_bgcolor="#11192C",
        plot_bgcolor="#11192C",
        height=230,
        margin=dict(l=8, r=8, t=26, b=8),
        xaxis=dict(tickfont=dict(color="#CBD5E1", size=11), showgrid=False),
        yaxis=dict(tickfont=dict(color="#CBD5E1", size=11), showgrid=False),
    )
    return grafico


def build_transicion_chart(df, df_base):
    agg = (
        df.groupby("Provincia", as_index=False)
        .agg(
            Fibra=("Pct_Fibra_Actual", "mean"),
            ADSL=("Pct_ADSL_Actual", "mean"),
            Penetracion=("Penetracion_Total_Actual", "mean"),
            Cluster=("Cluster", "last"),
        )
        .sort_values("Fibra", ascending=True)
    )

    grafico = go.Figure()
    grafico.add_trace(
        go.Bar(
            y=agg["Provincia"],
            x=agg["Fibra"],
            orientation="h",
            name="Fibra Óptica (%)",
            marker_color="#38BDF8",
            customdata=agg[["ADSL", "Penetracion", "Cluster"]],
            hovertemplate=(
                "%{y}<br>Fibra: %{x:.1f}%<br>ADSL: %{customdata[0]:.1f}%"
                "<br>Penetración: %{customdata[1]:.2f} c/100 hab."
                "<br>Cluster: %{customdata[2]}<extra></extra>"
            ),
        )
    )

    for cluster in CLUSTERS:
        subset = agg[agg["Cluster"].astype(str) == cluster]
        if subset.empty:
            continue
        grafico.add_trace(
            go.Scatter(
                x=subset["Fibra"],
                y=subset["Provincia"],
                mode="markers",
                marker=dict(
                    color=CLUSTER_COLORS[cluster],
                    size=9,
                    symbol="diamond",
                    line=dict(color="#F8FAFC", width=1),
                ),
                name=f"Cluster {cluster}",
                hovertemplate=(
                    "%{y}<br>Fibra: %{x:.1f}%<br>Cluster " + cluster + "<extra></extra>"
                ),
            )
        )

    base = df_base.copy()
    base["Periodo"] = (
        base["Año"].astype(int) * 4 + base["Trimestre"].astype(int) - 1
    )
    futuros = dict(
        zip(zip(base["Provincia"], base["Periodo"]), base["Pct_Fibra_Actual"])
    )

    actual_x, actual_y, actual_txt = [], [], []
    futuro_x, futuro_y, futuro_txt = [], [], []
    linea_x, linea_y = [], []
    for provincia in agg["Provincia"]:
        grupo = df[df["Provincia"] == provincia].copy()
        if grupo.empty:
            continue
        grupo["Periodo"] = (
            grupo["Año"].astype(int) * 4 + grupo["Trimestre"].astype(int) - 1
        )
        candidatos = grupo.sort_values("Periodo").iloc[::-1]
        seleccion = None
        for _, fila in candidatos.iterrows():
            periodo_candidato = int(fila["Periodo"])
            if (provincia, periodo_candidato + 4) in futuros:
                seleccion = (
                    periodo_candidato,
                    float(fila["Pct_Fibra_Actual"]),
                )
                break
        if seleccion is None:
            ultima = candidatos.iloc[0]
            seleccion = (int(ultima["Periodo"]), float(ultima["Pct_Fibra_Actual"]))
        periodo, valor = seleccion
        etiqueta_t = f"{periodo // 4} T{periodo % 4 + 1}"
        actual_x.append(valor)
        actual_y.append(provincia)
        actual_txt.append(
            f"{provincia}<br>Actual ({etiqueta_t}): {valor:.1f}%<extra></extra>"
        )
        futuro = futuros.get((provincia, periodo + 4))
        if futuro is None:
            continue
        futuro = float(futuro)
        linea_x.extend([valor, futuro, None])
        linea_y.extend([provincia, provincia, None])
        futuro_x.append(futuro)
        futuro_y.append(provincia)
        futuro_txt.append(
            f"{provincia}<br>t+4: {futuro:.1f}%<br>Delta: {futuro - valor:+.1f} p.p.<extra></extra>"
        )

    grafico.add_trace(
        go.Scatter(
            x=linea_x,
            y=linea_y,
            mode="lines",
            line=dict(color="#E2E8F0", width=1.5, dash="dot"),
            name="Trayectoria t → t+4",
            hoverinfo="skip",
        )
    )
    grafico.add_trace(
        go.Scatter(
            x=actual_x,
            y=actual_y,
            mode="markers",
            marker=dict(
                symbol="circle",
                size=8,
                color="#F8FAFC",
                line=dict(color="#0F172A", width=1),
            ),
            name="Punto actual (t)",
            text=actual_txt,
            hovertemplate="%{text}",
        )
    )
    grafico.add_trace(
        go.Scatter(
            x=futuro_x,
            y=futuro_y,
            mode="markers",
            marker=dict(
                symbol="triangle-up",
                size=10,
                color="#34D399",
                line=dict(color="#0F172A", width=1),
            ),
            name="Punto t+4",
            text=futuro_txt,
            hovertemplate="%{text}",
        )
    )

    grafico.update_layout(
        paper_bgcolor="#11192C",
        plot_bgcolor="#11192C",
        height=330,
        margin=dict(l=8, r=8, t=26, b=8),
        legend=dict(
            orientation="h",
            y=1.15,
            x=0,
            font=dict(color="#CBD5E1", size=11),
        ),
        xaxis=dict(
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(148, 163, 184, 0.12)",
            title="Fibra Óptica promedio (%)",
        ),
        yaxis=dict(
            tickfont=dict(color="#94A3B8", size=10),
            showgrid=False,
            autorange="reversed",
        ),
        bargap=0.45,
        hovermode="closest",
    )
    return grafico


def build_asimetria_chart(df_base, anio):
    subset = df_base[df_base["Año"].astype(int) == anio].copy()
    subset["Periodo"] = (
        subset["Año"].astype(int) * 4 + subset["Trimestre"].astype(int) - 1
    )
    indices = subset.groupby("Provincia")["Periodo"].idxmax()
    corte = subset.loc[indices].copy()
    corte["Cambia"] = (
        corte["Cluster"].astype(str)
        != corte["Pred_Cluster_Future"].astype(str)
    )
    estables = int((~corte["Cambia"]).sum())
    cambiantes = int(corte["Cambia"].sum())

    grafico = go.Figure(
        go.Bar(
            x=["Estable", "Cambia"],
            y=[estables, cambiantes],
            text=[estables, cambiantes],
            textposition="auto",
            marker_color=["#475569", "#F59E0B"],
            hovertemplate="%{x}: %{y} provincias<extra></extra>",
        )
    )
    grafico.update_layout(
        paper_bgcolor="#11192C",
        plot_bgcolor="#11192C",
        height=230,
        margin=dict(l=8, r=8, t=26, b=8),
        xaxis=dict(tickfont=dict(color="#CBD5E1", size=11), showgrid=False),
        yaxis=dict(
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(148, 163, 184, 0.12)",
            title="Provincias",
        ),
    )
    return grafico, corte


def build_proyeccion_chart(df_base, metric_col, etiqueta_metrica, es_porcentaje):
    base = df_base.copy()
    base["Periodo"] = (
        base["Año"].astype(int) * 4 + base["Trimestre"].astype(int) - 1
    )
    periodos = set(base["Periodo"])
    periodo_t = max(p for p in periodos if p + 4 in periodos)
    valores = dict(zip(zip(base["Provincia"], base["Periodo"]), base[metric_col]))

    registros = []
    for provincia in sorted(base["Provincia"].unique()):
        esperado = valores.get((provincia, periodo_t))
        proyectado = valores.get((provincia, periodo_t + 4))
        if esperado is None or proyectado is None:
            continue
        esperado = float(esperado)
        proyectado = float(proyectado)
        diff = proyectado - esperado
        rel = 100.0 * diff / esperado if esperado != 0 else 0.0
        registros.append(
            {
                "Provincia": provincia,
                "Esperado": esperado,
                "Proyectado": proyectado,
                "Diff": diff,
                "Rel": rel,
            }
        )

    agg = pd.DataFrame(registros)
    agg = agg.reindex(agg["Diff"].abs().sort_values(ascending=False).index)
    decimales = 1 if es_porcentaje else 2
    unidad = "p.p." if es_porcentaje else "%"
    etiquetas = [
        f"{fila.Diff:+.{decimales}f} {unidad}" if es_porcentaje
        else f"{fila.Rel:+.1f}%"
        for fila in agg.itertuples()
    ]
    detalles = [
        (
            f"{fila.Diff:+.1f} p.p. ({fila.Rel:+.1f}% rel.)"
            if es_porcentaje
            else f"{fila.Rel:+.1f}% ({fila.Diff:+.2f} c/100 hab.)"
        )
        for fila in agg.itertuples()
    ]

    etiqueta_t = f"{periodo_t // 4} T{periodo_t % 4 + 1}"
    etiqueta_t4 = f"{(periodo_t + 4) // 4} T{(periodo_t + 4) % 4 + 1}"
    grafico = go.Figure()
    grafico.add_trace(
        go.Bar(
            y=agg["Provincia"],
            x=agg["Esperado"],
            orientation="h",
            name=f"Esperado ({etiqueta_t})",
            marker_color="#475569",
            hovertemplate=(
                f"%{{y}}<br>{etiqueta_metrica} esperado: %{{x:.{decimales}f}}"
                "<extra></extra>"
            ),
        )
    )
    grafico.add_trace(
        go.Bar(
            y=agg["Provincia"],
            x=agg["Proyectado"],
            orientation="h",
            name=f"Proyectado ({etiqueta_t4})",
            marker_color=[
                "#34D399" if fila >= 0 else "#EF4444" for fila in agg["Diff"]
            ],
            text=etiquetas,
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=10),
            customdata=list(zip(agg["Proyectado"], detalles)),
            hovertemplate=(
                f"%{{y}}<br>{etiqueta_metrica} proyectado: %{{customdata[0]:.{decimales}f}}"
                "<br>Diferencia: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    grafico.update_layout(
        barmode="group",
        paper_bgcolor="#11192C",
        plot_bgcolor="#11192C",
        height=460,
        margin=dict(l=8, r=58, t=26, b=8),
        legend=dict(
            orientation="h",
            y=1.15,
            x=0,
            font=dict(color="#CBD5E1", size=11),
        ),
        xaxis=dict(
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(148, 163, 184, 0.12)",
            title=etiqueta_metrica,
        ),
        yaxis=dict(
            tickfont=dict(color="#CBD5E1", size=10),
            showgrid=False,
            autorange="reversed",
        ),
        bargap=0.2,
        hovermode="closest",
    )
    return grafico, etiqueta_t, etiqueta_t4, unidad


# --- Carga y entrenamiento ---
dataset_base, matriz_confusion = load_and_train()
provincias_disp = sorted(dataset_base["Provincia"].dropna().unique())
anios_disp = sorted(dataset_base["Año"].dropna().unique().astype(int))
trimestres_disp = sorted(dataset_base["Trimestre"].dropna().unique().astype(int))

# --- Barra lateral: Filtros + Resumen general ---
with st.sidebar:
    st.markdown("### 🎛️ Filtros de análisis")
    anio_seleccionado = st.selectbox(
        "Año de evaluación",
        options=[TODOS_ANIOS] + [etiqueta_anio(a) for a in anios_disp],
        index=0,
    )
    trimestre_seleccionado = st.selectbox(
        "Trimestre de evaluación",
        options=["Todos los trimestres"] + [f"{t}T" for t in trimestres_disp],
        index=0,
    )
    metrica_seleccionada = st.selectbox(
        "Métrica del mapa",
        options=list(METRIC_COLUMNS.keys()),
        index=0,
    )

    solo_seleccionadas = st.checkbox("Filtrar provincias específicas", value=False)
    if solo_seleccionadas:
        prov_seleccionadas = st.multiselect(
            "Provincias",
            options=provincias_disp,
            default=provincias_disp[:6],
        )
    else:
        prov_seleccionadas = provincias_disp
        st.caption(f"Mostrando todas las provincias ({len(provincias_disp)})")

    default_destacada = (
        "Buenos Aires" if "Buenos Aires" in prov_seleccionadas else prov_seleccionadas[0]
        if prov_seleccionadas
        else provincias_disp[0]
    )
    provincia_destacada = st.selectbox(
        "Provincia destacada",
        options=prov_seleccionadas if prov_seleccionadas else provincias_disp,
        index=(
            prov_seleccionadas.index(default_destacada)
            if prov_seleccionadas and default_destacada in prov_seleccionadas
            else 0
        ),
    )

    st.markdown("---")
    st.markdown("### 📊 Resumen general")

dataset_df = agregar_baseline(
    dataset_base, METRIC_COLUMNS[metrica_seleccionada]
)

trimestre_filtro = (
    None
    if trimestre_seleccionado == "Todos los trimestres"
    else int(trimestre_seleccionado.replace("T", ""))
)
anio_filtro = (
    None
    if anio_seleccionado == TODOS_ANIOS
    else int(anio_seleccionado.split(" ")[0])
)
anio_etiqueta = (
    etiqueta_anio(anio_filtro) if anio_filtro is not None else TODOS_ANIOS
)

filtered_df = dataset_df[dataset_df["Provincia"].isin(prov_seleccionadas)].copy()
if anio_filtro is not None:
    filtered_df = filtered_df[filtered_df["Año"] == anio_filtro]
if trimestre_filtro is not None:
    filtered_df = filtered_df[filtered_df["Trimestre"] == trimestre_filtro]

if anio_filtro is None and trimestre_filtro is None:
    periodo_filtro_label = TODOS_ANIOS
elif anio_filtro is None:
    periodo_filtro_label = f"{trimestre_filtro}T · todos los años"
elif trimestre_filtro is None:
    periodo_filtro_label = f"{anio_etiqueta} · todos los trimestres"
else:
    periodo_filtro_label = f"{trimestre_filtro}T {anio_etiqueta}"

if filtered_df.empty:
    st.warning("No hay datos para la combinación de filtros seleccionada.")
    st.stop()

mapa_df, periodo_mapa_label, periodo_mapa_proyectado = periodo_unico_para_mapa(
    filtered_df
)

acc_global = filtered_df["Acierto_Supervisado"].mean()
sil_global = filtered_df["Silhouette"].mean()
cluster_lider = (
    filtered_df["Cluster"].mode().iloc[0]
    if not filtered_df["Cluster"].mode().empty
    else "—"
)

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-stat">
            <div class="sidebar-stat-label">Total Provincias</div>
            <div class="sidebar-stat-num">{filtered_df['Provincia'].nunique()}</div>
        </div>
        <div class="sidebar-stat">
            <div class="sidebar-stat-label">Clúster predominante</div>
            <div class="sidebar-stat-num">{cluster_lider}</div>
            <div class="sidebar-stat-sub">Segmentación K-Means</div>
        </div>
        <div class="sidebar-stat">
            <div class="sidebar-stat-label">Accuracy Test Promedio</div>
            <div class="sidebar-stat-num">{acc_global:.1f}%</div>
            <div class="sidebar-stat-sub">Regresión Logística</div>
        </div>
        <div class="sidebar-stat">
            <div class="sidebar-stat-label">Silhouette Promedio</div>
            <div class="sidebar-stat-num">{sil_global:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- Encabezado + Franja superior de KPIs ---
st.markdown(
    """
    <div style="margin-bottom: 12px;">
        <div style="font-size: 24px; font-weight: 800; color: #F8FAFC; line-height: 1.25;">
            🌐 Evolución del Internet en Argentina
        </div>
        <div style="font-size: 13px; color: #94A3B8; margin-top: 3px;">
            Comparativa por provincia: Modelo Supervisado (Regresión Logística) vs. Modelo No Supervisado (K-Means)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="kpi-strip">
        <div class="kpi-item">
            <div>
                <div class="kpi-label">Período</div>
                <div class="kpi-value">{periodo_filtro_label}</div>
            </div>
        </div>
        <div class="kpi-item">
            <div>
                <div class="kpi-label">Modelos</div>
                <div class="kpi-value">Reg. Logística vs K-Means</div>
            </div>
        </div>
        <div class="kpi-item">
            <div>
                <div class="kpi-label">Cobertura</div>
                <div class="kpi-value">{filtered_df['Provincia'].nunique()} Provincias</div>
            </div>
        </div>
        <div class="kpi-item">
            <div>
                <div class="kpi-label">Accuracy Promedio Test</div>
                <div class="kpi-value">{acc_global:.1f}%</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Fila principal: Mapa 3D (centro) + Provincia destacada (derecha) ---
col_mapa, col_detalle = st.columns([2.55, 1], gap="medium")

with col_mapa:
    st.markdown(
        f"""
        <div class="dash-card">
            <div class="card-title">Mapa satelital de Clusters y Conectividad • Argentina</div>
            <div class="card-sub">Período del mapa: <b>{periodo_mapa_label}</b> • Relleno: cluster real (C1–C4) • Columna izquierda: Baseline (blanca) • Columna derecha: {metrica_seleccionada} (roja)</div>
        """,
        unsafe_allow_html=True,
    )
    cache_key = (
        f"{','.join(sorted(prov_seleccionadas))}_{anio_seleccionado}_"
        f"{trimestre_seleccionado}_{metrica_seleccionada}"
    )
    deck = build_3d_map(
        cache_key,
        mapa_df,
        metrica_seleccionada,
        periodo_mapa_proyectado,
    )
    st.pydeck_chart(deck, height=560)
    st.markdown(cluster_legend_html(mapa_df, periodo_mapa_proyectado), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_detalle:
    prov_df = mapa_df[mapa_df["Provincia"] == provincia_destacada]
    if prov_df.empty:
        prov_df = mapa_df

    latest_prov = prov_df.iloc[0]
    valor_prov = latest_prov["Valor"]
    baseline_prov = latest_prov["Baseline"]
    delta_prov = latest_prov["Delta"]
    pen_prov = latest_prov["Penetracion_Total_Actual"]
    cluster_real_prov = latest_prov["Cluster"]
    cluster_pred_prov = latest_prov["Pred_Supervisado"]
    sil_prov = prov_df["Silhouette"].mean()

    st.markdown(
        f"""
        <div class="dash-card">
            <div style="font-size: 12px; color: #94A3B8;">Provincia destacada</div>
            <div style="font-size: 22px; font-weight: 800; color: #F8FAFC; margin: 2px 0 8px 0;">
                {provincia_destacada}
            </div>
            <div class="badge-cluster">Clúster real: {cluster_real_prov} • Predicho: {cluster_pred_prov}</div>
            <div class="metric-row">
                <span class="metric-name">{metrica_seleccionada} ({periodo_mapa_label})</span>
                <span class="metric-val">{valor_prov:.1f}</span>
            </div>
            <div class="metric-row">
                <span class="metric-name">Baseline</span>
                <span class="metric-val">{baseline_prov:.1f}</span>
            </div>
            <div class="metric-row">
                <span class="metric-name">Delta vs. baseline</span>
                <span class="metric-val">{delta_prov:+.1f}</span>
            </div>
            <div class="metric-row">
                <span class="metric-name">Penetración Total</span>
                <span class="metric-val">{pen_prov:.2f}</span>
            </div>
            <div class="metric-row">
                <span class="metric-name">Silhouette Score</span>
                <span class="metric-val">{sil_prov:.3f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- Fila inferior: Evolución tecnológica + Asimetría provincial ---
col_evolucion, col_transicion = st.columns(2, gap="medium")

with col_evolucion:
    st.markdown(
        """
        <div class="dash-card">
            <div class="card-title">Evolución trimestral de la mezcla tecnológica</div>
            <div class="card-sub">Series 2014 T1 – 2026 T1: sustitución de ADSL por Fibra Óptica y comportamiento de Cablemódem</div>
        """,
        unsafe_allow_html=True,
    )
    opciones_serie = [AGREGADO_NACIONAL] + provincias_disp
    seleccion_serie = st.selectbox(
        "Serie a visualizar",
        options=opciones_serie,
        index=0,
        key="serie_evolucion",
        label_visibility="collapsed",
    )
    modo_serie = st.radio(
        "Vista",
        options=["Apilado", "Líneas"],
        horizontal=True,
        key="modo_evolucion",
        label_visibility="collapsed",
    )
    df_serie = (
        dataset_base
        if seleccion_serie == AGREGADO_NACIONAL
        else dataset_base[dataset_base["Provincia"] == seleccion_serie]
    )
    serie_df = serie_tecnologias(df_serie)
    st.plotly_chart(
        build_tecnologia_chart(
            serie_df, "apilado" if modo_serie == "Apilado" else "lineas"
        ),
        width="stretch",
    )
    st.markdown("</div>", unsafe_allow_html=True)

with col_transicion:
    st.markdown(
        """
        <div class="dash-card">
            <div class="card-title">Asimetría provincial en la transición tecnológica</div>
            <div class="card-sub">Ranking por Fibra Óptica promedio · círculo: punto actual (t) · triángulo: horizonte t+4 · línea punteada: trayectoria</div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_transicion_chart(filtered_df, dataset_base), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

col_confusion, col_detalle_modelo = st.columns([1.4, 1], gap="medium")

with col_confusion:
    st.markdown(
        """
        <div class="dash-card">
            <div class="card-title">Diagnóstico del modelo predictivo (t → t+4)</div>
            <div class="card-sub">Matriz de confusión · Random Forest · Test 2024–2026 T1 · Clase C1 ausente en test</div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_confusion_chart(matriz_confusion), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with col_detalle_modelo:
    aciertos = int(np.trace(matriz_confusion.to_numpy()))
    total = int(matriz_confusion.to_numpy().sum())
    precision = 100 * aciertos / total if total else 0.0
    st.markdown(
        f"""
        <div class="dash-card">
            <div class="card-title">Lectura del diagnóstico</div>
            <div class="card-sub">Misma partición temporal y modelo del informe técnico</div>
            <div class="metric-row"><span class="metric-name">Accuracy en test t+4</span><span class="metric-val">{precision:.1f}%</span></div>
            <div class="metric-row"><span class="metric-name">Filas evaluadas</span><span class="metric-val">{total}</span></div>
            <div class="metric-row"><span class="metric-name">C2 → C3</span><span class="metric-val">{int(matriz_confusion.loc['C2', 'C3'])}</span></div>
            <div class="metric-row"><span class="metric-name">C4 → C2</span><span class="metric-val">{int(matriz_confusion.loc['C4', 'C2'])}</span></div>
            <div class="metric-row"><span class="metric-name">Casos C1 en test</span><span class="metric-val">{int(matriz_confusion.loc['C1'].sum())}</span></div>
            <div class="card-sub" style="margin-top:10px;margin-bottom:0;">El modelo subpredice C4 y no puede aprender C1: el desbalance explica la caída del F1 macro frente al accuracy.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

col_asimetria, col_cambios = st.columns([1, 1.4], gap="medium")

with col_asimetria:
    st.markdown(
        """
        <div class="dash-card">
            <div class="card-title">Asimetría t → t+4 por año</div>
            <div class="card-sub">Cluster real en t vs. cluster predicho en t+4 por Random Forest</div>
        """,
        unsafe_allow_html=True,
    )
    anio_asimetria = st.selectbox(
        "Año de corte",
        options=anios_disp,
        index=len(anios_disp) - 1,
        key="anio_asimetria",
        label_visibility="collapsed",
    )
    figura_asimetria, corte_asimetria = build_asimetria_chart(
        dataset_base, anio_asimetria
    )
    st.plotly_chart(figura_asimetria, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with col_cambios:
    cambiantes = corte_asimetria[corte_asimetria["Cambia"]]
    filas = "".join(
        f'<div class="metric-row"><span class="metric-name">{fila["Provincia"]}</span>'
        f'<span class="metric-val">{fila["Cluster"]} → {fila["Pred_Cluster_Future"]} (pred.)</span></div>'
        for _, fila in cambiantes.iterrows()
    )
    if not filas:
        filas = '<div class="card-sub">Ninguna provincia cambia de cluster en este corte.</div>'
    st.markdown(
        f"""
        <div class="dash-card">
            <div class="card-title">Provincias que transicionan ({anio_asimetria})</div>
            <div class="card-sub">{len(cambiantes)} de {len(corte_asimetria)} jurisdicciones cambiarían de cluster según la predicción t+4</div>
            {filas}
        </div>
        """,
        unsafe_allow_html=True,
    )

figura_proyeccion, periodo_esperado, periodo_proyectado, unidad_proyeccion = (
    build_proyeccion_chart(
        dataset_base,
        METRIC_COLUMNS[metrica_seleccionada],
        metrica_seleccionada,
        metrica_seleccionada != "Penetración total",
    )
)
st.markdown(
    f"""
    <div class="dash-card">
        <div class="card-title">Proyectado vs. esperado a 4 trimestres · {metrica_seleccionada}</div>
        <div class="card-sub">Esperado: valor en {periodo_esperado} · Proyectado: valor del dataset en {periodo_proyectado} (t+4) · Diferencia en {unidad_proyeccion}; el hover muestra también la otra forma</div>
    """,
    unsafe_allow_html=True,
)
st.plotly_chart(figura_proyeccion, width="stretch")
st.markdown("</div>", unsafe_allow_html=True)

# --- Tabla resumen colapsable ---
with st.expander("📊 Ver tabla resumen por provincia", expanded=False):
    resumen = (
        filtered_df.groupby("Provincia", as_index=False)
        .agg(
            Cluster_Real=("Cluster", "last"),
            Cluster_Predicho=("Pred_Supervisado", "last"),
            Fibra_Optica_Pct=("Pct_Fibra_Actual", "mean"),
            Penetracion_Total=("Penetracion_Total_Actual", "mean"),
            Silhouette=("Silhouette", "mean"),
            Accuracy_Test_Pct=("Acierto_Supervisado", "mean"),
        )
    )
    st.dataframe(resumen.round(2), width="stretch") 