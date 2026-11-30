import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    df = pd.read_csv("datasetEtiquetado.csv", skiprows=[1, 2])
    num_cols = [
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
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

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
    train_df = df_model[df_model["Año"] <= 2023]
    test_df = df_model[df_model["Año"] >= 2024].copy()

    clf = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    )
    clf.fit(train_df[feature_cols], train_df["Cluster"])
    test_df["Pred_Supervisado"] = clf.predict(test_df[feature_cols])
    test_df["Acierto_Supervisado"] = (
        test_df["Pred_Supervisado"] == test_df["Cluster"]
    ).astype(float) * 100.0

    return test_df


@st.cache_data
def build_3d_map(cache_key, filtered_df):
    latest_df = filtered_df[
        (filtered_df["Año"] == 2026) & (filtered_df["Trimestre"] == 1)
    ].set_index("Provincia")

    prov_polygons = {
        "Jujuy": [
            (-67.2, -22.0),
            (-65.1, -22.0),
            (-64.3, -23.5),
            (-65.3, -24.5),
            (-66.9, -24.2),
        ],
        "Salta": [
            (-68.5, -24.2),
            (-66.9, -24.2),
            (-65.3, -24.5),
            (-64.3, -23.5),
            (-65.1, -22.0),
            (-62.3, -22.0),
            (-62.3, -24.2),
            (-63.5, -26.2),
            (-65.0, -26.3),
            (-66.5, -26.0),
            (-68.5, -25.5),
        ],
        "Formosa": [
            (-62.3, -22.0),
            (-60.5, -23.5),
            (-57.7, -25.3),
            (-58.4, -26.8),
            (-61.7, -24.3),
            (-62.3, -24.2),
        ],
        "Chaco": [
            (-63.4, -24.2),
            (-61.7, -24.3),
            (-58.4, -26.8),
            (-58.8, -28.0),
            (-61.7, -28.0),
            (-63.4, -26.2),
        ],
        "Tucumán": [(-66.1, -26.1), (-64.5, -26.1), (-64.5, -28.0), (-66.1, -28.0)],
        "Santiago Del Estero": [
            (-65.0, -26.3),
            (-63.4, -26.2),
            (-61.7, -28.0),
            (-61.7, -30.4),
            (-64.8, -30.4),
            (-64.5, -28.0),
        ],
        "Catamarca": [
            (-69.0, -25.5),
            (-66.5, -26.0),
            (-66.1, -26.1),
            (-66.1, -28.0),
            (-65.0, -29.8),
            (-68.5, -29.0),
        ],
        "La Rioja": [
            (-69.6, -28.3),
            (-68.5, -29.0),
            (-65.0, -29.8),
            (-65.5, -31.8),
            (-68.5, -31.5),
        ],
        "San Juan": [(-70.5, -28.5), (-68.5, -31.5), (-67.0, -32.2), (-69.8, -32.5)],
        "Mendoza": [(-70.4, -32.4), (-67.0, -32.2), (-66.6, -36.0), (-70.3, -36.5)],
        "San Luis": [
            (-67.3, -31.9),
            (-65.0, -31.9),
            (-65.1, -36.0),
            (-66.6, -36.0),
            (-67.0, -32.2),
        ],
        "Córdoba": [
            (-65.5, -30.0),
            (-62.0, -30.4),
            (-61.8, -35.0),
            (-65.1, -35.0),
            (-65.0, -31.9),
        ],
        "Santa Fe": [
            (-62.0, -28.0),
            (-58.9, -28.0),
            (-59.5, -31.5),
            (-58.4, -33.3),
            (-61.8, -34.4),
            (-61.8, -30.4),
        ],
        "Corrientes": [
            (-59.5, -27.4),
            (-55.7, -27.5),
            (-56.8, -29.7),
            (-57.8, -30.7),
            (-59.6, -30.4),
        ],
        "Misiones": [(-56.0, -27.4), (-54.6, -25.6), (-53.6, -26.3), (-55.0, -28.0)],
        "Entre Ríos": [
            (-60.4, -30.3),
            (-57.8, -30.3),
            (-58.3, -33.7),
            (-59.8, -33.5),
        ],
        "Buenos Aires": [
            (-63.4, -33.3),
            (-59.8, -33.5),
            (-58.5, -34.5),
            (-56.7, -36.3),
            (-57.6, -38.1),
            (-62.1, -39.0),
            (-62.3, -41.0),
            (-63.4, -41.0),
        ],
        "CABA": [(-58.55, -34.52), (-58.33, -34.52), (-58.33, -34.70), (-58.55, -34.70)],
        "La Pampa": [
            (-68.3, -35.0),
            (-63.4, -35.0),
            (-63.4, -39.0),
            (-65.5, -39.2),
            (-68.3, -37.6),
        ],
        "Neuquén": [(-71.6, -36.5), (-68.3, -37.6), (-68.0, -40.7), (-71.8, -41.0)],
        "Río Negro": [
            (-71.8, -40.8),
            (-68.0, -40.7),
            (-65.5, -39.2),
            (-62.8, -41.0),
            (-65.1, -42.0),
            (-71.8, -42.0),
        ],
        "Chubut": [
            (-72.0, -42.0),
            (-65.1, -42.0),
            (-65.5, -44.8),
            (-67.5, -46.0),
            (-71.7, -46.0),
        ],
        "Santa Cruz": [
            (-73.4, -46.0),
            (-67.5, -46.0),
            (-65.8, -47.8),
            (-68.5, -51.6),
            (-72.3, -52.2),
        ],
        "Tierra Del Fuego": [
            (-68.6, -52.6),
            (-65.2, -54.7),
            (-67.8, -55.0),
            (-68.6, -54.8),
        ],
    }

    bar_anchors = {
        "Jujuy": (-65.8, -23.1),
        "Salta": (-64.3, -24.6),
        "Formosa": (-60.2, -24.5),
        "Chaco": (-60.7, -26.5),
        "Tucumán": (-65.3, -27.0),
        "Santiago Del Estero": (-63.3, -28.0),
        "Catamarca": (-67.2, -27.4),
        "La Rioja": (-67.3, -29.8),
        "San Juan": (-68.8, -30.8),
        "Mendoza": (-68.6, -34.2),
        "San Luis": (-66.1, -33.7),
        "Córdoba": (-63.7, -32.2),
        "Santa Fe": (-60.7, -30.8),
        "Corrientes": (-57.8, -28.8),
        "Misiones": (-54.7, -26.9),
        "Entre Ríos": (-59.1, -32.0),
        "Buenos Aires": (-60.6, -36.5),
        "CABA": (-57.5, -34.7),
        "La Pampa": (-65.6, -37.0),
        "Neuquén": (-70.0, -38.8),
        "Río Negro": (-67.1, -40.7),
        "Chubut": (-68.6, -43.8),
        "Santa Cruz": (-69.8, -48.6),
        "Tierra Del Fuego": (-67.4, -54.1),
    }

    fig = go.Figure()

    for lon_g in np.arange(-75, -52, 2.5):
        fig.add_trace(
            go.Scatter3d(
                x=[lon_g, lon_g],
                y=[-56, -21],
                z=[-2.6, -2.6],
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.14)", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for lat_g in np.arange(-56, -20, 2.5):
        fig.add_trace(
            go.Scatter3d(
                x=[-75, -52],
                y=[lat_g, lat_g],
                z=[-2.6, -2.6],
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.14)", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    def add_extruded_province(poly_pts, z_bottom=-2.4, z_top=0.0):
        n = len(poly_pts)
        xs = [p[0] for p in poly_pts]
        ys = [p[1] for p in poly_pts]
        cx, cy = np.mean(xs), np.mean(ys)
        vx, vy, vz = xs + [cx], ys + [cy], [z_top] * (n + 1)
        i_idx, j_idx, k_idx = [], [], []
        for idx in range(n):
            nxt = (idx + 1) % n
            i_idx.append(idx)
            j_idx.append(nxt)
            k_idx.append(n)

        fig.add_trace(
            go.Mesh3d(
                x=vx,
                y=vy,
                z=vz,
                i=i_idx,
                j=j_idx,
                k=k_idx,
                color="#334155",
                opacity=0.96,
                lighting=dict(ambient=0.65, diffuse=0.75, specular=0.25, roughness=0.5),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        wall_x, wall_y, wall_z, wi, wj, wk = [], [], [], [], [], []
        for idx in range(n):
            nxt = (idx + 1) % n
            base = len(wall_x)
            wall_x.extend([xs[idx], xs[nxt], xs[nxt], xs[idx]])
            wall_y.extend([ys[idx], ys[nxt], ys[nxt], ys[idx]])
            wall_z.extend([z_top, z_top, z_bottom, z_bottom])
            wi.extend([base, base])
            wj.extend([base + 1, base + 2])
            wk.extend([base + 2, base + 3])

        fig.add_trace(
            go.Mesh3d(
                x=wall_x,
                y=wall_y,
                z=wall_z,
                i=wi,
                j=wj,
                k=wk,
                color="#64748B",
                opacity=0.92,
                lighting=dict(ambient=0.5, diffuse=0.8, specular=0.35),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        fig.add_trace(
            go.Scatter3d(
                x=xs + [xs[0]],
                y=ys + [ys[0]],
                z=[z_top + 0.08] * (n + 1),
                mode="lines",
                line=dict(color="#E2E8F0", width=2.2),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=xs + [xs[0]],
                y=ys + [ys[0]],
                z=[z_bottom] * (n + 1),
                mode="lines",
                line=dict(color="#94A3B8", width=1.4),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    def add_3d_bar(
        x_center, y_center, height, dx, dy, color, hover_text, name, show_legend
    ):
        x0, x1 = x_center - dx / 2.0, x_center + dx / 2.0
        y0, y1 = y_center - dy / 2.0, y_center + dy / 2.0
        z0, z1 = 0.1, max(height, 1.5)

        vx = [x0, x1, x1, x0, x0, x1, x1, x0]
        vy = [y0, y0, y1, y1, y0, y0, y1, y1]
        vz = [z0, z0, z0, z0, z1, z1, z1, z1]
        i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
        j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
        k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]

        fig.add_trace(
            go.Mesh3d(
                x=vx,
                y=vy,
                z=vz,
                i=i,
                j=j,
                k=k,
                color=color,
                opacity=0.98,
                flatshading=True,
                lighting=dict(ambient=0.72, diffuse=0.85, specular=0.45, roughness=0.35),
                hovertemplate=hover_text + "<extra></extra>",
                name=name,
                showlegend=show_legend,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[x0, x1, x1, x0, x0],
                y=[y0, y0, y1, y1, y0],
                z=[z1, z1, z1, z1, z1],
                mode="lines",
                line=dict(color="rgba(255,255,255,0.45)", width=1.2),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for poly in prov_polygons.values():
        add_extruded_province(poly)

    dx, dy, gap = 0.34, 0.34, 0.24
    first_sup, first_unsup = True, True
    label_lons, label_lats, label_zs, label_texts = [], [], [], []

    for prov, grp in filtered_df.groupby("Provincia"):
        if prov not in bar_anchors:
            continue
        ax_lon, ax_lat = bar_anchors[prov]
        acc_sup = grp["Acierto_Supervisado"].mean()
        pct_fibra = (
            latest_df.loc[prov, "Pct_Fibra_Actual"]
            if prov in latest_df.index
            else grp["Pct_Fibra_Actual"].iloc[0]
        )
        cluster_real = (
            latest_df.loc[prov, "Cluster"]
            if prov in latest_df.index
            else grp["Cluster"].iloc[0]
        )
        cluster_pred = (
            latest_df.loc[prov, "Pred_Supervisado"]
            if prov in latest_df.index
            else grp["Pred_Supervisado"].iloc[0]
        )
        sil_val = grp["Silhouette"].mean()

        h_sup = (acc_sup / 100.0) * 28.0
        h_unsup = (pct_fibra / 100.0) * 28.0

        hover_sup = (
            f"<b>{prov}</b><br><b>Modelo Supervisado (Reg. Logística)</b><br>"
            f"Accuracy Test (2024–2026): <b>{acc_sup:.1f}%</b><br>Clúster predicho (1T 2026): <b>{cluster_pred}</b>"
        )
        hover_unsup = (
            f"<b>{prov}</b><br><b>Modelo No Supervisado (K-Means)</b><br>"
            f"Fibra Óptica (1T 2026): <b>{pct_fibra:.1f}%</b><br>Clúster asignado: <b>{cluster_real}</b> (Silhouette: {sil_val:.3f})"
        )

        add_3d_bar(
            ax_lon - gap,
            ax_lat,
            h_sup,
            dx,
            dy,
            "#F1F5F9",
            hover_sup,
            "Modelo Supervisado (Accuracy Test %)",
            first_sup,
        )
        first_sup = False
        add_3d_bar(
            ax_lon + gap,
            ax_lat,
            h_unsup,
            dx,
            dy,
            "#EF4444",
            hover_unsup,
            "Modelo No Supervisado (Fibra / Clúster %)",
            first_unsup,
        )
        first_unsup = False

        short_name = prov.replace("Santiago Del Estero", "Sgo. del Estero").replace(
            "Tierra Del Fuego", "Tierra del Fuego"
        )
        label_lons.append(ax_lon)
        label_lats.append(ax_lat - 0.72)
        label_zs.append(0.35)
        label_texts.append(short_name)

    fig.add_trace(
        go.Scatter3d(
            x=label_lons,
            y=label_lats,
            z=label_zs,
            mode="text",
            text=label_texts,
            textfont=dict(color="#F8FAFC", size=9.5, family="Arial"),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.update_layout(
        paper_bgcolor="#11192C",
        plot_bgcolor="#11192C",
        height=560,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            x=0.66,
            y=0.06,
            bgcolor="rgba(15, 23, 42, 0.9)",
            bordercolor="rgba(148, 163, 184, 0.35)",
            borderwidth=1,
            font=dict(color="#F8FAFC", size=11, family="Arial"),
            itemsizing="constant",
        ),
        scene=dict(
            bgcolor="#11192C",
            xaxis=dict(visible=False, range=[-75.5, -51.5]),
            yaxis=dict(visible=False, range=[-56.5, -20.5]),
            zaxis=dict(visible=False, range=[-3.5, 32.0]),
            aspectmode="manual",
            aspectratio=dict(x=1.05, y=1.55, z=0.65),
            camera=dict(
                eye=dict(x=0.12, y=-1.45, z=1.12),
                center=dict(x=0.0, y=-0.04, z=0.02),
                up=dict(x=0, y=0, z=1),
            ),
        ),
    )
    return fig


def build_cluster_bar_chart(filtered_df):
    agg_df = (
        filtered_df.groupby("Provincia", as_index=False)
        .agg(
            Accuracy_Test=("Acierto_Supervisado", "mean"),
            Fibra_Pct=("Pct_Fibra_Actual", "mean"),
        )
        .sort_values("Fibra_Pct", ascending=False)
        .head(14)
    )
    c_chart = go.Figure()
    c_chart.add_trace(
        go.Bar(
            x=agg_df["Provincia"],
            y=agg_df["Accuracy_Test"],
            name="Accuracy Test (%)",
            marker_color="#F1F5F9",
        )
    )
    c_chart.add_trace(
        go.Bar(
            x=agg_df["Provincia"],
            y=agg_df["Fibra_Pct"],
            name="Fibra Óptica (%)",
            marker_color="#EF4444",
        )
    )
    c_chart.update_layout(
        barmode="group",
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
        xaxis=dict(tickfont=dict(color="#94A3B8", size=10), showgrid=False),
        yaxis=dict(
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(148, 163, 184, 0.12)",
            range=[0, 105],
        ),
    )
    return c_chart


def build_trend_chart(filtered_df):
    trend_df = (
        filtered_df.groupby(["Año", "Trimestre"], as_index=False)
        .agg(
            Fibra=("Pct_Fibra_Actual", "mean"),
            Cablemodem=("Pct_Cablemodem_Actual", "mean"),
            ADSL=("Pct_ADSL_Actual", "mean"),
        )
        .sort_values(["Año", "Trimestre"])
    )
    trend_df["Periodo"] = (
        trend_df["Trimestre"].astype(int).astype(str)
        + "T "
        + trend_df["Año"].astype(int).astype(str)
    )

    t_chart = go.Figure()
    t_chart.add_trace(
        go.Scatter(
            x=trend_df["Periodo"],
            y=trend_df["Fibra"],
            mode="lines+markers",
            name="Fibra Óptica (%)",
            line=dict(color="#38BDF8", width=2.5),
            marker=dict(size=5),
        )
    )
    t_chart.add_trace(
        go.Scatter(
            x=trend_df["Periodo"],
            y=trend_df["Cablemodem"],
            mode="lines+markers",
            name="Cablemódem (%)",
            line=dict(color="#F59E0B", width=2),
            marker=dict(size=4),
        )
    )
    t_chart.add_trace(
        go.Scatter(
            x=trend_df["Periodo"],
            y=trend_df["ADSL"],
            mode="lines+markers",
            name="ADSL (%)",
            line=dict(color="#94A3B8", width=2, dash="dot"),
            marker=dict(size=4),
        )
    )
    t_chart.update_layout(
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
        xaxis=dict(tickfont=dict(color="#94A3B8", size=10), showgrid=False),
        yaxis=dict(
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="rgba(148, 163, 184, 0.12)",
            range=[0, 100],
        ),
    )
    return t_chart


# --- Carga y entrenamiento ---
test_df = load_and_train()
provincias_disp = sorted(test_df["Provincia"].dropna().unique())
anios_disp = sorted(test_df["Año"].dropna().unique().astype(int))

# --- Barra lateral: Filtros + Resumen general ---
with st.sidebar:
    st.markdown("### 🎛️ Filtros de análisis")
    anio_seleccionado = st.selectbox(
        "Período de evaluación (Test)",
        options=["Todos (2024–2026)"] + [str(a) for a in anios_disp],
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

filtered_df = test_df[test_df["Provincia"].isin(prov_seleccionadas)].copy()
if anio_seleccionado != "Todos (2024–2026)":
    filtered_df = filtered_df[filtered_df["Año"] == int(anio_seleccionado)]

if filtered_df.empty:
    st.warning("No hay datos para la combinación de filtros seleccionada.")
    st.stop()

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
                <div class="kpi-value">{anio_seleccionado}</div>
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
        """
        <div class="dash-card">
            <div class="card-title">Mapa 3D de Modelos y Conectividad • Argentina</div>
            <div class="card-sub">Barras blancas: Accuracy Test (%) • Barras rojas: Fibra Óptica / Clúster (%)</div>
        """,
        unsafe_allow_html=True,
    )
    cache_key = f"{','.join(sorted(prov_seleccionadas))}_{anio_seleccionado}"
    fig = build_3d_map(cache_key, filtered_df)
    st.plotly_chart(fig, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with col_detalle:
    prov_df = filtered_df[filtered_df["Provincia"] == provincia_destacada]
    if prov_df.empty:
        prov_df = filtered_df

    latest_prov = prov_df.sort_values(["Año", "Trimestre"]).iloc[-1]
    acc_prov = prov_df["Acierto_Supervisado"].mean()
    fibra_prov = latest_prov["Pct_Fibra_Actual"]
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
                <span class="metric-name">Accuracy Test</span>
                <span class="metric-val">{acc_prov:.1f}%</span>
            </div>
            <div class="metric-row">
                <span class="metric-name">Fibra Óptica (último dato)</span>
                <span class="metric-val">{fibra_prov:.1f}%</span>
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

# --- Fila inferior: Comparativa por provincia + Tendencia temporal ---
col_barras, col_tendencia = st.columns(2, gap="medium")

with col_barras:
    st.markdown(
        """
        <div class="dash-card">
            <div class="card-title">Comparativa por Provincia (Accuracy vs. Fibra Óptica)</div>
            <div class="card-sub">Top 14 provincias según porcentaje promedio de Fibra Óptica</div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_cluster_bar_chart(filtered_df), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with col_tendencia:
    st.markdown(
        """
        <div class="dash-card">
            <div class="card-title">Tendencia y Evolución Tecnológica</div>
            <div class="card-sub">Participación promedio de Fibra Óptica, Cablemódem y ADSL por trimestre</div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_trend_chart(filtered_df), width="stretch")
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