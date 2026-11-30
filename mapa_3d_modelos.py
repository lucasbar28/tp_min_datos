import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Cargar dataset etiquetado y entrenar modelo supervisado (2014-2023 -> 2024-2026)
df = pd.read_csv('datasetEtiquetado.csv', skiprows=[1, 2])
num_cols = [
    'Año', 'Trimestre', 'ADSL', 'Cablemodem', 'Fibra Optica', 'Wireless', 'Otros', 'Total',
    'Penetracion_Total_Actual', 'Pct_Fibra_Actual', 'Pct_Cablemodem_Actual',
    'Pct_ADSL_Actual', 'Cambio_Historico_Fibra', 'Cambio_Historico_Cablemodem',
    'Cambio_Historico_ADSL', 'Pct_Wireless_Actual', 'Cambio_Historico_Wireless',
    'Pct_Otros_Actual', 'Cambio_Historico_Otros', 'Silhouette'
]
for col in num_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

feature_cols = [
    'Pct_Fibra_Actual', 'Pct_Cablemodem_Actual', 'Pct_ADSL_Actual',
    'Pct_Wireless_Actual', 'Pct_Otros_Actual',
    'Cambio_Historico_Fibra', 'Cambio_Historico_Cablemodem', 'Cambio_Historico_ADSL',
    'Penetracion_Total_Actual'
]

df_model = df.dropna(subset=feature_cols + ['Cluster', 'Año']).copy()
train_df = df_model[df_model['Año'] <= 2023]
test_df = df_model[df_model['Año'] >= 2024].copy()

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
clf.fit(train_df[feature_cols], train_df['Cluster'])
test_df['Pred_Supervisado'] = clf.predict(test_df[feature_cols])
test_df['Acierto_Supervisado'] = (test_df['Pred_Supervisado'] == test_df['Cluster']).astype(float) * 100.0

latest_df = test_df[(test_df['Año'] == 2026) & (test_df['Trimestre'] == 1)].set_index('Provincia')

geo_path = Path(__file__).resolve().parent / 'provincias_argentina.geojson'
with geo_path.open('r', encoding='utf-8') as f:
    geojson = json.load(f)

name_map = {
    'Ciudad Autónoma de Buenos Aires': 'CABA',
    'Santiago del Estero': 'Santiago Del Estero',
    'Tierra del Fuego, Antártida e Islas del Atlántico Sur': 'Tierra Del Fuego',
}
for feature in geojson.get('features', []):
    props = feature.setdefault('properties', {})
    props['nombre_dataset'] = name_map.get(props.get('nombre', ''), props.get('nombre', ''))

rows = []
for prov, grp in test_df.groupby('Provincia'):
    latest = latest_df.loc[prov] if prov in latest_df.index else grp.sort_values(['Año', 'Trimestre']).iloc[-1]
    rows.append({
        'Provincia': prov,
        'Accuracy_Test': grp['Acierto_Supervisado'].mean(),
        'Fibra_Optica': latest['Pct_Fibra_Actual'] if prov in latest_df.index else grp['Pct_Fibra_Actual'].iloc[-1],
        'Cluster_Real': latest['Cluster'] if prov in latest_df.index else grp['Cluster'].iloc[-1],
        'Cluster_Predicho': latest['Pred_Supervisado'] if prov in latest_df.index else grp['Pred_Supervisado'].iloc[-1],
        'Silhouette': grp['Silhouette'].mean(),
    })
map_df = pd.DataFrame(rows)

fig = go.Figure()
fig.add_trace(go.Choroplethmap(
    geojson=geojson,
    featureidkey='properties.nombre_dataset',
    locations=map_df['Provincia'],
    z=map_df['Fibra_Optica'],
    colorscale=[[0, 'rgba(15,23,42,0.05)'], [1, 'rgba(239,68,68,0.35)']],
    marker=dict(line=dict(color='rgba(248,250,252,0.85)', width=1.2), opacity=0.55),
    showscale=False,
    customdata=np.stack([
        map_df['Accuracy_Test'], map_df['Fibra_Optica'], map_df['Cluster_Real'],
        map_df['Cluster_Predicho'], map_df['Silhouette']
    ], axis=-1),
    hovertemplate=(
        '<b>%{location}</b><br>'
        'Accuracy Test (2024–2026): <b>%{customdata[0]:.1f}%</b><br>'
        'Fibra Óptica (1T 2026): <b>%{customdata[1]:.1f}%</b><br>'
        'Clúster real: <b>%{customdata[2]}</b> | Predicho: <b>%{customdata[3]}</b><br>'
        'Silhouette: %{customdata[4]:.3f}<extra></extra>'
    ),
    name='Provincias',
))

centers = {}
for feature in geojson.get('features', []):
    props = feature.get('properties', {})
    prov = props.get('nombre_dataset')
    centroid = props.get('centroide', {})
    if prov and 'lon' in centroid and 'lat' in centroid:
        centers[prov] = (float(centroid['lon']), float(centroid['lat']))

label_offsets = {'CABA': (1.8, 0.4), 'Buenos Aires': (1.0, 0.0), 'Tierra Del Fuego': (3.5, 1.0), 'Santa Cruz': (0.5, 0.0)}
sup_lons, sup_lats, sup_text, sup_hover = [], [], [], []
unsup_lons, unsup_lats, unsup_text, unsup_hover = [], [], [], []
for _, row in map_df.iterrows():
    prov = row['Provincia']
    if prov not in centers:
        continue
    lon, lat = centers[prov]
    off_lon, off_lat = label_offsets.get(prov, (0.0, 0.0))
    lon += off_lon
    lat += off_lat
    gap = 0.18 if prov != 'CABA' else 0.08
    sup_lons.append(lon - gap); sup_lats.append(lat); sup_text.append(f"{row['Accuracy_Test']:.0f}%")
    sup_hover.append(f"<b>{prov}</b><br>Supervisado (Accuracy Test): <b>{row['Accuracy_Test']:.1f}%</b><extra></extra>")
    unsup_lons.append(lon + gap); unsup_lats.append(lat); unsup_text.append(f"{row['Fibra_Optica']:.0f}%")
    unsup_hover.append(f"<b>{prov}</b><br>No supervisado (Fibra 1T 2026): <b>{row['Fibra_Optica']:.1f}%</b><extra></extra>")

fig.add_trace(go.Scattermap(
    lon=sup_lons, lat=sup_lats, mode='markers+text', text=sup_text,
    textposition='top center', textfont=dict(size=10, color='#F8FAFC'),
    marker=dict(size=10, color='#F1F5F9', opacity=0.95),
    hovertemplate=sup_hover, name='Modelo Supervisado (Accuracy Test %)'
))
fig.add_trace(go.Scattermap(
    lon=unsup_lons, lat=unsup_lats, mode='markers+text', text=unsup_text,
    textposition='top center', textfont=dict(size=10, color='#FCA5A5'),
    marker=dict(size=10, color='#EF4444', opacity=0.95),
    hovertemplate=unsup_hover, name='Modelo No Supervisado (Fibra / Clúster %)'
))

fig.update_layout(
    title=dict(
        text="<b>Evolución del Internet en Argentina</b><br><span style='font-size:14px; color:#94A3B8;'>Mapa satelital con división provincial real (GeoJSON IGN/Georef)</span>",
        x=0.04, y=0.95, font=dict(size=22, color='#F8FAFC', family='Arial')
    ),
    paper_bgcolor='#0B0F19', plot_bgcolor='#0B0F19',
    width=1280, height=920, margin=dict(l=10, r=10, t=80, b=10),
    legend=dict(
        x=0.01, y=0.02, bgcolor='rgba(15, 23, 42, 0.88)',
        bordercolor='rgba(148, 163, 184, 0.45)', borderwidth=1,
        font=dict(color='#F8FAFC', size=13, family='Arial'), itemsizing='constant'
    ),
    map=dict(
        style='satellite',
        center=dict(lat=-38.5, lon=-63.5),
        zoom=3.15,
        pitch=35,
        bearing=0,
    ),
)

fig.write_html('mapa_3d_modelos_argentina.html', include_plotlyjs='cdn')
fig.show()
