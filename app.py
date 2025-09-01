import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit.components.v1 import html
from sklearn.ensemble import RandomForestRegressor
from math import radians, sin, cos, sqrt, atan2

# -------------------------
# Step 1: Make synthetic city data
# -------------------------
def make_data(n_points=1000, seed=42):
    np.random.seed(seed)
    lat_min, lat_max = 22.5, 23.0
    lon_min, lon_max = 75.5, 76.0
    lats = np.random.uniform(lat_min, lat_max, n_points)
    lons = np.random.uniform(lon_min, lon_max, n_points)
    pop = np.random.gamma(2.0, 1500, n_points)
    offices = np.random.poisson(2, n_points)
    colleges = np.random.poisson(1, n_points)
    transit = np.random.poisson(3, n_points)
    tourism = np.random.binomial(1, 0.15, n_points)

    demand = 0.002*pop + 1.8*offices + 1.2*colleges + 0.9*transit + 2.5*tourism
    demand += np.random.normal(0, 1.5, n_points)
    demand = np.clip(demand, 0, None)

    return pd.DataFrame({
        'lat': lats,
        'lon': lons,
        'pop_density': pop,
        'offices': offices,
        'colleges': colleges,
        'transit_nodes': transit,
        'tourist_flag': tourism,
        'observed_demand': demand
    })

# -------------------------
# Step 2: Train Model
# -------------------------
def train_model(df):
    X = df[['pop_density','offices','colleges','transit_nodes','tourist_flag']]
    y = df['observed_demand']
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)
    df['predicted_demand'] = model.predict(X)
    return model, df

# -------------------------
# Step 3: Helper distance
# -------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = radians(lat2-lat1)
    dlon = radians(lon2-lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    c = 2*atan2(sqrt(a), sqrt(1-a))
    return R*c

# -------------------------
# Step 4: Select New Stations
# -------------------------
def select_sites(df, k=10, min_spacing_km=0.5):
    candidates = df.copy()
    candidates = candidates.sort_values('predicted_demand', ascending=False)
    selected = []
    for _, row in candidates.iterrows():
        if len(selected) >= k:
            break
        lat, lon = row.lat, row.lon
        ok = all(haversine_km(lat, lon, s['lat'], s['lon']) >= min_spacing_km for s in selected)
        if ok:
            selected.append({'lat': lat, 'lon': lon, 'score': row.predicted_demand})
    return pd.DataFrame(selected)

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Bike Expansion Assistant", layout="wide")
st.title("🚲 Bike-Sharing Expansion Assistant")

# Sidebar controls
k = st.sidebar.slider("Number of new stations", 5, 50, 15)
spacing = st.sidebar.slider("Min spacing (km)", 0.2, 2.0, 0.5, 0.1)

# Step 1: Data
if 'df' not in st.session_state:
    st.session_state.df = make_data()

# Step 2: Model
model, df = train_model(st.session_state.df)

# Step 3: Selection
selected = select_sites(df, k=k, min_spacing_km=spacing)

st.success(f"Proposed {len(selected)} new stations")

# Step 4: Map
center = [df['lat'].mean(), df['lon'].mean()]
m = folium.Map(location=center, zoom_start=12)
for _, r in selected.iterrows():
    folium.Marker([r.lat, r.lon], tooltip=f"score={r.score:.1f}", icon=folium.Icon(color='green')).add_to(m)

html(m._repr_html_(), height=600)

# Step 5: Text Plan
st.subheader("Expansion Plan Summary")
for i, row in selected.head(5).iterrows():
    st.write(f"{i+1}. Location: ({row.lat:.4f}, {row.lon:.4f}), Demand Score: {row.score:.1f}")

st.caption("Note: Data is synthetic demo. Replace with real city data for actual planning.")
