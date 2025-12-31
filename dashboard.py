import pandas as pd
import numpy as np
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
import folium
from streamlit_folium import st_folium

# -------------------------
# 1. Load Dataset
# -------------------------
st.title("🚦 Smart Accident Hotspot Dashboard")

df = pd.read_csv("accidents.csv")

# Fix time column
df['Hour'] = pd.to_datetime(df['Time'], format="%H:%M", errors='coerce').dt.hour

# -------------------------
# 2. Nearest Police Station calculation (WITH PHONE NUMBERS)
# -------------------------
stations = {
    'Madhapur PS': (17.4450,78.3490),
    'Jubilee Hills PS': (17.4455,78.3910),
    'Charminar PS': (17.3980,78.4720),
    'Kukatpally PS': (17.5100,78.3820),
    'Panjagutta PS': (17.4230,78.4510),
    'Banjara Hills PS': (17.4300,78.3950)
}

# Phone numbers added
station_numbers = {
    'Madhapur PS': "040-2311XXXX",
    'Jubilee Hills PS': "040-2355XXXX",
    'Charminar PS': "040-2452XXXX",
    'Kukatpally PS': "040-2389XXXX",
    'Panjagutta PS': "040-2335XXXX",
    'Banjara Hills PS': "040-2360XXXX"
}

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dl/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

nearest_list = []
for _, r in df.iterrows():
    nearest_station = min(stations, key=lambda x: haversine(
        r.Latitude, r.Longitude, stations[x][0], stations[x][1])
    )
    nearest_list.append(nearest_station)

df['Nearest_Police_Station'] = nearest_list
df['Police_Contact'] = df['Nearest_Police_Station'].map(station_numbers)

# -------------------------
# 3. User Input
# -------------------------
place_name = st.text_input("🔍 Enter Area Name (Example: Madhapur, Banjara Hills, Jubilee Hills)").strip()

if place_name:
    df_filtered = df[df['Nearest_Police_Station'].str.contains(place_name, case=False, na=False)]

    if len(df_filtered) == 0:
        st.error("❌ No accident data found for this location.")
        st.stop()
else:
    st.info("⏳ Please enter an area name above to continue.")
    st.stop()

# -------------------------
# 4. Safety Tips
# -------------------------
st.header("🛡 Safety Tips")

def safety_tip(row):
    if row.Weather == 'Rain' and row.Accident_Severity == 'High':
        return "⚠ Slippery road — reduce speed."
    elif row.Weather == 'Fog':
        return "⚠ Low visibility — use fog lights."
    elif row.Hour >= 20 or row.Hour <= 6:
        return "🌙 Drive slow at night."
    else:
        return "✔ Follow traffic rules."

df_filtered['Safety_Tip'] = df_filtered.apply(safety_tip, axis=1)

st.write(df_filtered[['Accident_ID', 'Weather', 'Hour', 'Safety_Tip']].head(10))

# -------------------------
# 5. Clustering (KMeans)
# -------------------------
coords = df_filtered[['Latitude', 'Longitude']]
kmeans = KMeans(n_clusters=min(3, len(coords)), random_state=0)
df_filtered['Cluster'] = kmeans.fit_predict(coords)

# -------------------------
# 6. Hospital Assignment
# -------------------------
cluster_hospitals = {
    0: "Apollo Hospital, Jubilee Hills - 040-2360XXXX",
    1: "Yashoda Hospital, Somajiguda - 040-2331XXXX",
    2: "AIG Hospitals, Gachibowli - 040-4244XXXX",
}

df_filtered['Nearest_Hospital'] = df_filtered['Cluster'].map(cluster_hospitals)

# -------------------------
# 7. Nearest Police + Hospital Display
# -------------------------
st.header("🚓 Nearest Police Station & Contact")
st.write(df_filtered[['Nearest_Police_Station', 'Police_Contact']].drop_duplicates())

st.header("🏥 Nearest Hospitals")
st.write(df_filtered[['Cluster', 'Nearest_Hospital']].drop_duplicates())

# -------------------------
# 8. Map
# -------------------------
st.header("🗺 Accident Hotspot Map")

m = folium.Map(location=[df_filtered.Latitude.mean(), df_filtered.Longitude.mean()], zoom_start=14)

for _, r in df_filtered.iterrows():
    color = "red" if r.Cluster == 0 else ("blue" if r.Cluster == 1 else "green")

    folium.CircleMarker(
        location=[r.Latitude, r.Longitude],
        radius=5,
        color=color,
        fill=True,
        popup=f"{r.Accident_ID} - {r.Nearest_Police_Station} ({r.Police_Contact})"
    ).add_to(m)

st_folium(m, width=700, height=500)

# -------------------------
# 9. Analytics
# -------------------------
st.header("📊 Summary Statistics")

st.subheader("Accidents by Hour")
st.bar_chart(df_filtered['Hour'].value_counts().sort_index())

st.subheader("Accidents by Weather")
st.bar_chart(df_filtered['Weather'].value_counts())



