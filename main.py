# main.py
# Smart Accident Hotspot Detection Project - Ready-to-run

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
import folium
import webbrowser

# -------------------------
# 1. Load Dataset
# -------------------------
df = pd.read_csv("accidents.csv")

# -------------------------
# 2. Fix Time Column
# -------------------------
df['Hour'] = pd.to_datetime(df['Time'], format="%H:%M").dt.hour


# -------------------------
# 3. Quick Plots
# -------------------------
# Accidents by Weather
plt.figure(figsize=(6,4))
df['Weather'].value_counts().plot(kind='bar', title='Accidents by Weather')
plt.xlabel('Weather')
plt.ylabel('Number of Accidents')
plt.tight_layout()
plt.show()

# Accidents by Hour
plt.figure(figsize=(6,4))
df['Hour'].value_counts().sort_index().plot(kind='bar', title='Accidents by Hour')
plt.xlabel('Hour of Day')
plt.ylabel('Number of Accidents')
plt.tight_layout()
plt.show()

# -------------------------
# 4. Clustering - Hotspots
# -------------------------
coords = df[['Latitude','Longitude']]
kmeans = KMeans(n_clusters=3, random_state=0)
df['Cluster'] = kmeans.fit_predict(coords)
print("Clusters assigned:\n", df[['Accident_ID','Latitude','Longitude','Cluster']])


from sklearn.cluster import DBSCAN

# -----------------------------------------
# DBSCAN HOTSPOT DETECTION
# -----------------------------------------

dbscan = DBSCAN(eps=0.01, min_samples=5)  # you can tune eps
df['DBSCAN_Cluster'] = dbscan.fit_predict(coords)

print("DBSCAN clustering completed.")
print(df[['Latitude', 'Longitude', 'DBSCAN_Cluster']].head())

# -----------------------------------------
# VISUALIZE DBSCAN HOTSPOTS
# -----------------------------------------

plt.figure(figsize=(8, 6))
plt.scatter(df['Longitude'], df['Latitude'], 
            c=df['DBSCAN_Cluster'], cmap='plasma')
plt.title("DBSCAN Hotspot Detection")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()


# -------------------------
# 5. Decision Tree - Risk Prediction
# -------------------------
# Convert categorical to numeric
X = pd.get_dummies(df[['Weather','Road_Condition','Hour','Vehicle_Count']])
y = df['Accident_Severity'].map({'Low':0,'Medium':1,'High':2})

clf = DecisionTreeClassifier(random_state=0)
clf.fit(X, y)
df['Predicted_Risk'] = clf.predict(X)
print("\nPredicted Risk:\n", df[['Accident_ID','Accident_Severity','Predicted_Risk']])

# -------------------------
# ACCIDENT LIKELIHOOD PREDICTION BY TIME
# -------------------------

hour_risk = df.groupby('Hour')['Accident_Severity'].apply(
    lambda x: x.map({'Low':0,'Medium':1,'High':2}).mean()
)

def predict_likelihood(input_time):
    hr = int(input_time.split(":")[0])
    if hr in hour_risk:
        risk = hour_risk[hr]
        if risk < 0.7:
            return "LOW"
        elif risk < 1.3:
            return "MEDIUM"
        else:
            return "HIGH"
    return "UNKNOWN"


# -------------------------
# 6. Create Folium Map
# -------------------------
m = folium.Map(location=[17.45,78.38], zoom_start=12)

# Add accidents with clusters
for _, r in df.iterrows():
    color = 'red' if r.Cluster==0 else 'blue' if r.Cluster==1 else 'green'
    folium.CircleMarker(
        location=[r.Latitude, r.Longitude],
        radius=6,
        color=color,
        fill=True,
        fill_color=color,
        popup=f"{r.Accident_ID} - {r.Accident_Severity}"
    ).add_to(m)

# Save map
map_file = 'hotspots_map.html'
m.save(r"C:\Users\Haasini\OneDrive\Desktop\Accident Hotspot Project\hotspots_map.html")

print(f"\nMap saved as {map_file}")

# Open map automatically
webbrowser.open(map_file)



# -------------------------
# ADD HOSPITAL LIST (names + phone numbers only)
# -------------------------
hospitals = {
    "Apollo Hospital": "040-2360-7777",
    "Yashoda Hospital": "040-4567-4567",
    "KIMS Hospital": "040-2340-1234",
    "Aster Prime Hospital": "040-4545-0000",
    "Care Hospital": "040-6165-6666"
}


# -------------------------
# 7. Nearest Police Station Example (Haversine)
# -------------------------
stations = {
    'Madhapur PS': (17.4450,78.3490),
    'Jubilee Hills PS': (17.4455,78.3910),
    'Charminar PS': (17.3980,78.4720),
    'Kukatpally PS': (17.5100,78.3820),
    'Panjagutta PS': (17.4230,78.4510),
    'Banjara Hills PS': (17.4300,78.3950)
}

def haversine(lat1, lon1, lat2, lon2):
    R=6371
    phi1,phi2=np.radians(lat1),np.radians(lat2)
    dphi=np.radians(lat2-lat1)
    dl=np.radians(lon2-lon1)
    a=np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

# -------------------------
# 7B. Nearest Police Station for EVERY accident
# -------------------------
nearest_list = []

for _, r in df.iterrows():
    nearest_station = min(stations, key=lambda x: haversine(r.Latitude, r.Longitude, stations[x][0], stations[x][1]))
    nearest_list.append(nearest_station)




station_numbers = {
    'Madhapur PS': "040-1234-1111",
    'Jubilee Hills PS': "040-1234-2222",
    'Charminar PS': "040-1234-3333",
    'Kukatpally PS': "040-1234-4444",
    'Panjagutta PS': "040-1234-5555",
    'Banjara Hills PS': "040-1234-6666"
}
df["Police_Number"] = df["Nearest_Police_Station"].map(station_numbers)

# -------------------------
# Assign clusters if missing (safe)
# -------------------------
if 'Cluster' not in df.columns or df['Cluster'].isnull().all():
    coords_all = df[['Latitude', 'Longitude']].dropna()
    if len(coords_all) >= 1:
        from sklearn.cluster import KMeans
        n_clusters = min(3, len(coords_all)) if len(coords_all) > 0 else 1
        kmeans_all = KMeans(n_clusters=n_clusters, random_state=0)
        # fit on all coordinates and assign back in original index order
        clusters_assigned = kmeans_all.fit_predict(df[['Latitude', 'Longitude']])
        df['Cluster'] = clusters_assigned
    else:
        df['Cluster'] = -1  # fallback if no coords

# -------------------------
# Hospital list (names -> phone). Ensure this exists earlier in file; if not, define here.
# -------------------------
hospitals = {
    "Apollo Hospital": "040-23607777",
    "Yashoda Hospital": "040-45674567",
    "KIMS Hospital": "040-23401234",
    "Aster Prime Hospital": "040-45450000",
    "Care Hospital": "040-61656666"
}

# -------------------------
# Map cluster id -> hospital (define before use)
# -------------------------
cluster_hospitals = {
    0: "Apollo Hospital",
    1: "Yashoda Hospital",
    2: "KIMS Hospital"
}

# If your kmeans used fewer clusters, ensure mapping covers them:
# map any unknown cluster to a default hospital
default_hospital = "Care Hospital"

def get_hospital_for_cluster(c):
    try:
        return cluster_hospitals.get(int(c), default_hospital)
    except Exception:
        return default_hospital

# -------------------------
# Assign nearest hospital name + phone number based on cluster (safe)
# -------------------------
df['Nearest_Hospital'] = df['Cluster'].apply(get_hospital_for_cluster)
df['Hospital_Number'] = df['Nearest_Hospital'].map(hospitals).fillna("N/A")






# -------------------------
# 8. Simple Safety Tip Rules
# -------------------------
def safety_tip(row):
    if row.Weather=='Rain' and row.Accident_Severity=='High':
        return "Reduce speed, slippery roads"
    elif row.Weather=='Fog':
        return "Use fog lights"
    elif row.Hour>=20 or row.Hour<=6:
        return "Drive carefully at night"
    else:
        return "Follow traffic rules"

df['Safety_Tip'] = df.apply(safety_tip, axis=1)
print("\nSafety Tips:\n", df[['Accident_ID','Weather','Hour','Safety_Tip']])

# -------------------------
# 9B. Outlier Detection by Hour (High Accident Hours)
# -------------------------

hour_counts = df.groupby('Hour').size()

mean_h = hour_counts.mean()
std_h = hour_counts.std()

hour_outliers = hour_counts[hour_counts > mean_h + 1*std_h]

print("\nHourly Accident Spikes Detected:")
print(hour_outliers)

# -------------------------
# Weather-based Outlier Detection
# -------------------------

weather_counts = df['Weather'].value_counts()

mean_w = weather_counts.mean()
std_w = weather_counts.std()

weather_outliers = weather_counts[weather_counts > mean_w + 1 * std_w]

print("\nWeather-based Accident Spikes Detected:")
print(weather_outliers)

# -------------------------
# USER INPUT + FULL REPORT
# -------------------------

lat = float(input("Enter latitude: "))
lon = float(input("Enter longitude: "))
time_input = input("Enter time (HH:MM): ")

# 1. Predict risk
likelihood = predict_likelihood(time_input)

# 2. Nearest police station
nearest_station = min(stations, key=lambda x: haversine(lat, lon, stations[x][0], stations[x][1]))
police_number = station_numbers[nearest_station]

# 3. Assign hospital based on closest cluster
user_cluster = kmeans.predict([[lat, lon]])[0]
hospital = cluster_hospitals.get(user_cluster, "Care Hospital")
hospital_number = hospitals[hospital]

# 4. Print final report
print("\n------ ACCIDENT SAFETY REPORT ------")
print("Time:", time_input)
print("Likelihood of Accident:", likelihood)
print("\nNearest Police Station:", nearest_station)
print("Police Contact:", police_number)
print("\nNearest Hospital:", hospital)
print("Hospital Contact:", hospital_number)
print("------------------------------------")












