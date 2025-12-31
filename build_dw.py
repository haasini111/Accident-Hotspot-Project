import pandas as pd

# Load your original cleaned data
df = pd.read_csv("accidents.csv")

# Convert Time to hour if not already
df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M').dt.hour

# --------------------------
# 1. LOCATION DIM TABLE
# --------------------------
location_dim = df[['Latitude', 'Longitude']].drop_duplicates().reset_index(drop=True)
location_dim['Location_ID'] = location_dim.index + 1  # create IDs

# Save Location Dimension
location_dim.to_csv("Location_Dim.csv", index=False)

# --------------------------
# 2. TIME DIM TABLE
# --------------------------
time_dim = df[['Hour', 'Weather', 'Road_Condition']].drop_duplicates().reset_index(drop=True)
time_dim['Time_ID'] = time_dim.index + 1

# Save Time Dimension
time_dim.to_csv("Time_Dim.csv", index=False)

# --------------------------
# 3. FACT TABLE
# --------------------------

# Merge Location_ID
fact = df.merge(location_dim, on=['Latitude', 'Longitude'], how='left')

# Merge Time_ID
fact = fact.merge(time_dim, on=['Hour', 'Weather', 'Road_Condition'], how='left')

# Keep only useful fact columns
fact_table = fact[['Accident_ID', 'Location_ID', 'Time_ID', 'Vehicle_Count', 'Accident_Severity']]

# Save Fact Table
fact_table.to_csv("Accident_Facts.csv", index=False)

print("Data Warehouse created successfully!")
