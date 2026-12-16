# DATS 6313: Time Series Analysis & Modeling
# Final Term Project: Step 6c: down sampling
# Soumay Patidar
#
# Reads the original UCI file (one row every 10 minutes) and saves the hourly
# dataset used by Soumay_Patidar_FTP.py and app.py.
# Original file: "Tetuan City power consumption.csv" from
# https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city

import pandas as pd

df = pd.read_csv('Tetuan City power consumption.csv')
print("Original data:", df.shape)

# clean the column names (the original file has extra spaces, e.g. "Zone 2  Power Consumption")
df.columns = [' '.join(col.split()).lower() for col in df.columns]

# keep the dependent variable (Zone 1) and the 5 numerical features
new_names = {'datetime': 'DateTime',
             'zone 1 power consumption': 'Zone1_Power',
             'temperature': 'Temperature',
             'humidity': 'Humidity',
             'wind speed': 'Wind_Speed',
             'general diffuse flows': 'General_Diffuse_Flows',
             'diffuse flows': 'Diffuse_Flows'}
df = df[list(new_names.keys())].rename(columns=new_names)

df['DateTime'] = pd.to_datetime(df['DateTime'])
df = df.set_index('DateTime').sort_index()

# down sampling: average the six 10-minute values of each hour
df_hourly = df.resample('h').mean()

print("Hourly data:", df_hourly.shape)
print("Missing values after down sampling:", int(df_hourly.isna().sum().sum()))

df_hourly.to_csv('tetouan_hourly_dataset.csv')
print("Saved tetouan_hourly_dataset.csv")
