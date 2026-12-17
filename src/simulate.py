import os
import sys
import pandas as pd
import requests

URL = "http://localhost:8000/predict"
FIELDS = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "hour",
          "dayofweek", "month", "is_holiday", "weather_main"]
SOURCE = {"normal": "data/processed/test.csv",
          "live2018": "data/processed/live.csv",
          "drift": "data/processed/live.csv"}

scenario = sys.argv[1]
df = pd.read_csv(SOURCE[scenario]).sample(500, random_state=1).reset_index(drop=True)

if scenario == "drift":
    df["temp_c"] = df["temp_c"] + 12          # sensor offset
    df["hour"] = (df["hour"] + 6) % 24        # time zone bug

for record in df[FIELDS].to_dict("records"):
    requests.post(URL, json=record).raise_for_status()

os.makedirs("logs", exist_ok=True)
df[["traffic_volume"]].to_csv("logs/actuals.csv", index=False)
print(f"Sent 500 '{scenario}' requests to the API")
