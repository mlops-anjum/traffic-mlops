import os
import yaml
import pandas as pd

p = yaml.safe_load(open("params.yaml"))["split"]
df = pd.read_csv("data/raw/traffic.csv", parse_dates=["date_time"])
n_start = len(df)

# Cleaning: one row per hour, remove sensor errors
df = df.drop_duplicates(subset="date_time", keep="first")
df = df[df["temp"] > 200]
df = df[df["rain_1h"] < 100]
df = df.sort_values("date_time")
print(f"Rows: {n_start} -> {len(df)} after cleaning")
print("Zero-traffic rows:", (df["traffic_volume"] == 0).sum())
print("Holiday values:", df["holiday"].value_counts(dropna=False).head(3).to_dict())

# Feature engineering
df["temp_c"] = df["temp"] - 273.15
df["hour"] = df["date_time"].dt.hour
df["dayofweek"] = df["date_time"].dt.dayofweek
df["month"] = df["date_time"].dt.month
df["is_holiday"] = df["holiday"].notna().astype(int)
year = df["date_time"].dt.year

cols = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "hour", "dayofweek",
        "month", "is_holiday", "weather_main", "traffic_volume"]

# Time-based split: past trains, later year tests, newest data is held back as "live"
os.makedirs("data/processed", exist_ok=True)
df[year <= p["train_end_year"]][cols].to_csv("data/processed/train.csv", index=False)
df[year == p["test_year"]][cols].to_csv("data/processed/test.csv", index=False)
df[year > p["test_year"]][cols].to_csv("data/processed/live.csv", index=False)

for name in ["train", "test", "live"]:
    print(name, pd.read_csv(f"data/processed/{name}.csv").shape)
