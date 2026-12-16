import os
import yaml
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

p = yaml.safe_load(open("params.yaml"))["train"]
train = pd.read_csv("data/processed/train.csv")
X, y = train.drop(columns="traffic_volume"), train["traffic_volume"]

numeric = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "hour",
           "dayofweek", "month", "is_holiday"]
prep = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["weather_main"]),
])

if p["model"] == "rf":
    reg = RandomForestRegressor(n_estimators=p["n_estimators"],
                                max_depth=p["max_depth"],
                                random_state=42, n_jobs=-1)
else:
    reg = Ridge(alpha=p["alpha"])

pipe = Pipeline([("prep", prep), ("model", reg)])
pipe.fit(X, y)

os.makedirs("models", exist_ok=True)
joblib.dump(pipe, "models/model.pkl")
print("Trained", p["model"], "and saved models/model.pkl")
