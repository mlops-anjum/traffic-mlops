import os
import subprocess
import yaml
import joblib
import mlflow
import mlflow.sklearn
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

data_md5 = yaml.safe_load(open("data/raw/traffic.csv.dvc"))["outs"][0]["md5"]
git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()

mlflow.set_experiment("traffic-volume")
with mlflow.start_run() as run:
    mlflow.log_params(p)
    mlflow.set_tags({"data_md5": data_md5, "git_commit": git_commit})
    pipe.fit(X, y)
    mlflow.sklearn.log_model(pipe, artifact_path="model")
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, "models/model.pkl")
    open("models/run_id.txt", "w").write(run.info.run_id)
print("Trained", p["model"], "| run", run.info.run_id[:8])
