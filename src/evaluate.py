import json
import joblib
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

test = pd.read_csv("data/processed/test.csv")
X, y = test.drop(columns="traffic_volume"), test["traffic_volume"]
pred = joblib.load("models/model.pkl").predict(X)

metrics = {
    "mae": float(mean_absolute_error(y, pred)),
    "rmse": float(mean_squared_error(y, pred) ** 0.5),
    "r2": float(r2_score(y, pred)),
}
json.dump(metrics, open("metrics.json", "w"), indent=2)

mlflow.set_experiment("traffic-volume")
with mlflow.start_run(run_id=open("models/run_id.txt").read().strip()):
    mlflow.log_metrics(metrics)
print(metrics)
