import os
import csv
import datetime
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Traffic Volume Predictor")
model = joblib.load("models/model.pkl")

LOG_PATH = os.getenv("PREDICTION_LOG", "logs/predictions.csv")
FIELDS = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "hour",
          "dayofweek", "month", "is_holiday", "weather_main"]


class TrafficInput(BaseModel):
    temp_c: float
    rain_1h: float = 0.0
    snow_1h: float = 0.0
    clouds_all: int = 0
    hour: int
    dayofweek: int          # 0 = Monday ... 6 = Sunday
    month: int
    is_holiday: int = 0
    weather_main: str = "Clear"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(x: TrafficInput):
    row = x.model_dump()
    pred = float(model.predict(pd.DataFrame([row]))[0])

    os.makedirs("logs", exist_ok=True)
    is_new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["timestamp"] + FIELDS + ["prediction"])
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        w.writerow([now] + [row[k] for k in FIELDS] + [round(pred, 1)])

    return {"predicted_traffic_volume": round(pred)}
