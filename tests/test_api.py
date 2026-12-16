import os
import tempfile

os.environ["PREDICTION_LOG"] = os.path.join(tempfile.mkdtemp(), "pred.csv")

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
BASE = {"temp_c": 15, "clouds_all": 40, "month": 5, "weather_main": "Clouds"}


def predict(hour, dayofweek):
    r = client.post("/predict", json={**BASE, "hour": hour, "dayofweek": dayofweek})
    assert r.status_code == 200
    return r.json()["predicted_traffic_volume"]


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_prediction_is_sensible_number():
    assert 0 <= predict(12, 2) <= 10000


def test_rush_hour_busier_than_night():
    assert predict(8, 1) > 3 * predict(3, 6)


def test_invalid_input_rejected():
    assert client.post("/predict", json={}).status_code == 422
