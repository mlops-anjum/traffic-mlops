# Traffic Volume Prediction: an end-to-end MLOps pipeline

Predicts hourly traffic volume on Interstate 94 (Minneapolis to St Paul) from time of day, day of week, month, holidays and weather. The focus is the MLOps tooling around the model: versioning, tracking, automation, deployment, CI/CD and monitoring.

Dataset: Metro Interstate Traffic Volume, UCI Machine Learning Repository (dataset 492).

## Results

| Model | MAE (vehicles/h) | RMSE | R2 |
| --- | --- | --- | --- |
| Ridge baseline | 1578.0 | 1804.1 | 0.172 |
| Random forest, 100 trees, depth 12 (selected) | 256.5 | 437.5 | 0.951 |
| Random forest, 300 trees, depth 20 | 271.2 | 456.2 | 0.947 |

Train: 2012 to 2016. Test: 2017. 2018 is held back as simulated live data.

## Components

| Part | Tool |
| --- | --- |
| Code versioning | Git and GitHub |
| Data versioning and pipeline | DVC (`dvc.yaml`, `params.yaml`) |
| Experiment tracking | MLflow |
| Serving | FastAPI in a Docker container |
| CI/CD | GitHub Actions |
| Monitoring | `src/monitor.py` (drift, prediction and error checks) |

## Project layout

- `src/` pipeline scripts: `get_data.py`, `preprocess.py`, `train.py`, `evaluate.py`, `simulate.py`, `monitor.py`
- `app/main.py` prediction API
- `tests/` API tests and a model quality gate
- `dvc.yaml`, `params.yaml` pipeline and settings
- `data/raw/traffic.csv.dvc` pointer to the versioned dataset
- `Dockerfile`, `.github/workflows/ci.yml`

## Run it

Set up the environment (Python 3.11):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Fetch the data and run the pipeline:

```bash
python src/get_data.py
dvc repro
```

Browse experiments:

```bash
mlflow ui --port 5000
```

Serve the model:

```bash
docker build -t traffic-api .
docker run -d --name traffic-api -p 8000:8000 -v "$PWD/logs:/app/logs" traffic-api
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"temp_c": 15, "clouds_all": 40, "hour": 8, "dayofweek": 1, "month": 5, "weather_main": "Clouds"}'
```

Interactive test page: http://localhost:8000/docs

Run the tests:

```bash
python -m pytest -q
```

Monitor the running service (scenarios: normal, live2018, drift):

```bash
python src/simulate.py normal && python src/monitor.py
```

## CI/CD

Every push to `main` triggers GitHub Actions. It rebuilds the data and model, runs the tests (including a model quality gate), builds the Docker image, health-checks the container, and publishes the image to the GitHub Container Registry.

## Limitations

DVC storage is a local folder, MLflow runs are stored locally, the drift scenario is synthetic, and alerts do not trigger retraining automatically.
