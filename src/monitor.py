import json
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "hour", "dayofweek", "month"]
KS_LIMIT = 0.15      # distribution distance above this counts as drift
MAE_FACTOR = 1.5     # error above 1.5x baseline counts as degradation

ref = pd.read_csv("data/processed/train.csv")
log = pd.read_csv("logs/predictions.csv")
actual = pd.read_csv("logs/actuals.csv")["traffic_volume"]
base = json.load(open("metrics.json"))
assert len(log) == len(actual), "log and actuals are out of step"

print(f"Requests analysed: {len(log)}")

drifted = []
for col in NUMERIC:
    stat = ks_2samp(ref[col], log[col]).statistic
    if stat > KS_LIMIT:
        drifted.append(f"{col} ({stat:.2f})")
print("1. Data drift:", ", ".join(drifted) if drifted else "none detected")

ref_mean = ref["traffic_volume"].mean()
pred_mean = log["prediction"].mean()
change = pred_mean / ref_mean - 1
print(f"2. Mean prediction {pred_mean:.0f} vs training mean {ref_mean:.0f} ({change:+.0%})")

mae = (log["prediction"] - actual.values).abs().mean()
print(f"3. Live MAE {mae:.0f} vs baseline {base['mae']:.0f} ({mae / base['mae']:.1f}x)")

print("--- Status ---")
if drifted:
    print("WARNING: input data drift. Investigate data sources and seasonality.")
if abs(change) > 0.2:
    print("WARNING: prediction distribution shifted.")
if mae > MAE_FACTOR * base["mae"]:
    print("ALERT: model degradation. Trigger retraining (dvc repro) and compare in MLflow.")
if not drifted and abs(change) <= 0.2 and mae <= MAE_FACTOR * base["mae"]:
    print("OK: no action needed.")
