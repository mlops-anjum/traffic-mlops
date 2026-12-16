import os
from ucimlrepo import fetch_ucirepo

os.makedirs("data/raw", exist_ok=True)
df = fetch_ucirepo(id=492).data.original
df.to_csv("data/raw/traffic.csv", index=False)
print("Saved", df.shape, "to data/raw/traffic.csv")
