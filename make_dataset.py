import json
import os
import pandas as pd

DATA_DIR = "data_samples"
rows = []

files = [f for f in os.listdir(DATA_DIR) if f.endswith(".json")]

for f in files:
    label = f.split("_")[0].lower()     # extract label
    path = os.path.join(DATA_DIR, f)

    frames = json.load(open(path))
    for frame in frames:
        if len(frame) == 63:
            rows.append([label] + frame)

df = pd.DataFrame(rows)
df.columns = ["label"] + [f"f{i}" for i in range(63)]
df.to_csv("dataset.csv", index=False)

print("✔ dataset.csv created")
print("Samples:", len(df))
